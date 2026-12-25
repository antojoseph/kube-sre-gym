from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import rollout_transcript
import train
from prompt_utils import apply_chat_template_without_thinking
from rollout_transcript import (
    build_assistant_history_alignment,
    build_feedback_message_variants,
    build_invalid_output_message_variants,
    build_observation_message_variants,
    choose_user_message_variant,
    get_rollout_chat_template,
    is_qwen3_acc_thinking_template,
    render_conversation_prompt,
    tokenize_prompt,
)
from train import SYSTEM_PROMPT, rollout_once


class CharTokenizer:
    chat_template = "fake-template"
    pad_token = "<pad>"
    eos_token = "<eos>"

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, chat_template=None):
        rendered = []
        for message in messages:
            rendered.append(f"<{message['role']}>{message['content']}</{message['role']}>")
        if add_generation_prompt:
            rendered.append("<assistant>")
        return "".join(rendered)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) for ch in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(token_id) for token_id in ids)


class TrainingAwareTokenizer(CharTokenizer):
    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, chat_template=None):
        rendered = []
        for message in messages:
            content = message["content"]
            if (
                chat_template == "training-template"
                and message["role"] == "assistant"
                and not content.lstrip().startswith("<think>")
            ):
                content = f"<think>\n\n</think>\n\n{content}"
            rendered.append(f"<{message['role']}>{content}</{message['role']}>")
        if add_generation_prompt:
            rendered.append("<assistant>")
        return "".join(rendered)


class FakeEnv:
    def __init__(self):
        self.commands: list[str] = []

    def reset(self):
        return SimpleNamespace(
            observation=SimpleNamespace(
                command_output="Initial incident state",
                cluster_status_summary="frontend unhealthy",
                hint="Start by triaging the broken pods.",
                steps_taken=0,
                max_steps=15,
            ),
            reward=0.0,
            done=False,
        )

    def step(self, action):
        self.commands.append(action.command)
        if action.command == "kubectl get pods -A":
            return SimpleNamespace(
                observation=SimpleNamespace(
                    command_output="frontend-abc CrashLoopBackOff",
                    cluster_status_summary="frontend still unhealthy",
                    hint="Restart the broken frontend deployment.",
                    steps_taken=1,
                    max_steps=15,
                ),
                reward=0.3,
                done=False,
            )
        if action.command == "kubectl rollout restart deployment/web -n frontend":
            return SimpleNamespace(
                observation=SimpleNamespace(
                    command_output="deployment restarted",
                    cluster_status_summary="all services healthy",
                    hint="Incident resolved.",
                    steps_taken=2,
                    max_steps=15,
                ),
                reward=1.0,
                done=True,
            )
        raise AssertionError(f"Unexpected command: {action.command}")


class ResetFailEnv:
    def reset(self):
        raise RuntimeError("synthetic reset failure")


class InjectionFailEnv:
    def reset(self):
        raise RuntimeError("INJECTION_FAILED: synthetic injection failure")


class TimeoutEnv:
    def __init__(self):
        self.commands: list[str] = []

    def reset(self):
        return SimpleNamespace(
            observation=SimpleNamespace(
                command_output="Incident still broken",
                cluster_status_summary="frontend unhealthy",
                hint="Try a fix.",
                steps_taken=0,
                max_steps=4,
                termination_reason="",
            ),
            reward=0.0,
            done=False,
        )

    def step(self, action):
        self.commands.append(action.command)
        return SimpleNamespace(
            observation=SimpleNamespace(
                command_output="Timeout -- incident remains unresolved.",
                cluster_status_summary="frontend unhealthy",
                hint="Timeout -- incident remains unresolved.",
                steps_taken=4,
                max_steps=4,
                termination_reason="timeout",
            ),
            reward=-2.0,
            done=True,
        )


class NeverDoneEnv:
    def __init__(self, max_steps: int):
        self.max_steps = max_steps
        self.commands: list[str] = []

    def reset(self):
        return SimpleNamespace(
            observation=SimpleNamespace(
                command_output="Incident still broken",
                cluster_status_summary="frontend unhealthy",
                hint="Keep digging.",
                steps_taken=0,
                max_steps=self.max_steps,
                termination_reason="",
            ),
            reward=0.0,
            done=False,
        )

    def step(self, action):
        self.commands.append(action.command)
        return SimpleNamespace(
            observation=SimpleNamespace(
                command_output=f"still broken after {len(self.commands)}",
                cluster_status_summary="frontend unhealthy",
                hint="Keep investigating.",
                steps_taken=len(self.commands),
                max_steps=self.max_steps,
                termination_reason="",
            ),
            reward=0.25,
            done=False,
        )


def _variant_prompt_token_counts(tokenizer, messages_prefix, variants):
    counts = []
    for variant in variants:
        prompt_text = render_conversation_prompt(
            tokenizer,
            [*messages_prefix, {"role": "user", "content": variant.content}],
        )
        counts.append(len(tokenize_prompt(tokenizer, prompt_text)))
    return counts


def _load_cached_qwen3_tokenizer():
    transformers = pytest.importorskip("transformers")
    snapshot_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-8B" / "snapshots"
    snapshots = sorted(snapshot_root.glob("*"))
    if not snapshots:
        pytest.skip("Qwen tokenizer is not cached locally")

    return transformers.AutoTokenizer.from_pretrained(
        str(snapshots[-1]),
        local_files_only=True,
        fix_mistral_regex=True,
    )


def test_choose_user_message_variant_drops_cluster_status_before_failing():
    tokenizer = CharTokenizer()
    observation = SimpleNamespace(
        command_output="Short output",
        cluster_status_summary="very-large-cluster-status " * 80,
        hint="Short hint",
        steps_taken=0,
        max_steps=15,
    )

    selection = choose_user_message_variant(
        tokenizer,
        [{"role": "system", "content": "sys"}],
        build_observation_message_variants(observation),
        max_prompt_tokens=160,
    )

    assert selection.over_budget is False
    assert selection.cluster_status_included is False
    assert selection.variant_name == "full_no_snapshot"
    assert selection.compression_stage == 1
    assert "CURRENT CLUSTER STATUS" not in selection.messages[-1]["content"]


def test_feedback_prompt_selection_keeps_full_variant_when_it_fits():
    tokenizer = CharTokenizer()
    observation = SimpleNamespace(
        command_output="frontend healthy",
        cluster_status_summary="frontend healthy",
        hint="Proceed carefully.",
        steps_taken=1,
        max_steps=15,
    )
    command_events = [{
        "command": "kubectl get pods -A",
        "output": "frontend-abc Running",
        "hint": "No issues found.",
    }]

    selection = choose_user_message_variant(
        tokenizer,
        [{"role": "system", "content": "sys"}],
        build_feedback_message_variants(command_events, observation),
        max_prompt_tokens=4096,
    )

    assert selection.variant_name == "full_no_snapshot"
    assert selection.compression_stage == 0
    assert selection.cluster_status_included is False
    assert "CURRENT CLUSTER STATUS" not in selection.messages[-1]["content"]
    assert "$ kubectl get pods -A" not in selection.messages[-1]["content"]


def test_feedback_prompt_selection_falls_back_to_compact_all_events():
    tokenizer = CharTokenizer()
    messages_prefix = [{"role": "system", "content": "sys"}]
    observation = SimpleNamespace(
        command_output="frontend-abc CrashLoopBackOff " * 20,
        cluster_status_summary="frontend unhealthy " * 60,
        hint="Inspect the crashing deployment. " * 18,
        steps_taken=2,
        max_steps=15,
    )
    command_events = [
        {
            "command": "kubectl get pods -A",
            "output": "frontend-abc CrashLoopBackOff " * 80,
            "hint": "Look at recent logs. " * 16,
        },
        {
            "command": "kubectl logs frontend-abc -n frontend",
            "output": "Traceback: failed health check " * 70,
            "hint": "Restart the deployment after fixing it. " * 14,
        },
    ]
    variants = build_feedback_message_variants(command_events, observation)
    counts = _variant_prompt_token_counts(tokenizer, messages_prefix, variants)
    budget = counts[1]

    selection = choose_user_message_variant(
        tokenizer,
        messages_prefix,
        variants,
        max_prompt_tokens=budget,
    )

    assert counts[0] > budget
    assert counts[1] <= budget
    assert selection.variant_name == "compact_all_events"
    assert selection.compression_stage == 1
    assert selection.pre_compression_tokens == counts[0]


def test_feedback_prompt_selection_falls_back_to_compact_latest_event():
    tokenizer = CharTokenizer()
    messages_prefix = [{"role": "system", "content": "sys"}]
    observation = SimpleNamespace(
        command_output="frontend-abc CrashLoopBackOff " * 16,
        cluster_status_summary="frontend unhealthy " * 60,
        hint="Inspect the crashing deployment. " * 18,
        steps_taken=3,
        max_steps=15,
    )
    command_events = [
        {
            "command": "kubectl get pods -A",
            "output": "frontend-abc CrashLoopBackOff " * 120,
            "hint": "Look at recent logs. " * 16,
        },
        {
            "command": "kubectl logs frontend-abc -n frontend",
            "output": "Traceback: failed health check " * 120,
            "hint": "Restart the deployment after fixing it. " * 14,
        },
    ]
    variants = build_feedback_message_variants(command_events, observation)
    counts = _variant_prompt_token_counts(tokenizer, messages_prefix, variants)
    budget = counts[2]

    selection = choose_user_message_variant(
        tokenizer,
        messages_prefix,
        variants,
        max_prompt_tokens=budget,
    )

    assert counts[1] > budget
    assert counts[2] <= budget
    assert selection.variant_name == "compact_latest_event"
    assert selection.compression_stage == 2
    assert "Traceback: failed health check" in selection.messages[-1]["content"]
    assert "frontend-abc CrashLoopBackOff" not in selection.messages[-1]["content"]
    assert "$ kubectl logs frontend-abc -n frontend" not in selection.messages[-1]["content"]


def test_invalid_output_prompt_selection_falls_back_to_compact_variant():
    tokenizer = CharTokenizer()
    messages_prefix = [{"role": "system", "content": "sys"}]
    observation = SimpleNamespace(
        command_output="frontend-abc CrashLoopBackOff " * 20,
        cluster_status_summary="frontend unhealthy " * 60,
        hint="You must emit exactly one kubectl command. " * 18,
        steps_taken=1,
        max_steps=15,
    )
    raw_text = "<think>diagnose slowly</think>\n" + ("explanation " * 140)
    variants = build_invalid_output_message_variants(raw_text, observation)
    counts = _variant_prompt_token_counts(tokenizer, messages_prefix, variants)
    budget = counts[1]

    selection = choose_user_message_variant(
        tokenizer,
        messages_prefix,
        variants,
        max_prompt_tokens=budget,
    )

    assert counts[0] > budget
    assert counts[1] <= budget
    assert selection.variant_name == "compact_no_snapshot"
    assert selection.compression_stage == 1
    assert selection.pre_compression_tokens == counts[0]


def test_invalid_output_prompt_selection_falls_back_to_terse_variant():
    tokenizer = CharTokenizer()
    messages_prefix = [{"role": "system", "content": "sys"}]
    observation = SimpleNamespace(
        command_output="frontend-abc CrashLoopBackOff " * 30,
        cluster_status_summary="frontend unhealthy " * 60,
        hint="You must emit exactly one kubectl command. " * 22,
        steps_taken=2,
        max_steps=15,
    )
    raw_text = "<think>diagnose slowly</think>\n" + ("explanation " * 260)
    variants = build_invalid_output_message_variants(raw_text, observation)
    counts = _variant_prompt_token_counts(tokenizer, messages_prefix, variants)
    budget = counts[2]

    selection = choose_user_message_variant(
        tokenizer,
        messages_prefix,
        variants,
        max_prompt_tokens=budget,
    )

    assert counts[1] > budget
    assert counts[2] <= budget
    assert selection.variant_name == "terse_no_snapshot"
    assert selection.compression_stage == 2


def test_rollout_once_inserts_env_feedback_between_turns(monkeypatch, tmp_path):
    tokenizer = CharTokenizer()
    env = FakeEnv()
    trainer = SimpleNamespace(accelerator=SimpleNamespace(is_main_process=True))
    assistant_turns = [
        "<think>\ntriage first\n</think>\n\nkubectl get pods -A",
        "kubectl rollout restart deployment/web -n frontend",
    ]
    rollout_calls: list[str] = []

    def fake_generate_rollout_completions(_trainer, prompts):
        prompt_text = prompts[0]
        rollout_calls.append(prompt_text)
        text = assistant_turns[len(rollout_calls) - 1]
        completion_ids = tokenize_prompt(tokenizer, text)
        return [{
            "prompt_ids": tokenize_prompt(tokenizer, prompt_text),
            "completion_ids": completion_ids,
            "logprobs": [-0.1] * len(completion_ids),
            "text": text,
        }]

    monkeypatch.setenv("AGENT_TRANSCRIPT_LOG", str(tmp_path / "agent_transcripts.jsonl"))
    monkeypatch.setattr(train, "generate_rollout_completions", fake_generate_rollout_completions)

    rollout = rollout_once(
        trainer=trainer,
        env=env,
        tokenizer=tokenizer,
        system_prompt=SYSTEM_PROMPT,
        max_turns=2,
        max_prompt_tokens=4096,
        max_episode_tokens=4096,
        rollout_chat_template=None,
    )

    initial_observation = env.reset().observation
    initial_prompt = choose_user_message_variant(
        tokenizer,
        [{"role": "system", "content": SYSTEM_PROMPT}],
        build_observation_message_variants(initial_observation),
        max_prompt_tokens=4096,
    )
    prompt_ids = initial_prompt.prompt_ids
    assistant_one_ids = tokenize_prompt(tokenizer, assistant_turns[0])
    turn_one_feedback = choose_user_message_variant(
        tokenizer,
        initial_prompt.messages + [{"role": "assistant", "content": assistant_turns[0]}],
        build_feedback_message_variants(
            [{
                "command": "kubectl get pods -A",
                "output": "frontend-abc CrashLoopBackOff",
                "hint": "Restart the broken frontend deployment.",
            }],
            SimpleNamespace(
                command_output="frontend-abc CrashLoopBackOff",
                cluster_status_summary="frontend still unhealthy",
                hint="Restart the broken frontend deployment.",
                steps_taken=1,
                max_steps=15,
            ),
        ),
        max_prompt_tokens=4096,
    )
    env_delta_ids = turn_one_feedback.prompt_ids[len(prompt_ids + assistant_one_ids) :]
    assistant_two_ids = tokenize_prompt(tokenizer, assistant_turns[1])

    assert env.commands == [
        "kubectl get pods -A",
        "kubectl rollout restart deployment/web -n frontend",
    ]
    assert rollout["prompt_ids"] == prompt_ids
    assert rollout["completion_ids"] == assistant_one_ids + env_delta_ids + assistant_two_ids
    assert rollout["env_mask"] == (
        [1] * len(assistant_one_ids)
        + [0] * len(env_delta_ids)
        + [1] * len(assistant_two_ids)
    )
    assert rollout["logprobs"] == (
        [-0.1] * len(assistant_one_ids)
        + [0.0] * len(env_delta_ids)
        + [-0.1] * len(assistant_two_ids)
    )
    assert len(rollout["completion_ids"]) == len(rollout["logprobs"]) == len(rollout["env_mask"])
    assert rollout["total_reward"] == pytest.approx(1.3)


def test_rollout_once_returns_synthetic_reset_failed_episode(monkeypatch, tmp_path):
    tokenizer = CharTokenizer()
    env = ResetFailEnv()
    trainer = SimpleNamespace(accelerator=SimpleNamespace(is_main_process=True))

    monkeypatch.setenv("AGENT_TRANSCRIPT_LOG", str(tmp_path / "agent_transcripts.jsonl"))

    rollout = rollout_once(
        trainer=trainer,
        env=env,
        tokenizer=tokenizer,
        system_prompt=SYSTEM_PROMPT,
        max_turns=0,
        max_prompt_tokens=4096,
        max_episode_tokens=4096,
        rollout_chat_template=None,
    )

    assert rollout["prompt_ids"]
    assert rollout["completion_ids"]
    assert rollout["env_mask"] == [0]
    assert rollout["logprobs"] == [0.0]
    assert rollout["total_reward"] == pytest.approx(-2.0)
    assert rollout["termination_reason"] == "reset_failed"
    assert rollout["alignment_fallback_count"] == 0


def test_rollout_once_returns_masked_injection_failed_episode(monkeypatch, tmp_path):
    tokenizer = CharTokenizer()
    env = InjectionFailEnv()
    trainer = SimpleNamespace(accelerator=SimpleNamespace(is_main_process=True))

    monkeypatch.setenv("AGENT_TRANSCRIPT_LOG", str(tmp_path / "agent_transcripts.jsonl"))

    rollout = rollout_once(
        trainer=trainer,
        env=env,
        tokenizer=tokenizer,
        system_prompt=SYSTEM_PROMPT,
        max_turns=0,
        max_prompt_tokens=4096,
        max_episode_tokens=4096,
        rollout_chat_template=None,
    )

    assert rollout["prompt_ids"]
    assert rollout["completion_ids"]
    assert rollout["env_mask"] == [0]
    assert rollout["logprobs"] == [0.0]
    assert rollout["total_reward"] == pytest.approx(-1.0)
    assert rollout["termination_reason"] == "injection_failed"


def test_rollout_once_keeps_env_timeout_reward(monkeypatch, tmp_path):
    tokenizer = CharTokenizer()
    env = TimeoutEnv()
    trainer = SimpleNamespace(accelerator=SimpleNamespace(is_main_process=True))
    assistant_text = "kubectl get pods -A"

    def fake_generate_rollout_completions(_trainer, prompts):
        prompt_text = prompts[0]
        completion_ids = tokenize_prompt(tokenizer, assistant_text)
        return [{
            "prompt_ids": tokenize_prompt(tokenizer, prompt_text),
            "completion_ids": completion_ids,
            "logprobs": [-0.1] * len(completion_ids),
            "text": assistant_text,
        }]

    monkeypatch.setenv("AGENT_TRANSCRIPT_LOG", str(tmp_path / "agent_transcripts.jsonl"))
    monkeypatch.setattr(train, "generate_rollout_completions", fake_generate_rollout_completions)

    rollout = rollout_once(
        trainer=trainer,
        env=env,
        tokenizer=tokenizer,
        system_prompt=SYSTEM_PROMPT,
        max_turns=0,
        max_prompt_tokens=4096,
        max_episode_tokens=4096,
        rollout_chat_template=None,
    )

    assert env.commands == ["kubectl get pods -A"]
    assert rollout["total_reward"] == pytest.approx(-2.0)
    assert rollout["termination_reason"] == "timeout"


@pytest.mark.parametrize("progress, expected", [(0.0, -2.0), (0.4, -1.4)])
def test_running_out_of_tokens_never_pays_like_a_fix(monkeypatch, tmp_path, progress, expected):
    tokenizer = CharTokenizer()
    assistant_text = "kubectl get pods -A"
    observation = SimpleNamespace(
        command_output="ok", cluster_status_summary="", active_alerts=[], steps_taken=1,
        max_steps=15, hint="", termination_reason="", progress=progress,
    )
    resets = []

    def reset(**kwargs):
        resets.append(kwargs)
        return SimpleNamespace(observation=observation, reward=0.0, done=False)

    env = SimpleNamespace(
        reset=reset,
        step=lambda _action: SimpleNamespace(observation=observation, reward=1.0, done=False),
    )

    def fake_generate_rollout_completions(_trainer, prompts):
        completion_ids = tokenize_prompt(tokenizer, assistant_text)
        return [{
            "prompt_ids": tokenize_prompt(tokenizer, prompts[0]),
            "completion_ids": completion_ids,
            "logprobs": [-0.1] * len(completion_ids),
            "text": assistant_text,
        }]

    monkeypatch.setenv("AGENT_TRANSCRIPT_LOG", str(tmp_path / "agent_transcripts.jsonl"))
    monkeypatch.setattr(train, "generate_rollout_completions", fake_generate_rollout_completions)

    plan = {"seed": 1, "fault_type": "oom_kill", "difficulty": 0.2}
    rollout = rollout_once(
        trainer=SimpleNamespace(accelerator=SimpleNamespace(is_main_process=True)),
        env=env,
        tokenizer=tokenizer,
        system_prompt=SYSTEM_PROMPT,
        max_turns=0,
        max_prompt_tokens=100_000,
        max_episode_tokens=len(SYSTEM_PROMPT) + 1000,
        reset_kwargs=plan,
    )

    assert resets == [plan]
    assert rollout["num_steps"] > 2
    assert rollout["termination_reason"] == "episode_token_budget"
    assert rollout["total_reward"] == pytest.approx(expected)


def test_resolve_effective_max_turns_uses_assistant_safety_cap_when_max_turns_zero():
    observation = SimpleNamespace(max_steps=3)

    assert train._resolve_effective_max_turns(0, observation) == 11


def test_resolve_effective_max_turns_honors_explicit_turn_cap():
    observation = SimpleNamespace(max_steps=3)

    assert train._resolve_effective_max_turns(5, observation) == 5


def test_rollout_once_uses_local_prompt_ids_when_vllm_prompt_ids_drift(monkeypatch, tmp_path, caplog):
    tokenizer = CharTokenizer()
    env = FakeEnv()
    trainer = SimpleNamespace(accelerator=SimpleNamespace(is_main_process=True))
    assistant_turns = [
        "kubectl get pods -A",
        "kubectl rollout restart deployment/web -n frontend",
    ]
    rollout_calls: list[str] = []

    def fake_generate_rollout_completions(_trainer, prompts):
        prompt_text = prompts[0]
        call_idx = len(rollout_calls)
        rollout_calls.append(prompt_text)
        text = assistant_turns[call_idx]
        completion_ids = tokenize_prompt(tokenizer, text)
        prompt_ids = tokenize_prompt(tokenizer, prompt_text)
        if call_idx == 1:
            prompt_ids = [999999, *prompt_ids]
        return [{
            "prompt_ids": prompt_ids,
            "completion_ids": completion_ids,
            "logprobs": [-0.1] * len(completion_ids),
            "text": text,
        }]

    monkeypatch.setenv("AGENT_TRANSCRIPT_LOG", str(tmp_path / "agent_transcripts.jsonl"))
    monkeypatch.setattr(train, "generate_rollout_completions", fake_generate_rollout_completions)

    with caplog.at_level("WARNING"):
        rollout = rollout_once(
            trainer=trainer,
            env=env,
            tokenizer=tokenizer,
            system_prompt=SYSTEM_PROMPT,
            max_turns=2,
            max_prompt_tokens=4096,
            max_episode_tokens=4096,
            rollout_chat_template=None,
        )

    assert env.commands == [
        "kubectl get pods -A",
        "kubectl rollout restart deployment/web -n frontend",
    ]
    assert rollout["total_reward"] == pytest.approx(1.3)
    assert any(
        "vLLM prompt ids differ from local tokenizer" in record.getMessage()
        for record in caplog.records
    )


def test_rollout_once_uses_tokenizer_decoded_completion_text_for_alignment(monkeypatch, tmp_path):
    tokenizer = TrainingAwareTokenizer()
    env = FakeEnv()
    trainer = SimpleNamespace(accelerator=SimpleNamespace(is_main_process=True))
    assistant_turns = [
        "kubectl get pods -A",
        "<think>\ntriage first\n</think>\n\nkubectl rollout restart deployment/web -n frontend",
    ]
    returned_text = [
        assistant_turns[0],
        "kubectl rollout restart deployment/web -n frontend",
    ]
    rollout_calls: list[str] = []

    def fake_generate_rollout_completions(_trainer, prompts):
        prompt_text = prompts[0]
        call_idx = len(rollout_calls)
        rollout_calls.append(prompt_text)
        completion_ids = tokenize_prompt(tokenizer, assistant_turns[call_idx])
        return [{
            "prompt_ids": tokenize_prompt(tokenizer, prompt_text),
            "completion_ids": completion_ids,
            "logprobs": [-0.1] * len(completion_ids),
            "text": returned_text[call_idx],
        }]

    monkeypatch.setenv("AGENT_TRANSCRIPT_LOG", str(tmp_path / "agent_transcripts.jsonl"))
    monkeypatch.setattr(train, "generate_rollout_completions", fake_generate_rollout_completions)

    rollout = rollout_once(
        trainer=trainer,
        env=env,
        tokenizer=tokenizer,
        system_prompt=SYSTEM_PROMPT,
        max_turns=2,
        max_prompt_tokens=4096,
        max_episode_tokens=4096,
        rollout_chat_template="training-template",
    )

    assert env.commands == [
        "kubectl get pods -A",
        "kubectl rollout restart deployment/web -n frontend",
    ]
    assert rollout["total_reward"] == pytest.approx(1.3)


def test_rollout_once_falls_back_to_env_masked_history_when_alignment_fails(monkeypatch, tmp_path, caplog):
    tokenizer = TrainingAwareTokenizer()
    env = FakeEnv()
    trainer = SimpleNamespace(accelerator=SimpleNamespace(is_main_process=True))
    assistant_turns = [
        "kubectl get pods -A",
        "kubectl rollout restart deployment/web -n frontend",
    ]
    rollout_calls: list[str] = []
    original_alignment = train.build_assistant_history_alignment
    alignment_calls = {"count": 0}

    def fake_generate_rollout_completions(_trainer, prompts):
        prompt_text = prompts[0]
        call_idx = len(rollout_calls)
        rollout_calls.append(prompt_text)
        completion_ids = tokenize_prompt(tokenizer, assistant_turns[call_idx])
        return [{
            "prompt_ids": tokenize_prompt(tokenizer, prompt_text),
            "completion_ids": completion_ids,
            "logprobs": [-0.1] * len(completion_ids),
            "text": assistant_turns[call_idx],
        }]

    def flaky_alignment(*args, **kwargs):
        alignment_calls["count"] += 1
        if alignment_calls["count"] == 2:
            raise ValueError("synthetic alignment failure")
        return original_alignment(*args, **kwargs)

    monkeypatch.setenv("AGENT_TRANSCRIPT_LOG", str(tmp_path / "agent_transcripts.jsonl"))
    monkeypatch.setattr(train, "generate_rollout_completions", fake_generate_rollout_completions)
    monkeypatch.setattr(train, "build_assistant_history_alignment", flaky_alignment)

    with caplog.at_level("WARNING"):
        rollout = rollout_once(
            trainer=trainer,
            env=env,
            tokenizer=tokenizer,
            system_prompt=SYSTEM_PROMPT,
            max_turns=2,
            max_prompt_tokens=4096,
            max_episode_tokens=4096,
            rollout_chat_template="training-template",
        )

    assert env.commands == [
        "kubectl get pods -A",
        "kubectl rollout restart deployment/web -n frontend",
    ]
    assert rollout["total_reward"] == pytest.approx(1.3)
    assert any(
        "falling back to env-masked canonical assistant history" in record.getMessage()
        for record in caplog.records
    )
    assert any(
        "contains_end_think_tag=False starts_with_newline=False" in record.getMessage()
        for record in caplog.records
    )


def test_get_rollout_chat_template_leaves_non_qwen_templates_unchanged(monkeypatch):
    tokenizer = SimpleNamespace(chat_template="fake-template")
    plain_template = "{{- '<assistant>' + content }}"

    monkeypatch.setattr(
        rollout_transcript,
        "get_training_chat_template",
        lambda _tokenizer: plain_template,
    )

    assert get_rollout_chat_template(tokenizer) == plain_template
    assert is_qwen3_acc_thinking_template(plain_template) is False


def test_get_rollout_chat_template_switches_qwen_rewriting_templates(monkeypatch):
    tokenizer = SimpleNamespace(chat_template="fake-template")
    stock_qwen_template = (
        "{%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n"
        "{{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}"
    )

    monkeypatch.setattr(
        rollout_transcript,
        "get_training_chat_template",
        lambda _tokenizer: stock_qwen_template,
    )

    chat_template = get_rollout_chat_template(tokenizer)

    assert chat_template != stock_qwen_template
    assert is_qwen3_acc_thinking_template(chat_template)


def test_qwen_rollout_chat_template_matches_no_thinking_prompt_on_first_turn():
    tokenizer = _load_cached_qwen3_tokenizer()
    rollout_chat_template = get_rollout_chat_template(tokenizer)

    assert rollout_chat_template is not None
    assert is_qwen3_acc_thinking_template(rollout_chat_template)

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "CURRENT OBSERVATION:\nfrontend CrashLoopBackOff"},
    ]

    assert render_conversation_prompt(
        tokenizer,
        messages,
        chat_template=rollout_chat_template,
    ) == apply_chat_template_without_thinking(tokenizer, messages)


@pytest.mark.parametrize(
    "assistant_text",
    [
        "kubectl get pods -A",
        "<think>triage first</think>\n\nkubectl get pods -A",
    ],
    ids=["plain-command", "compact-think"],
)
def test_qwen_rollout_chat_template_preserves_exact_append_for_assistant_history(assistant_text):
    tokenizer = _load_cached_qwen3_tokenizer()
    rollout_chat_template = get_rollout_chat_template(tokenizer)

    assert rollout_chat_template is not None
    assert is_qwen3_acc_thinking_template(rollout_chat_template)

    prompt_messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]
    followup_messages = prompt_messages + [
        {"role": "assistant", "content": assistant_text},
        {"role": "user", "content": "frontend-abc CrashLoopBackOff"},
    ]

    generation_prompt_ids = tokenize_prompt(
        tokenizer,
        render_conversation_prompt(
            tokenizer,
            prompt_messages,
            chat_template=rollout_chat_template,
        ),
    )
    assistant_ids = tokenize_prompt(tokenizer, assistant_text)
    followup_prompt_ids = tokenize_prompt(
        tokenizer,
        render_conversation_prompt(
            tokenizer,
            followup_messages,
            chat_template=rollout_chat_template,
        ),
    )

    alignment = build_assistant_history_alignment(
        tokenizer,
        prompt_messages,
        assistant_text,
        assistant_ids,
        [-0.1] * len(assistant_ids),
        chat_template=rollout_chat_template,
    )

    assert alignment.prefix_ids == []
    assert alignment.suffix_ids
    assert followup_prompt_ids[: len(generation_prompt_ids + assistant_ids)] == generation_prompt_ids + assistant_ids
    assert followup_prompt_ids[
        : len(
            generation_prompt_ids
            + alignment.completion_ids
            + alignment.suffix_ids
        )
    ] == (
        generation_prompt_ids
        + alignment.completion_ids
        + alignment.suffix_ids
    )
