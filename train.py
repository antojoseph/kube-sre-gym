"""
GRPO Training Script — K8s SRE Agent

Multi-GPU architecture (all 8 GPUs active):
  GPUs 0-4: Training (5-GPU DDP, BF16 LoRA)
  GPUs 5-6: Judge vLLM (Nemotron-120B FP8, TP=2, separate judge-venv, port 8002)
  GPU 7:    Agent vLLM (Qwen3-8B, trl vllm-serve --enforce_eager, port 8000)

  16 env workers on ports 8010-8025, each with WORKER_ID namespace isolation.
  Rollout_func runs on rank 0 only (TRL server mode DDP).

Launch:
  bash deploy/setup.sh         # one-time: k3s, venvs, models, sample app
  bash launch_optimized.sh 16  # starts everything in tmux 'sre-opt'
"""

from __future__ import annotations
import contextlib

import argparse
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path
from threading import Lock

# Lock for vLLM generation — colocate mode is NOT thread-safe.
# Multiple threads can run K8s operations in parallel, but generation
# must be serialized to avoid vLLM scheduler KeyError race condition.
_vllm_lock = Lock()
_prompt_budget_log_lock = Lock()
_alignment_fallback_sample_lock = Lock()
_alignment_fallback_sample_written = False

# Help PyTorch reuse fragmented GPU memory (critical for TRL+vLLM colocate on 80GB)
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

# Silence TRL experimental warning for rollout_func
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")

import torch
from accelerate import PartialState
from accelerate.utils import gather_object
from datasets import Dataset
from transformers import AutoTokenizer

from peft import LoraConfig
from transformers import TrainerCallback, TrainerControl, TrainerState, TrainingArguments
from trl import GRPOConfig, GRPOTrainer
from trl.experimental.openenv import generate_rollout_completions

try:
    from .agent_prompt import build_system_prompt
except ImportError:
    from agent_prompt import build_system_prompt

# Requires: pip install -e ".[train]"  (from repo root)
try:
    from kube_sre_gym import KubeSreGymEnv, KubeSreGymAction
except ImportError:
    from . import KubeSreGymEnv, KubeSreGymAction

try:
    from .models import unresolved_reward
    from .server.curriculum import GroupFaultPlanner
except ImportError:
    from models import unresolved_reward
    from server.curriculum import GroupFaultPlanner

try:
    from .prompt_utils import apply_chat_template_without_thinking, parse_commands, strip_think_blocks
    from .rollout_transcript import (
        PromptSelection,
        RolloutTranscript,
        build_assistant_history_alignment,
        build_feedback_message_variants,
        build_invalid_output_message_variants,
        build_observation_message_variants,
        count_prompt_tokens,
        format_observation,
        get_rollout_chat_template,
        is_qwen3_acc_thinking_template,
        choose_user_message_variant,
        render_assistant_history_ids,
    )
except ImportError:
    from prompt_utils import apply_chat_template_without_thinking, parse_commands, strip_think_blocks
    from rollout_transcript import (
        PromptSelection,
        RolloutTranscript,
        build_assistant_history_alignment,
        build_feedback_message_variants,
        build_invalid_output_message_variants,
        build_observation_message_variants,
        count_prompt_tokens,
        format_observation,
        get_rollout_chat_template,
        is_qwen3_acc_thinking_template,
        choose_user_message_variant,
        render_assistant_history_ids,
    )


# ---- TRL 0.29.0 / vLLM 0.11.x compatibility ----
# TRL 0.29.0 expects vLLM logprobs as list-of-lists (top-k per token),
# but vLLM 0.11.x returns plain floats. Patch until TRL releases a fix.
# See: https://github.com/huggingface/trl/issues/4159

_orig_vllm_gen = None

def _patch_vllm_generate(trainer):
    """Wrap vLLM generate to ensure logprobs are in top-k list format."""
    global _orig_vllm_gen
    if _orig_vllm_gen is not None or not hasattr(trainer, 'vllm_generation'):
        return
    _orig_vllm_gen = trainer.vllm_generation.generate

    def _wrapped_generate(**kwargs):
        result = _orig_vllm_gen(**kwargs)
        prompt_ids, completion_ids, logprobs, *rest = result
        # If logprobs are plain floats, wrap them in lists for TRL's lp[0]
        if logprobs and logprobs[0] and isinstance(logprobs[0][0], float):
            logprobs = [[[lp] for lp in seq] for seq in logprobs]
        return (prompt_ids, completion_ids, logprobs, *rest)

    trainer.vllm_generation.generate = _wrapped_generate

def patch_trl_vllm_compat():
    """Apply TRL/vLLM compatibility patches. Call before trainer.train()."""
    _orig_train = GRPOTrainer.train

    def _patched_train(self, *args, **kwargs):
        _patch_vllm_generate(self)
        return _orig_train(self, *args, **kwargs)

    GRPOTrainer.train = _patched_train

# Auto-apply patches when running as script
if __name__ != "__main__":
    # Module import — patches available but not auto-applied
    pass
else:
    patch_trl_vllm_compat()

# Patch vLLM LLM to always use enforce_eager=True (required for Qwen3 thinking mode).
# Without this, CUDA graphs produce garbled output in colocate mode.
import vllm as _vllm
_original_LLM = _vllm.LLM
def _patched_LLM(*args, **kwargs):
    kwargs.setdefault('enforce_eager', True)
    return _original_LLM(*args, **kwargs)
_vllm.LLM = _patched_LLM

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ============================================================
# System prompt
# ============================================================

SYSTEM_PROMPT = build_system_prompt()


# ============================================================
# Args
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GRPO training for K8s SRE agent")
    parser.add_argument("--model-id", default="Qwen/Qwen3-8B", help="Agent model to fine-tune")
    parser.add_argument("--env-url", default="http://localhost:8000", help="OpenEnv server base URL (worker 0)")
    parser.add_argument("--num-env-workers", type=int, default=1, help="Parallel env workers (each on consecutive ports)")
    parser.add_argument("--dataset-size", type=int, default=50, help="Number of training episodes")
    parser.add_argument(
        "--max-turns",
        type=int,
        default=0,
        help="Max assistant turns per episode (0 derives a safety cap from observation.max_steps)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max tokens per agent response")
    parser.add_argument("--max-episode-tokens", type=int, default=12288,
                        help="Hard cap for accumulated prompt+completion tokens in one episode")
    parser.add_argument("--num-generations", type=int, default=8, help="G for GRPO (8+ recommended for stable advantage estimation)")
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--num-epochs", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=8000,
                        help="Safety cap for GRPO training steps in manual-stop mode")
    parser.add_argument("--enable-early-stop", action="store_true",
                        help="Enable mastery-based early stopping before the safety cap")
    parser.add_argument("--early-stop-threshold", type=float, default=0.75,
                        help="Resolution rate to trigger early stopping when --enable-early-stop is set")
    parser.add_argument("--early-stop-window", type=int, default=50,
                        help="Episode window for early stopping when --enable-early-stop is set")
    parser.add_argument("--save-steps", type=int, default=10)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--push-to-hub",
        action="store_true",
        help="Push model to HF Hub after training (unsupported in FSDP2 checkpoint-only mode)",
    )
    parser.add_argument("--hub-repo", default=None, help="HF Hub repo, e.g. your-name/k8s-sre-agent")
    parser.add_argument(
        "--vllm-mode", choices=("colocate", "server"), default="colocate",
        help="vLLM mode: colocate (1 GPU) or server (separate vLLM process)",
    )
    parser.add_argument("--vllm-server-url", default="http://localhost:8001", help="vLLM server URL (server mode)")
    parser.add_argument("--vllm-server-timeout", type=float, default=60.0, help="Seconds to wait for the vLLM server")
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.5, help="vLLM GPU memory fraction (0.0-1.0)")
    parser.add_argument("--max-prompt-tokens", type=int, default=7680, help="Hard cap for rendered prompt tokens")
    parser.add_argument("--temperature", type=float, default=1.3)  # T>1 for 8B+ models to prevent premature convergence
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--lora-r", type=int, default=64, help="LoRA rank")
    parser.add_argument("--lora-alpha", type=int, default=128, help="LoRA alpha (typically 2x rank)")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout")
    parser.add_argument("--report-to", default="none", choices=("tensorboard", "wandb", "none"),
                        help="Logging backend for reward curves (default: none, uses CSV instead)")
    parser.add_argument("--reward-log", default="reward_log.csv",
                        help="CSV file for per-episode reward logging")
    return parser.parse_args()


# ============================================================
# Helpers
# ============================================================

def sanitize_name(name: str) -> str:
    return name.replace("/", "-")


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "... (truncated)"


def _sentinel_token_ids(tokenizer) -> list[int]:
    for candidate in ("x", ".", " "):
        token_ids = list(tokenizer(candidate, add_special_tokens=False)["input_ids"])
        if token_ids:
            return [token_ids[0]]
    for attr in ("unk_token_id", "eos_token_id", "pad_token_id"):
        token_id = getattr(tokenizer, attr, None)
        if token_id is not None:
            return [int(token_id)]
    return [0]

def format_history(
    history: list[dict],
    *,
    max_entries: int = 6,
    max_output_chars: int = 160,
    max_feedback_chars: int = 160,
) -> str:
    """Format conversation history into a condensed summary for the agent."""
    if not history:
        return ""
    lines = ["PREVIOUS COMMANDS AND RESULTS:"]
    for entry in history[-max_entries:]:
        cmd = entry["command"]
        output = _truncate_text(entry.get("output", ""), max_output_chars)
        feedback = _truncate_text(entry.get("feedback", ""), max_feedback_chars)
        lines.append(f"$ {cmd}")
        lines.append(f"  Output: {output}")
        if feedback:
            lines.append(f"  Feedback: {feedback}")
    return "\n".join(lines)


def build_bounded_prompt(
    tokenizer,
    system_prompt: str,
    observation,
    conversation_history: list[dict],
    *,
    max_prompt_tokens: int,
) -> dict[str, object]:
    history_slice = conversation_history[-6:]
    include_cluster_status = True

    while True:
        history_text = format_history(
            history_slice,
            max_entries=6,
            max_output_chars=160,
            max_feedback_chars=160,
        )
        obs_text = format_observation(observation, include_cluster_status=include_cluster_status)
        if history_text:
            user_prompt = f"{history_text}\n\n---\n\nCURRENT OBSERVATION:\n{obs_text}"
        else:
            user_prompt = obs_text

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        prompt_text = apply_chat_template(tokenizer, messages)
        prompt_tokens = count_prompt_tokens(tokenizer, prompt_text)
        snapshot_chars = len(getattr(observation, "cluster_status_summary", "") or "") if include_cluster_status else 0

        if prompt_tokens <= max_prompt_tokens:
            return {
                "prompt_text": prompt_text,
                "prompt_tokens": prompt_tokens,
                "history_entries": len(history_slice),
                "cluster_status_included": include_cluster_status,
                "snapshot_chars": snapshot_chars,
                "over_budget": False,
            }

        if history_slice:
            history_slice = history_slice[1:]
            continue

        if include_cluster_status and getattr(observation, "cluster_status_summary", ""):
            include_cluster_status = False
            continue

        return {
            "prompt_text": prompt_text,
            "prompt_tokens": prompt_tokens,
            "history_entries": 0,
            "cluster_status_included": include_cluster_status,
            "snapshot_chars": snapshot_chars,
            "over_budget": True,
        }


def apply_chat_template(tokenizer, messages):
    """Render a prompt with thinking disabled and no empty think preamble."""
    return apply_chat_template_without_thinking(tokenizer, messages)


def _append_jsonl_record(path: str | os.PathLike[str], record: dict[str, object]) -> None:
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _write_agent_transcript(
    *,
    total_reward: float,
    termination_reason: str,
    result_done: bool,
    conversation_history: list[dict],
) -> None:
    transcript_path = os.environ.get("AGENT_TRANSCRIPT_LOG", "agent_transcripts.jsonl")
    agent_transcript = {
        "total_reward": total_reward,
        "num_steps": len(conversation_history),
        "resolved": result_done and total_reward > 0,
        "termination_reason": termination_reason,
        "conversation": conversation_history,
    }
    _append_jsonl_record(transcript_path, agent_transcript)


def _resolve_effective_max_turns(max_turns: int, observation) -> int:
    env_max_steps = int(getattr(observation, "max_steps", 0) or 0)
    if max_turns > 0:
        return max_turns
    if env_max_steps > 0:
        return max(env_max_steps * 2, env_max_steps + 8)
    return 24


def _turn_cap_termination_reason(max_turns: int) -> str:
    return "trainer_turn_cap" if max_turns > 0 else "assistant_turn_safety_cap"


def _classify_reset_failure(exc: Exception) -> str:
    if exc.__class__.__name__ == "InjectionFailedError":
        return "injection_failed"
    if "INJECTION_FAILED:" in str(exc):
        return "injection_failed"
    return "reset_failed"


def _normalize_rollout_episode(
    rollout: dict[str, object],
    *,
    tokenizer,
    prompt_fallback_ids: list[int] | None = None,
) -> dict[str, object]:
    prompt_ids = list(rollout.get("prompt_ids", []) or [])
    completion_ids = list(rollout.get("completion_ids", []) or [])
    logprobs = list(rollout.get("logprobs", []) or [])
    env_mask = list(rollout.get("env_mask", []) or [])
    sentinel_ids = _sentinel_token_ids(tokenizer)

    if not prompt_ids:
        prompt_ids = list(prompt_fallback_ids or sentinel_ids)
    if not completion_ids:
        completion_ids = list(sentinel_ids)
        logprobs = [0.0] * len(completion_ids)
        env_mask = [0] * len(completion_ids)
    if len(logprobs) != len(completion_ids):
        logprobs = [0.0] * len(completion_ids)
    if len(env_mask) != len(completion_ids):
        env_mask = [0] * len(completion_ids)

    rollout["prompt_ids"] = prompt_ids
    rollout["completion_ids"] = completion_ids
    rollout["logprobs"] = logprobs
    rollout["env_mask"] = env_mask
    return rollout


def _persist_alignment_fallback_sample(
    *,
    path: Path | None,
    is_main_process: bool,
    record: dict[str, object],
) -> None:
    global _alignment_fallback_sample_written
    if path is None or not is_main_process:
        return

    with _alignment_fallback_sample_lock:
        if _alignment_fallback_sample_written:
            return
        _append_jsonl_record(path, record)
        _alignment_fallback_sample_written = True


def _first_mismatch_index(expected: list[int], actual: list[int]) -> int | None:
    for idx, (expected_id, actual_id) in enumerate(zip(expected, actual)):
        if expected_id != actual_id:
            return idx
    if len(expected) != len(actual):
        return min(len(expected), len(actual))
    return None


def _checkpoint_step(path: Path) -> int | None:
    if not path.is_dir() or not path.name.startswith("checkpoint-"):
        return None
    suffix = path.name.removeprefix("checkpoint-")
    return int(suffix) if suffix.isdigit() else None


def resolve_final_checkpoint_dir(output_dir: Path, global_step: int | None) -> Path | None:
    if global_step is not None:
        exact_checkpoint = output_dir / f"checkpoint-{global_step}"
        if _checkpoint_step(exact_checkpoint) is not None:
            return exact_checkpoint

    checkpoints: list[tuple[int, Path]] = []
    if output_dir.exists():
        for child in output_dir.iterdir():
            step = _checkpoint_step(child)
            if step is not None:
                checkpoints.append((step, child))

    if not checkpoints:
        return None

    checkpoints.sort(key=lambda item: item[0])
    return checkpoints[-1][1]


def validate_fsdp2_finalization_config(args: argparse.Namespace, *, is_fsdp2: bool) -> None:
    if not is_fsdp2:
        return
    if args.push_to_hub:
        raise ValueError(
            "FSDP2 checkpoint-only finalization does not support --push-to-hub because "
            "Trainer.push_to_hub() re-enters the distributed full-state save path. "
            "Use the final checkpoint directory instead."
        )
    if args.save_steps <= 0:
        raise ValueError(
            "FSDP2 checkpoint-only finalization requires --save-steps > 0 so training "
            "writes checkpoint-* directories."
        )
    if args.max_steps > 0 and args.save_steps > args.max_steps:
        raise ValueError(
            "FSDP2 checkpoint-only finalization requires at least one checkpoint before "
            f"training ends; got save_steps={args.save_steps} > max_steps={args.max_steps}."
        )


def finalize_training_artifacts(
    trainer,
    output_dir: Path,
    reward_log_path: Path,
    *,
    is_main_process: bool,
    push_to_hub: bool,
    hub_repo: str | None,
) -> Path | None:
    is_fsdp2 = getattr(getattr(trainer, "accelerator", None), "is_fsdp2", False)
    if is_fsdp2:
        if push_to_hub:
            raise ValueError(
                "FSDP2 checkpoint-only finalization does not support push_to_hub in the "
                "post-train finalization path."
            )
        final_checkpoint = resolve_final_checkpoint_dir(
            output_dir,
            getattr(getattr(trainer, "state", None), "global_step", None),
        )
        if is_main_process:
            if final_checkpoint is not None:
                logger.info("FSDP2 checkpoint-only finalization: final artifact is %s", final_checkpoint)
            else:
                logger.warning(
                    "FSDP2 checkpoint-only finalization found no checkpoint under %s; "
                    "skipping root model export",
                    output_dir,
                )
            logger.info("Reward log: %s", reward_log_path)
        return final_checkpoint

    trainer.save_model(str(output_dir))
    if is_main_process:
        logger.info("Model saved to %s", output_dir)
        logger.info("Reward log: %s", reward_log_path)

    if push_to_hub and hub_repo:
        trainer.push_to_hub()
        if is_main_process:
            logger.info("Model pushed to https://huggingface.co/%s", hub_repo)

    return output_dir


def _log_prompt_budget_selection(
    selection: PromptSelection,
    *,
    reason: str,
    turn: int | None,
    is_main_process: bool,
    prompt_budget_event_counter: list[int] | None,
) -> None:
    if not is_main_process:
        return
    if selection.compression_stage <= 0 and not selection.over_budget:
        return

    turn_label = "Initial prompt" if turn is None else f"Turn {turn}"
    log_fn = logger.warning if selection.over_budget else logger.info
    log_fn(
        "%s %s prompt compression: stage=%s variant=%s tokens=%s pre_compression_tokens=%s "
        "cluster_status_included=%s snapshot_chars=%s",
        turn_label,
        reason,
        selection.compression_stage,
        selection.variant_name,
        selection.prompt_tokens,
        selection.pre_compression_tokens,
        selection.cluster_status_included,
        selection.snapshot_chars,
    )

    if prompt_budget_event_counter is None:
        return

    try:
        import wandb
        if wandb.run is None:
            return
        with _prompt_budget_log_lock:
            prompt_budget_event_counter[0] += 1
            wandb.log({
                "prompt_budget/event": prompt_budget_event_counter[0],
                "prompt_budget/compression_stage": selection.compression_stage,
                "prompt_budget/selected_tokens": selection.prompt_tokens,
                "prompt_budget/pre_compression_tokens": selection.pre_compression_tokens,
            })
    except Exception:
        pass


# ============================================================
# Rollout — one full SRE episode
# ============================================================

def rollout_once(
    trainer: GRPOTrainer,
    env: KubeSreGymEnv,
    tokenizer: AutoTokenizer,
    system_prompt: str,
    max_turns: int,
    max_prompt_tokens: int,
    max_episode_tokens: int,
    rollout_chat_template: str | None = None,
    prompt_budget_event_counter: list[int] | None = None,
    alignment_fallback_log_path: Path | None = None,
    reset_kwargs: dict[str, object] | None = None,
) -> dict[str, object]:
    """Run one full K8s incident episode with an append-only transcript."""
    is_main_process = getattr(getattr(trainer, "accelerator", None), "is_main_process", True)
    prompt_selection: PromptSelection | None = None
    try:
        result = env.reset(**(reset_kwargs or {}))
    except Exception as exc:
        logger.warning("Episode reset failed: %s", exc)
        termination_reason = _classify_reset_failure(exc)
        total_reward = -1.0 if termination_reason == "injection_failed" else -2.0
        try:
            _write_agent_transcript(
                total_reward=total_reward,
                termination_reason=termination_reason,
                result_done=False,
                conversation_history=[],
            )
        except Exception as transcript_exc:
            logger.warning("Failed to save agent transcript: %s", transcript_exc)
        return _normalize_rollout_episode({
            "prompt_ids": [],
            "completion_ids": [],
            "logprobs": [],
            "env_mask": [],
            "total_reward": total_reward,
            "termination_reason": termination_reason,
            "num_steps": 0,
            "alignment_fallback_count": 0,
        }, tokenizer=tokenizer)

    observation = result.observation
    effective_max_turns = _resolve_effective_max_turns(max_turns, observation)
    step_rewards: list[float] = []
    conversation_history: list[dict] = []
    termination_reason: str | None = None
    alignment_fallback_count = 0
    transcript = RolloutTranscript(messages=[{"role": "system", "content": system_prompt}])
    prompt_selection = choose_user_message_variant(
        tokenizer,
        transcript.messages,
        build_observation_message_variants(observation),
        max_prompt_tokens=max_prompt_tokens,
        chat_template=rollout_chat_template,
    )
    _log_prompt_budget_selection(
        prompt_selection,
        reason="initial observation",
        turn=None,
        is_main_process=is_main_process,
        prompt_budget_event_counter=prompt_budget_event_counter,
    )

    if prompt_selection.over_budget:
        logger.warning(
            "Skipping episode because the initial prompt exceeds budget even after trimming "
            "(tokens=%s, budget=%s, cluster_status_included=%s, snapshot_chars=%s)",
            prompt_selection.prompt_tokens,
            max_prompt_tokens,
            prompt_selection.cluster_status_included,
            prompt_selection.snapshot_chars,
        )
        step_rewards.append(-0.25)
        conversation_history.append({
            "command": "(generation skipped)",
            "output": "Initial prompt exceeded token budget.",
            "reward": -0.25,
            "feedback": "Cluster snapshot omitted but the prompt still did not fit.",
        })
        termination_reason = "initial_prompt_budget"
    else:
        transcript.messages = prompt_selection.messages

    for _turn in range(effective_max_turns):
        if result.done:
            termination_reason = getattr(observation, "termination_reason", "") or "env_done"
            break
        if prompt_selection.over_budget:
            break
        if transcript.total_tokens >= max_episode_tokens:
            logger.info(
                "Stopping episode at turn %s because token cap was reached (total=%s, limit=%s)",
                _turn + 1,
                transcript.total_tokens,
                max_episode_tokens,
            )
            termination_reason = "episode_token_budget"
            break

        prompt_text = prompt_selection.prompt_text
        prompt_tokens = prompt_selection.prompt_tokens
        cluster_status_included = prompt_selection.cluster_status_included
        snapshot_chars = prompt_selection.snapshot_chars

        if is_main_process:
            logger.info(
                "Turn %s prompt stats: tokens=%s cluster_status_included=%s snapshot_chars=%s",
                _turn + 1,
                prompt_tokens,
                cluster_status_included,
                snapshot_chars,
            )

        generation_started = time.perf_counter()
        try:
            with _vllm_lock:
                rollout_outputs = generate_rollout_completions(trainer, [prompt_text])[0]
        except Exception:
            logger.exception(
                "Generation failed at turn %s (prompt_tokens=%s, cluster_status_included=%s, snapshot_chars=%s)",
                _turn + 1,
                prompt_tokens,
                cluster_status_included,
                snapshot_chars,
            )
            raise
        generation_latency = time.perf_counter() - generation_started
        if is_main_process:
            logger.info("Generation latency: %.2fs", generation_latency)

        local_prompt_ids = prompt_selection.prompt_ids
        remote_prompt_ids = list(rollout_outputs.get("prompt_ids", []))
        mismatch_index = _first_mismatch_index(local_prompt_ids, remote_prompt_ids)
        if mismatch_index is not None:
            logger.warning(
                "Turn %s vLLM prompt ids differ from local tokenizer at token %s "
                "(local=%s remote=%s); using local prompt ids for transcript sync",
                _turn + 1,
                mismatch_index,
                len(local_prompt_ids),
                len(remote_prompt_ids),
            )

        try:
            env_tokens = transcript.sync_prompt(local_prompt_ids)
        except ValueError as exc:
            raise ValueError(f"Prompt prefix mismatch at turn {_turn + 1}: {exc}") from exc

        completion_ids = rollout_outputs["completion_ids"]
        completion_logprobs = rollout_outputs["logprobs"]
        assistant_text = tokenizer.decode(
            completion_ids,
            skip_special_tokens=True,
        )
        vllm_text = rollout_outputs.get("text")
        if vllm_text is not None and vllm_text != assistant_text:
            logger.warning(
                "Turn %s vLLM text differs from tokenizer-decoded completion text "
                "(vllm_chars=%s decoded_chars=%s); using decoded text for alignment",
                _turn + 1,
                len(vllm_text),
                len(assistant_text),
            )
        assistant_prefix_ids: list[int] = []
        assistant_suffix_ids: list[int] = []
        if rollout_chat_template is not None:
            try:
                assistant_alignment = build_assistant_history_alignment(
                    tokenizer,
                    transcript.messages,
                    assistant_text,
                    completion_ids,
                    completion_logprobs,
                    chat_template=rollout_chat_template,
                )
            except ValueError as exc:
                contains_end_think_tag = "</think>" in assistant_text
                starts_with_newline = assistant_text.startswith(("\n", "\r"))
                assistant_text_for_history = assistant_text
                try:
                    assistant_history_ids = render_assistant_history_ids(
                        tokenizer,
                        transcript.messages,
                        assistant_text_for_history,
                        chat_template=rollout_chat_template,
                    )
                except ValueError:
                    if not starts_with_newline:
                        raise
                    assistant_text_for_history = assistant_text.lstrip("\r\n")
                    assistant_history_ids = render_assistant_history_ids(
                        tokenizer,
                        transcript.messages,
                        assistant_text_for_history,
                        chat_template=rollout_chat_template,
                    )
                alignment_fallback_count += 1
                logger.warning(
                    "Turn %s assistant-history alignment failed (%s); "
                    "falling back to env-masked canonical assistant history "
                    "(tokens=%s chars=%s contains_end_think_tag=%s starts_with_newline=%s)",
                    _turn + 1,
                    exc,
                    len(assistant_history_ids),
                    len(assistant_text_for_history),
                    contains_end_think_tag,
                    starts_with_newline,
                )
                _persist_alignment_fallback_sample(
                    path=alignment_fallback_log_path,
                    is_main_process=is_main_process,
                    record={
                        "turn": _turn + 1,
                        "error": str(exc),
                        "assistant_text": assistant_text,
                        "assistant_text_for_history": assistant_text_for_history,
                        "raw_completion_tokens": len(completion_ids),
                        "assistant_history_tokens": len(assistant_history_ids),
                        "contains_end_think_tag": contains_end_think_tag,
                        "starts_with_newline": starts_with_newline,
                    },
                )
                assistant_text = assistant_text_for_history
                assistant_prefix_ids = assistant_history_ids
                assistant_suffix_ids = []
                completion_ids = []
                completion_logprobs = []
                assistant_alignment = None
            if assistant_alignment is not None:
                assistant_prefix_ids = assistant_alignment.prefix_ids
                assistant_suffix_ids = assistant_alignment.suffix_ids
                completion_ids = assistant_alignment.completion_ids
                completion_logprobs = assistant_alignment.logprobs
                if is_main_process and (
                    assistant_prefix_ids
                    or assistant_suffix_ids
                    or assistant_alignment.trimmed_token_ids
                ):
                    logger.info(
                        "Turn %s assistant-history alignment: prefix=%s suffix=%s trimmed_trailing=%s",
                        _turn + 1,
                        len(assistant_prefix_ids),
                        len(assistant_suffix_ids),
                        len(assistant_alignment.trimmed_token_ids),
                    )
        assistant_tokens = transcript.append_assistant(
            completion_ids,
            completion_logprobs,
            assistant_text,
            prefix_ids=assistant_prefix_ids,
            suffix_ids=assistant_suffix_ids,
        )

        if is_main_process:
            logger.info(
                "Turn %s token accounting: prompt=%s assistant=%s env=%s total=%s",
                _turn + 1,
                prompt_tokens,
                assistant_tokens,
                env_tokens,
                transcript.total_tokens,
            )

        completion_text = strip_think_blocks(assistant_text)
        commands = parse_commands(completion_text)
        if not commands:
            step_rewards.append(-0.5)
            invalid_command = (completion_text or assistant_text).strip()
            conversation_history.append({
                "agent_text": assistant_text[:500],
                "command": invalid_command[:100],
                "output": "(no valid command parsed)",
                "reward": -0.5,
                "feedback": "Invalid output — expected kubectl/diagnose:/fix: command.",
            })

            if transcript.total_tokens >= max_episode_tokens:
                termination_reason = "episode_token_budget"
                break
            if _turn + 1 >= effective_max_turns:
                termination_reason = _turn_cap_termination_reason(max_turns)
                break

            prompt_selection = choose_user_message_variant(
                tokenizer,
                transcript.messages,
                build_invalid_output_message_variants(assistant_text, observation),
                max_prompt_tokens=max_prompt_tokens,
                chat_template=rollout_chat_template,
            )
            _log_prompt_budget_selection(
                prompt_selection,
                reason="invalid-output feedback",
                turn=_turn + 1,
                is_main_process=is_main_process,
                prompt_budget_event_counter=prompt_budget_event_counter,
            )
            if prompt_selection.over_budget:
                logger.warning(
                    "Ending episode because invalid-output feedback exceeds budget "
                    "(tokens=%s, budget=%s, cluster_status_included=%s, snapshot_chars=%s)",
                    prompt_selection.prompt_tokens,
                    max_prompt_tokens,
                    prompt_selection.cluster_status_included,
                    prompt_selection.snapshot_chars,
                )
                step_rewards.append(-0.25)
                conversation_history.append({
                    "command": "(episode terminated)",
                    "output": "Invalid-output feedback exceeded token budget.",
                    "reward": -0.25,
                    "feedback": "Most recent feedback did not fit within the prompt budget.",
                })
                termination_reason = "invalid_output_prompt_budget"
                break

            transcript.messages = prompt_selection.messages
            continue

        command_events: list[dict[str, str]] = []
        for cmd in commands:
            try:
                result = env.step(KubeSreGymAction(command=cmd))
                reward = float(result.reward or 0.0)
                step_rewards.append(reward)
                observation = result.observation

                cmd_output = getattr(observation, "command_output", "") or ""
                hint = getattr(observation, "hint", "") or ""
                command_events.append({
                    "command": cmd,
                    "output": cmd_output,
                    "hint": hint,
                })
                conversation_history.append({
                    "agent_text": assistant_text[:500],
                    "command": cmd,
                    "output": cmd_output[:500],
                    "reward": reward,
                    "feedback": hint,
                })

                if result.done:
                    break
            except Exception as e:
                logger.warning("Step error: %s", e)
                step_rewards.append(-0.1)
                error_text = str(e)
                command_events.append({
                    "command": cmd,
                    "output": "",
                    "hint": "",
                    "error": error_text,
                })
                conversation_history.append({
                    "agent_text": assistant_text[:500],
                    "command": cmd,
                    "output": f"ERROR: {error_text}",
                    "reward": -0.1,
                    "feedback": "",
                })
                break

        if result.done:
            termination_reason = getattr(observation, "termination_reason", "") or "env_done"
            break
        if transcript.total_tokens >= max_episode_tokens:
            termination_reason = "episode_token_budget"
            break
        if _turn + 1 >= effective_max_turns:
            termination_reason = _turn_cap_termination_reason(max_turns)
            break

        prompt_selection = choose_user_message_variant(
            tokenizer,
            transcript.messages,
            build_feedback_message_variants(command_events, observation),
            max_prompt_tokens=max_prompt_tokens,
            chat_template=rollout_chat_template,
        )
        _log_prompt_budget_selection(
            prompt_selection,
            reason="environment feedback",
            turn=_turn + 1,
            is_main_process=is_main_process,
            prompt_budget_event_counter=prompt_budget_event_counter,
        )
        if prompt_selection.over_budget:
            logger.warning(
                "Ending episode because environment feedback exceeds budget "
                "(tokens=%s, budget=%s, cluster_status_included=%s, snapshot_chars=%s)",
                prompt_selection.prompt_tokens,
                max_prompt_tokens,
                prompt_selection.cluster_status_included,
                prompt_selection.snapshot_chars,
            )
            step_rewards.append(-0.25)
            conversation_history.append({
                "command": "(episode terminated)",
                "output": "Environment feedback exceeded token budget.",
                "reward": -0.25,
                "feedback": "Most recent feedback did not fit within the prompt budget.",
            })
            termination_reason = "environment_feedback_prompt_budget"
            break

        transcript.messages = prompt_selection.messages

    # Aggregate rewards
    accumulated_total = sum(step_rewards) if step_rewards else -1.0
    if termination_reason is None:
        if getattr(result, "done", False):
            termination_reason = getattr(observation, "termination_reason", "") or "env_done"
        elif prompt_selection.over_budget:
            termination_reason = "initial_prompt_budget"
        elif transcript.total_tokens >= max_episode_tokens:
            termination_reason = "episode_token_budget"
        else:
            termination_reason = _turn_cap_termination_reason(max_turns)

    if termination_reason in {
        "trainer_turn_cap",
        "assistant_turn_safety_cap",
        "episode_token_budget",
        "environment_feedback_prompt_budget",
        "invalid_output_prompt_budget",
    }:
        # Stopped before a fix: score it like a timeout. Otherwise per-step rewards could make
        # running out of budget pay better than resolving the incident.
        total_reward = min(accumulated_total, unresolved_reward(getattr(observation, "progress", 0.0)))
    else:
        total_reward = accumulated_total

    # Save detailed agent transcript for eval/SFT
    try:
        _write_agent_transcript(
            total_reward=total_reward,
            termination_reason=termination_reason,
            result_done=result.done,
            conversation_history=conversation_history,
        )
    except Exception as exc:
        logger.warning("Failed to save agent transcript: %s", exc)

    return _normalize_rollout_episode({
        "prompt_ids": transcript.prompt_ids,
        "completion_ids": transcript.completion_ids,
        "logprobs": transcript.logprobs,
        "env_mask": transcript.env_mask,
        "total_reward": total_reward,
        "termination_reason": termination_reason,
        "num_steps": len(step_rewards),
        "alignment_fallback_count": alignment_fallback_count,
    }, tokenizer=tokenizer, prompt_fallback_ids=(prompt_selection.prompt_ids if prompt_selection else None))


# ============================================================
# Reward functions (TRL convention)
# ============================================================

def reward_total(completions: list[str], **kwargs) -> list[float]:
    rewards = kwargs.get("total_reward") if kwargs else None
    return [float(r) for r in rewards] if rewards else [0.0 for _ in completions]


# ============================================================
# Early stopping callback
# ============================================================

class MasteryEarlyStopCallback(TrainerCallback):
    """Stop training when the agent has mastered the curriculum.

    Checks after each training step whether the resolution rate over the
    last `window` episodes exceeds `threshold`. If so for `patience`
    consecutive checks, training stops.

    Also prevents premature stopping by requiring a minimum number of
    episodes before the check activates.
    """

    def __init__(self, all_rewards: list, threshold: float = 0.75,
                 window: int = 50, patience: int = 3, min_episodes: int = 100):
        self.all_rewards = all_rewards
        self.threshold = threshold
        self.window = window
        self.patience = patience
        self.min_episodes = min_episodes
        self._consecutive_above = 0

    def on_step_end(self, args: TrainingArguments, state: TrainerState,
                    control: TrainerControl, **kwargs):
        n = len(self.all_rewards)
        if n < max(self.window, self.min_episodes):
            return

        recent = self.all_rewards[-self.window:]
        resolution_rate = sum(1 for r in recent if r > 0) / len(recent)

        if resolution_rate >= self.threshold:
            self._consecutive_above += 1
            if self._consecutive_above >= self.patience:
                logger.info(
                    f"Early stop: resolution rate {resolution_rate:.0%} >= "
                    f"{self.threshold:.0%} for {self.patience} consecutive steps "
                    f"({n} episodes). Agent has mastered the curriculum."
                )
                control.should_training_stop = True
        else:
            self._consecutive_above = 0


class TemperatureAnnealCallback(TrainerCallback):
    """Lower temperature after initial exploration to stabilize policy."""

    def __init__(self, end_temp: float = 0.9, anneal_step: int = 20):
        self.end_temp = end_temp
        self.anneal_step = anneal_step
        self._applied = False

    def on_step_begin(self, args: TrainingArguments, state: TrainerState,
                      control: TrainerControl, **kwargs):
        if not self._applied and state.global_step >= self.anneal_step:
            old_temp = args.temperature
            args.temperature = self.end_temp
            logger.info(
                f"Temperature annealed: {old_temp} -> {self.end_temp} at step {state.global_step}"
            )
            self._applied = True



class CudaCacheClearCallback(TrainerCallback):
    """Clear CUDA cache on ALL ranks after each step to prevent memory growth."""

    def on_step_end(self, args: TrainingArguments, state: TrainerState,
                    control: TrainerControl, **kwargs):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def build_trainer_callbacks(args: argparse.Namespace, all_rewards: list[float]) -> list[TrainerCallback]:
    callbacks: list[TrainerCallback] = []
    if args.enable_early_stop:
        callbacks.append(MasteryEarlyStopCallback(
            all_rewards=all_rewards,
            threshold=args.early_stop_threshold,
            window=args.early_stop_window,
        ))

    callbacks.append(TemperatureAnnealCallback(end_temp=0.9, anneal_step=20))
    callbacks.append(CudaCacheClearCallback())
    return callbacks

# ============================================================
# Reward visualization
# ============================================================

def plot_rewards(csv_path: Path, out_path: Path = None):
    """Plot reward curves from the CSV log. Works without tensorboard."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    episodes, totals = [], []
    with open(csv_path) as f:
        reader = __import__("csv").reader(f)
        next(reader)  # skip header
        for row in reader:
            episodes.append(int(row[0]))
            totals.append(float(row[1]))

    if not episodes:
        logger.warning("No episodes to plot")
        return

    fig, ax1 = plt.subplots(1, 1, figsize=(12, 6))

    # Rolling average
    window = min(10, len(episodes))
    def rolling_avg(vals):
        return [sum(vals[max(0,i-window):i+1]) / min(i+1, window) for i in range(len(vals))]

    rolling = rolling_avg(totals)

    # Total reward with rolling average
    ax1.plot(episodes, totals, alpha=0.25, color="blue", marker="o", markersize=3, label="Per episode")
    ax1.plot(episodes, rolling, color="blue", linewidth=2.5, label=f"Rolling avg ({window})")

    # Trend line
    import numpy as np
    z = np.polyfit(episodes, totals, 1)
    trend = np.poly1d(z)
    ax1.plot(episodes, trend(episodes), color="red", linewidth=1.5, linestyle="--",
             label=f"Trend ({'↑' if z[0] > 0 else '↓'} {abs(z[0]):.3f}/ep)")

    ax1.set_ylabel("Total Reward")
    ax1.set_xlabel("Episode")
    ax1.set_title("K8s SRE Agent — GRPO Training Reward Curve")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5)

    # Annotate stats
    ax1.text(0.02, 0.02, f"Episodes: {len(episodes)} | Final avg: {rolling[-1]:.2f} | Best: {max(totals):.2f}",
             transform=ax1.transAxes, fontsize=9, verticalalignment="bottom",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    plt.tight_layout()
    save_path = out_path or csv_path.with_suffix(".png")
    plt.savefig(save_path, dpi=150)
    plt.close()
    logger.info(f"Reward plot saved to {save_path}")



def _assign_workers(all_envs: list, rank: int, world_size: int) -> list:
    """Assign a contiguous chunk of env workers to this DDP/FSDP rank."""
    n = len(all_envs)
    chunk = n // world_size
    remainder = n % world_size
    if rank < remainder:
        start = rank * (chunk + 1)
        count = chunk + 1
    else:
        start = remainder * (chunk + 1) + (rank - remainder) * chunk
        count = chunk
    return all_envs[start:start + count]


# ============================================================
# Main
# ============================================================

def main() -> None:
    patch_trl_vllm_compat()
    args = parse_args()
    distributed_state = PartialState()
    is_main_process = distributed_state.is_main_process

    logger.info("=" * 60)
    logger.info("K8s SRE Agent — GRPO Training (OpenEnv + TRL)")
    logger.info("=" * 60)
    logger.info(f"Agent model:    {args.model_id}")
    logger.info(f"Env URL:        {args.env_url}")
    logger.info(f"Env workers:    {args.num_env_workers}")
    logger.info(f"Episodes:       {args.dataset_size}")
    logger.info(f"Generations/G:  {args.num_generations}")
    logger.info(f"vLLM mode:      {args.vllm_mode}")
    logger.info(f"Max steps:      {args.max_steps}")

    # Server mode: HTTP is thread-safe, no lock needed
    global _vllm_lock
    if args.vllm_mode == "server":
        _vllm_lock = contextlib.nullcontext()
        logger.info("vLLM lock disabled (server mode)")
    logger.info(f"Prompt budget:  {args.max_prompt_tokens} tokens")
    logger.info(f"Episode budget: {args.max_episode_tokens} tokens")
    if args.max_turns > 0:
        logger.info("Max turns:      %s", args.max_turns)
    else:
        logger.info("Max turns:      env-controlled")
    if args.enable_early_stop:
        logger.info(
            "Stop policy:    mastery early stop enabled (threshold=%s%%, window=%s, safety cap=%s steps)",
            int(args.early_stop_threshold * 100),
            args.early_stop_window,
            args.max_steps,
        )
    else:
        logger.info("Stop policy:    manual; safety cap=%s steps; early stop disabled", args.max_steps)

    # ---- Tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    rollout_chat_template = get_rollout_chat_template(tokenizer)
    if rollout_chat_template is not None:
        if is_qwen3_acc_thinking_template(rollout_chat_template):
            logger.info("Using Qwen3 accumulated-thinking chat template for exact append-only rollouts")
        else:
            logger.info("Using training chat template for prefix-preserving rollouts")

    # ---- Connect to OpenEnv server(s) ----
    # In colocate mode, each FSDP rank runs its own rollout_func and needs
    # its own subset of env workers. In server mode, only rank 0 runs rollouts.
    base_port = int(args.env_url.rsplit(":", 1)[-1])
    base_url = args.env_url.rsplit(":", 1)[0]
    all_envs = []
    for i in range(args.num_env_workers):
        url = f"{base_url}:{base_port + i}"
        all_envs.append(KubeSreGymEnv(base_url=url, worker_id=i))

    if args.vllm_mode == "colocate":
        # Colocate: each rank runs rollout_func, partition workers
        _rank = distributed_state.process_index
        _world = distributed_state.num_processes
        envs = _assign_workers(all_envs, _rank, _world)
        logger.info(f"  Rank {_rank}/{_world}: {len(envs)} env workers assigned")
    else:
        # Server: only rank 0 runs rollout_func, uses all workers
        envs = all_envs
        logger.info(f"  Connected to {len(envs)} env workers")
    # ---- Dataset (each entry triggers one episode) ----
    dataset_prompt = "Diagnose and fix this Kubernetes incident."
    dataset = Dataset.from_dict({"prompt": [dataset_prompt] * args.dataset_size})

    # ---- GRPO Config (matches wordle.py pattern) ----
    timestamp_parts = [datetime.now().strftime("%Y-%m-%d_%H-%M-%S") if is_main_process else None]
    if distributed_state.num_processes > 1 and torch.distributed.is_initialized():
        torch.distributed.broadcast_object_list(timestamp_parts, src=0)
    timestamp = timestamp_parts[0]
    default_output_dir = Path("outputs") / f"k8s-sre-grpo-{sanitize_name(args.model_id)}-{timestamp}"
    output_dir = Path(args.output_dir or default_output_dir)

    use_fsdp = os.environ.get("ACCELERATE_USE_FSDP", "false").lower() == "true"
    use_fsdp2 = use_fsdp and os.environ.get("FSDP_VERSION", "1") == "2"
    fsdp_activation_checkpointing = os.environ.get("FSDP_ACTIVATION_CHECKPOINTING", "false").lower() == "true"
    use_trainer_gradient_checkpointing = not (use_fsdp and fsdp_activation_checkpointing)
    if use_trainer_gradient_checkpointing:
        logger.info("Gradient checkpointing: Trainer-managed")
    else:
        logger.info("Gradient checkpointing: disabled in Trainer (FSDP activation checkpointing active)")
    validate_fsdp2_finalization_config(args, is_fsdp2=use_fsdp2)
    if use_fsdp2:
        logger.info("Final artifact policy: FSDP2 checkpoint-only (checkpoint-* directories)")

    grpo_config = GRPOConfig(
        use_vllm=True,
        vllm_mode=args.vllm_mode,
        vllm_server_base_url=args.vllm_server_url if args.vllm_mode == "server" else None,
        vllm_server_timeout=args.vllm_server_timeout,
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        output_dir=str(output_dir),
        max_steps=args.max_steps,
        num_train_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",  # cosine decay works well with GRPO
        warmup_steps=0,
        max_grad_norm=1.0,  # standard clipping (0.1 was too conservative)
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        per_device_train_batch_size=1,
        generation_batch_size=args.num_generations,
        num_generations=args.num_generations,
        max_completion_length=args.max_new_tokens,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        temperature=args.temperature,
        report_to=args.report_to,
        gradient_checkpointing=use_trainer_gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if use_trainer_gradient_checkpointing else None,
        push_to_hub=args.push_to_hub,
        hub_model_id=args.hub_repo if args.push_to_hub else None,
        hub_strategy="every_save",  # push each checkpoint to HF, not just final
        save_total_limit=3,  # keep last 3 checkpoints to save disk
        # DAPO-style improvements over vanilla GRPO:
        loss_type="dapo",  # asymmetric clipping + dynamic sampling
        mask_truncated_completions=False,  # was True but masked ~all multi-turn episodes (no EOS at end)
        beta=0.01,  # lighter KL penalty — model needs to diverge from base
    )

    # ---- Reward CSV logger ----
    import csv
    reward_log_path = output_dir / args.reward_log
    if is_main_process:
        output_dir.mkdir(parents=True, exist_ok=True)
    distributed_state.wait_for_everyone()

    episode_counter = [0]  # main-process global counter
    prompt_budget_event_counter = [0]
    all_rewards = []  # track all episode rewards for running stats
    reward_sum = [0.0]
    best_reward = [float("-inf")]

    if is_main_process:
        with open(reward_log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["episode", "total_reward", "timestamp"])
    distributed_state.wait_for_everyone()

    def _log_episodes(global_episode_metrics: list[dict[str, object]]):
        if not global_episode_metrics:
            return

        pending_rows = []
        pending_metrics = []
        for episode_metric in global_episode_metrics:
            total_r = float(episode_metric["total_reward"])
            termination_reason = str(episode_metric.get("termination_reason", "unknown"))
            alignment_fallback_count = int(episode_metric.get("alignment_fallback_count", 0))
            all_rewards.append(total_r)
            reward_sum[0] += total_r
            best_reward[0] = max(best_reward[0], total_r)

            n = len(all_rewards)
            mean_all = reward_sum[0] / n
            last10 = all_rewards[-10:]
            mean_10 = sum(last10) / len(last10)

            if not is_main_process:
                continue

            episode_counter[0] += 1
            pending_rows.append([episode_counter[0], total_r, datetime.now().isoformat()])
            pending_metrics.append({
                "episode": episode_counter[0],
                "total_reward": total_r,
                "mean_all": mean_all,
                "mean_10": mean_10,
                "best": best_reward[0],
                "termination_reason": termination_reason,
                "alignment_fallback_count": alignment_fallback_count,
            })

        if not is_main_process:
            return

        with open(reward_log_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(pending_rows)

        for metric in pending_metrics:
            logger.info(
                "Episode %s: reward=%.2f | mean=%.2f, mean(10)=%.2f, best=%.2f | termination=%s | alignment_fallbacks=%s",
                metric["episode"],
                metric["total_reward"],
                metric["mean_all"],
                metric["mean_10"],
                metric["best"],
                metric["termination_reason"],
                metric["alignment_fallback_count"],
            )

        # Log per-episode metrics to W&B for real-time visibility.
        # Only the main rank owns the run and the global episode index.
        try:
            import wandb
            if wandb.run is not None:
                for metric in pending_metrics:
                    wandb.log({
                        "episode/number": metric["episode"],
                        "episode/total_reward": metric["total_reward"],
                        "episode/mean_reward": metric["mean_all"],
                        "episode/mean_reward_10": metric["mean_10"],
                        "episode/resolved": 1.0 if metric["total_reward"] > 0 else 0.0,
                        "rollout/termination_reason": metric["termination_reason"],
                        "rollout/reset_failed": 1.0 if metric["termination_reason"] == "reset_failed" else 0.0,
                        "rollout/injection_failed": 1.0 if metric["termination_reason"] == "injection_failed" else 0.0,
                        "alignment/fallback_count": metric["alignment_fallback_count"],
                    })
        except Exception:
            pass

    # ---- Rollout function (called by GRPOTrainer each step) ----
    fault_planner = GroupFaultPlanner(seed=grpo_config.seed)

    def rollout_func(prompts: list[str], trainer: GRPOTrainer) -> dict[str, list]:
        num_workers = len(envs)
        # Colocate: every rank runs its own slice of the global batch.
        # Server: only the main rank gets here, with the whole batch.
        ranks = distributed_state.num_processes if args.vllm_mode == "colocate" else 1
        first_index = distributed_state.process_index * len(prompts) if ranks > 1 else 0
        fault_plans = fault_planner.plan(len(prompts) * ranks // args.num_generations)

        def _run_one(idx_prompt):
            idx, _prompt = idx_prompt
            worker_env = envs[idx % num_workers]
            return rollout_once(
                trainer=trainer,
                env=worker_env,
                tokenizer=tokenizer,
                system_prompt=build_system_prompt(getattr(worker_env, "worker_namespaces", None)),
                max_turns=args.max_turns,
                max_prompt_tokens=args.max_prompt_tokens,
                max_episode_tokens=args.max_episode_tokens,
                rollout_chat_template=rollout_chat_template,
                prompt_budget_event_counter=prompt_budget_event_counter,
                alignment_fallback_log_path=output_dir / "assistant_alignment_fallbacks.jsonl",
                reset_kwargs=fault_plans[(first_index + idx) // args.num_generations],
            )

        # Parallel episodes across env workers, in batches of num_workers.
        # Each env can only handle one episode at a time (WebSocket not thread-safe),
        # so we process num_workers episodes in parallel, then the next batch.
        episodes = []
        if num_workers > 1:
            from concurrent.futures import ThreadPoolExecutor
            indexed = list(enumerate(prompts))
            for batch_start in range(0, len(indexed), num_workers):
                batch = indexed[batch_start:batch_start + num_workers]
                with ThreadPoolExecutor(max_workers=len(batch)) as pool:
                    episodes.extend(pool.map(_run_one, batch))
        else:
            episodes = [_run_one((i, p)) for i, p in enumerate(prompts)]

        episode_prompt_ids: list[list[int]] = []
        episode_completion_ids: list[list[int]] = []
        episode_logprobs: list[list[float]] = []
        episode_env_masks: list[list[int]] = []
        total_rewards: list[float] = []
        episode_metrics: list[dict[str, object]] = []
        for episode in episodes:
            episode_prompt_ids.append(episode["prompt_ids"])
            episode_completion_ids.append(episode["completion_ids"])
            episode_logprobs.append(episode["logprobs"])
            episode_env_masks.append(episode["env_mask"])
            total_rewards.append(episode["total_reward"])
            episode_metrics.append({
                "total_reward": episode["total_reward"],
                "termination_reason": episode.get("termination_reason", "unknown"),
                "num_steps": episode["num_steps"],
                "alignment_fallback_count": episode.get("alignment_fallback_count", 0),
            })
        if ranks > 1:
            episode_metrics = list(gather_object(episode_metrics))
        fault_planner.record(fault_plans, episode_metrics, args.num_generations)
        _log_episodes(episode_metrics)

        # Free cached GPU memory before backward pass to reduce OOM risk.
        # Rollouts allocate temporary tensors that PyTorch caches but doesn't need.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "prompt_ids": episode_prompt_ids,
            "completion_ids": episode_completion_ids,
            "logprobs": episode_logprobs,
            "env_mask": episode_env_masks,
            "total_reward": total_rewards,
        }

    # ---- LoRA config ----
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )

    # ---- Trainer ----
    callbacks = build_trainer_callbacks(args, all_rewards)
    logger.info("Temperature anneal: 1.3 -> 0.9 at step 20")

    trainer = GRPOTrainer(
        model=args.model_id,
        processing_class=tokenizer,
        reward_funcs=[reward_total],
        train_dataset=dataset,
        args=grpo_config,
        rollout_func=rollout_func,
        peft_config=peft_config,
        callbacks=callbacks,
    )

    # ---- Train ----
    # Define custom wandb step metrics for rollout-level logging.
    # TRL's trainer owns the global wandb step (increases every gradient step),
    # so custom rollout metrics use their own step axes.
    if is_main_process:
        try:
            import wandb
            if wandb.run is not None:
                wandb.define_metric("episode/number")
                wandb.define_metric("episode/*", step_metric="episode/number")
                wandb.define_metric("prompt_budget/event")
                wandb.define_metric("prompt_budget/*", step_metric="prompt_budget/event")
                wandb.define_metric("rollout/*", step_metric="episode/number")
                wandb.define_metric("alignment/*", step_metric="episode/number")
        except Exception:
            pass

    logger.info("Starting GRPO training...")
    logger.info(f"Using {args.num_generations} rollouts per episode")

    try:
        trainer.train()
    finally:
        for e in envs:
            try:
                e.close()
            except Exception:
                pass

        # Always generate the reward plot — even if training was interrupted.
        # CSV is written incrementally so we always have data.
        if is_main_process:
            try:
                plot_rewards(reward_log_path, output_dir / "reward_plot.png")
            except Exception as e:
                logger.warning(f"Could not generate reward plot: {e}")

    # ---- Save ----
    finalize_training_artifacts(
        trainer,
        output_dir,
        reward_log_path,
        is_main_process=is_main_process,
        push_to_hub=args.push_to_hub,
        hub_repo=args.hub_repo,
    )

    if is_main_process:
        logger.info("Done!")


if __name__ == "__main__":
    main()
