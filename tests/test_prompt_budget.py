import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from train import build_bounded_prompt


class FakeTokenizer:
    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=False, enable_thinking=False):
        rendered = "\n".join(f"{message['role'].upper()}: {message['content']}" for message in messages)
        if add_generation_prompt:
            rendered += "\nASSISTANT:"
        return rendered

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def test_build_bounded_prompt_trims_oldest_history_first():
    tokenizer = FakeTokenizer()
    observation = SimpleNamespace(
        command_output="Current command output",
        cluster_status_summary="cluster-summary " * 20,
        hint="Check the failing namespace.",
        steps_taken=2,
        max_steps=15,
    )
    history = [
        {
            "command": f"cmd-{idx}",
            "output": f"output-{idx} " * 30,
            "feedback": f"feedback-{idx} " * 20,
        }
        for idx in range(8)
    ]

    prompt = build_bounded_prompt(
        tokenizer,
        "system instructions stay intact",
        observation,
        history,
        max_prompt_tokens=120,
    )

    assert prompt["over_budget"] is False
    assert prompt["prompt_tokens"] <= 120
    assert "system instructions stay intact" in prompt["prompt_text"]
    assert "cmd-7" in prompt["prompt_text"]
    assert "cmd-0" not in prompt["prompt_text"]
    assert prompt["history_entries"] < 6


def test_build_bounded_prompt_drops_cluster_status_before_failing():
    tokenizer = FakeTokenizer()
    observation = SimpleNamespace(
        command_output="Short command output",
        cluster_status_summary="huge-cluster-status " * 100,
        hint="Short hint",
        steps_taken=0,
        max_steps=15,
    )

    prompt = build_bounded_prompt(
        tokenizer,
        "system prompt",
        observation,
        [],
        max_prompt_tokens=25,
    )

    assert prompt["over_budget"] is False
    assert prompt["cluster_status_included"] is False
    assert "CURRENT CLUSTER STATUS" not in prompt["prompt_text"]
