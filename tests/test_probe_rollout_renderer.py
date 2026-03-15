from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from probe_rollout_renderer import ProbeSample, RendererSpec, format_summary, probe_renderer_sample


class FakeTokenizer:
    chat_template = "fake-chat-template"

    def apply_chat_template(
        self,
        messages,
        add_generation_prompt=True,
        tokenize=False,
        chat_template=None,
        enable_thinking=True,
    ):
        rendered = []
        for message in messages:
            content = message["content"]
            if chat_template == "training" and message["role"] == "assistant":
                content = f"<think>\n\n</think>\n\n{content}"
            rendered.append(f"<{message['role']}>{content}</{message['role']}>")
        if add_generation_prompt:
            rendered.append("<assistant>")
        return "".join(rendered)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(char) for char in text]}

    def decode(self, token_ids, skip_special_tokens=False):
        return "".join(chr(token_id) for token_id in token_ids)


def test_probe_renderer_sample_detects_exact_prefix():
    tokenizer = FakeTokenizer()
    sample = ProbeSample(name="plain-command", assistant_text="kubectl get pods")
    renderer = RendererSpec(
        name="no-thinking",
        description="prefix preserving renderer",
        render_prompt=lambda current_tokenizer, messages: current_tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        ),
    )

    result = probe_renderer_sample(tokenizer, renderer, sample)

    assert result.verdict == "exact-prefix"
    assert result.mismatch_index is None
    assert result.common_prefix_tokens == result.expected_prefix_tokens


def test_probe_renderer_sample_detects_training_template_mismatch():
    tokenizer = FakeTokenizer()
    sample = ProbeSample(name="plain-command", assistant_text="kubectl get pods")
    renderer = RendererSpec(
        name="training-template",
        description="renderer that injects hidden think tokens",
        render_prompt=lambda current_tokenizer, messages: current_tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            chat_template="training",
        ),
    )

    result = probe_renderer_sample(tokenizer, renderer, sample)

    assert result.verdict == "mismatch"
    assert result.mismatch_index is not None
    assert result.common_prefix_tokens < result.expected_prefix_tokens
    assert "<think>" in result.actual_window_text


def test_format_summary_reports_exact_prefix_counts():
    tokenizer = FakeTokenizer()
    sample = ProbeSample(name="plain-command", assistant_text="kubectl get pods")
    exact_renderer = RendererSpec(
        name="no-thinking",
        description="prefix preserving renderer",
        render_prompt=lambda current_tokenizer, messages: current_tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        ),
    )
    mismatch_renderer = RendererSpec(
        name="training-template",
        description="renderer that injects hidden think tokens",
        render_prompt=lambda current_tokenizer, messages: current_tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            chat_template="training",
        ),
    )

    results = [
        probe_renderer_sample(tokenizer, exact_renderer, sample),
        probe_renderer_sample(tokenizer, mismatch_renderer, sample),
    ]

    summary = format_summary(results)

    assert "no-thinking: 1/1 exact-prefix" in summary
    assert "training-template: 0/1 exact-prefix" in summary
