#!/usr/bin/env python3
"""Standalone diagnostic for rollout renderer prefix behavior."""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from prompt_utils import apply_chat_template_without_thinking
from rollout_transcript import get_rollout_chat_template, render_conversation_prompt, tokenize_prompt


DEFAULT_BASE_SNAPSHOT_ROOT = Path.home() / ".cache" / "huggingface" / "hub" / "models--Qwen--Qwen3-8B" / "snapshots"
DEFAULT_SYSTEM_PROMPT = "sys"
DEFAULT_INITIAL_USER_PROMPT = "obs1"
DEFAULT_FOLLOWUP_USER_PROMPT = "obs2"
WINDOW_TOKENS = 20


@dataclass(frozen=True)
class ProbeSample:
    name: str
    assistant_text: str


@dataclass(frozen=True)
class RendererSpec:
    name: str
    description: str
    render_prompt: Callable[[Any, list[dict[str, str]]], str]


@dataclass(frozen=True)
class PrefixProbeResult:
    renderer_name: str
    sample_name: str
    prompt_one_tokens: int
    assistant_tokens: int
    expected_prefix_tokens: int
    prompt_two_tokens: int
    common_prefix_tokens: int
    expected_window_token_ids: list[int]
    actual_window_token_ids: list[int]
    expected_window_text: str
    actual_window_text: str

    @property
    def verdict(self) -> str:
        return "exact-prefix" if self.common_prefix_tokens == self.expected_prefix_tokens else "mismatch"

    @property
    def mismatch_index(self) -> int | None:
        if self.verdict == "exact-prefix":
            return None
        return self.common_prefix_tokens


DEFAULT_SAMPLES = [
    ProbeSample(name="plain-command", assistant_text="kubectl get pods"),
    ProbeSample(name="command-with-newline", assistant_text="kubectl get pods\n"),
    ProbeSample(
        name="explicit-think-block",
        assistant_text="<think>\ntriage first\n</think>\n\nkubectl get pods",
    ),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe rollout renderer exact-prefix behavior.")
    parser.add_argument(
        "--tokenizer-path",
        default=None,
        help="Local tokenizer/model path to inspect (default: latest cached Qwen/Qwen3-8B snapshot).",
    )
    return parser.parse_args()


def resolve_default_tokenizer_path() -> Path:
    snapshots = sorted(DEFAULT_BASE_SNAPSHOT_ROOT.glob("*"))
    if not snapshots:
        raise RuntimeError(
            f"No cached base-model snapshots found under {DEFAULT_BASE_SNAPSHOT_ROOT}. "
            "Pass --tokenizer-path to a local tokenizer or checkpoint."
        )
    return snapshots[-1]


def load_tokenizer(tokenizer_path: Path):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - train env installs transformers
        raise RuntimeError("transformers is required to run the rollout renderer probe") from exc

    if not tokenizer_path.exists():
        raise RuntimeError(
            f"Tokenizer path not found: {tokenizer_path}. Pass --tokenizer-path to a local checkpoint/tokenizer."
        )

    return AutoTokenizer.from_pretrained(
        str(tokenizer_path),
        local_files_only=True,
        fix_mistral_regex=True,
    )


def build_renderer_specs(tokenizer: Any) -> list[RendererSpec]:
    training_chat_template = get_rollout_chat_template(tokenizer)
    if training_chat_template is None:
        raise RuntimeError("Could not derive a TRL training chat template for this tokenizer.")

    def render_training_template(current_tokenizer: Any, messages: list[dict[str, str]]) -> str:
        return render_conversation_prompt(
            current_tokenizer,
            messages,
            chat_template=training_chat_template,
        )

    def render_without_thinking(current_tokenizer: Any, messages: list[dict[str, str]]) -> str:
        return apply_chat_template_without_thinking(current_tokenizer, messages)

    return [
        RendererSpec(
            name="training-template",
            description="Current rollout path using TRL's training chat template.",
            render_prompt=render_training_template,
        ),
        RendererSpec(
            name="no-thinking",
            description="Renderer with thinking disabled and no empty think preamble.",
            render_prompt=render_without_thinking,
        ),
    ]


def common_prefix_length(expected_ids: Sequence[int], actual_ids: Sequence[int]) -> int:
    for index, (expected_id, actual_id) in enumerate(zip(expected_ids, actual_ids)):
        if expected_id != actual_id:
            return index
    return min(len(expected_ids), len(actual_ids))


def _window_ids(tokens: Sequence[int], center_index: int | None, *, radius: int = WINDOW_TOKENS) -> list[int]:
    if center_index is None:
        return []
    start = max(0, center_index - radius)
    end = min(len(tokens), center_index + radius)
    return list(tokens[start:end])


def probe_renderer_sample(
    tokenizer: Any,
    renderer: RendererSpec,
    sample: ProbeSample,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    initial_user_prompt: str = DEFAULT_INITIAL_USER_PROMPT,
    followup_user_prompt: str = DEFAULT_FOLLOWUP_USER_PROMPT,
) -> PrefixProbeResult:
    prompt_one_messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": initial_user_prompt},
    ]
    prompt_two_messages = [
        *prompt_one_messages,
        {"role": "assistant", "content": sample.assistant_text},
        {"role": "user", "content": followup_user_prompt},
    ]

    prompt_one_text = renderer.render_prompt(tokenizer, prompt_one_messages)
    prompt_two_text = renderer.render_prompt(tokenizer, prompt_two_messages)

    prompt_one_ids = tokenize_prompt(tokenizer, prompt_one_text)
    assistant_ids = tokenize_prompt(tokenizer, sample.assistant_text)
    prompt_two_ids = tokenize_prompt(tokenizer, prompt_two_text)

    expected_prefix_ids = [*prompt_one_ids, *assistant_ids]
    common_prefix_tokens = common_prefix_length(expected_prefix_ids, prompt_two_ids)
    mismatch_index = None if common_prefix_tokens == len(expected_prefix_ids) else common_prefix_tokens

    expected_window_token_ids = _window_ids(expected_prefix_ids, mismatch_index)
    actual_window_token_ids = _window_ids(prompt_two_ids, mismatch_index)

    return PrefixProbeResult(
        renderer_name=renderer.name,
        sample_name=sample.name,
        prompt_one_tokens=len(prompt_one_ids),
        assistant_tokens=len(assistant_ids),
        expected_prefix_tokens=len(expected_prefix_ids),
        prompt_two_tokens=len(prompt_two_ids),
        common_prefix_tokens=common_prefix_tokens,
        expected_window_token_ids=expected_window_token_ids,
        actual_window_token_ids=actual_window_token_ids,
        expected_window_text=tokenizer.decode(expected_window_token_ids, skip_special_tokens=False),
        actual_window_text=tokenizer.decode(actual_window_token_ids, skip_special_tokens=False),
    )


def format_result(result: PrefixProbeResult) -> str:
    lines = [
        f"=== renderer={result.renderer_name} sample={result.sample_name} ===",
        f"verdict: {result.verdict}",
        f"prompt_1_tokens: {result.prompt_one_tokens}",
        f"assistant_tokens: {result.assistant_tokens}",
        f"expected_prefix_tokens: {result.expected_prefix_tokens}",
        f"prompt_2_tokens: {result.prompt_two_tokens}",
        f"common_prefix_tokens: {result.common_prefix_tokens}",
        f"mismatch_index: {result.mismatch_index if result.mismatch_index is not None else 'none'}",
    ]
    if result.mismatch_index is not None:
        lines.extend(
            [
                f"expected_window_token_ids: {result.expected_window_token_ids}",
                f"actual_window_token_ids: {result.actual_window_token_ids}",
                "expected_window_text:",
                result.expected_window_text,
                "actual_window_text:",
                result.actual_window_text,
            ]
        )
    return "\n".join(lines)


def format_summary(results: Sequence[PrefixProbeResult]) -> str:
    lines = ["=== summary ==="]
    renderer_names = []
    for result in results:
        if result.renderer_name not in renderer_names:
            renderer_names.append(result.renderer_name)
    for renderer_name in renderer_names:
        renderer_results = [result for result in results if result.renderer_name == renderer_name]
        exact_count = sum(1 for result in renderer_results if result.verdict == "exact-prefix")
        lines.append(f"{renderer_name}: {exact_count}/{len(renderer_results)} exact-prefix")
    return "\n".join(lines)


def run_probe(tokenizer: Any, renderers: Sequence[RendererSpec], samples: Sequence[ProbeSample]) -> list[PrefixProbeResult]:
    results: list[PrefixProbeResult] = []
    for renderer in renderers:
        for sample in samples:
            results.append(probe_renderer_sample(tokenizer, renderer, sample))
    return results


def main() -> int:
    args = parse_args()
    tokenizer_path = Path(args.tokenizer_path) if args.tokenizer_path else resolve_default_tokenizer_path()

    try:
        tokenizer = load_tokenizer(tokenizer_path)
        renderers = build_renderer_specs(tokenizer)
        results = run_probe(tokenizer, renderers, DEFAULT_SAMPLES)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Tokenizer: {tokenizer_path}")
    for renderer in renderers:
        print(f"Renderer: {renderer.name} -- {renderer.description}")
    print()
    for result in results:
        print(format_result(result))
        print()
    print(format_summary(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
