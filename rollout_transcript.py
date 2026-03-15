"""Shared helpers for append-only rollout and evaluation transcripts."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    from trl.chat_template_utils import get_training_chat_template
except ImportError:  # pragma: no cover - TRL is present in train/eval environments
    get_training_chat_template = None


DEFAULT_COMMAND_OUTPUT_CHARS = 500
DEFAULT_CLUSTER_STATUS_CHARS = 800
DEFAULT_HINT_CHARS = 160
DEFAULT_INVALID_OUTPUT_CHARS = 300
COMPACT_COMMAND_OUTPUT_CHARS = 240
COMPACT_HINT_CHARS = 96
TERSE_COMMAND_OUTPUT_CHARS = 120
TERSE_HINT_CHARS = 64
COMPACT_INVALID_OUTPUT_CHARS = 160
TERSE_INVALID_OUTPUT_CHARS = 96
EMPTY_THINK_PREAMBLE = "<think>\n\n</think>\n\n"
_QWEN3_ACC_THINKING_TEMPLATE_PATH = Path(__file__).resolve().parent / "templates" / "qwen3_acc_thinking.jinja2"
_QWEN3_ASSISTANT_REWRITE_MARKERS = (
    "content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n')",
    "{{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}",
)


@dataclass(frozen=True)
class UserMessageVariant:
    content: str
    cluster_status_included: bool
    snapshot_chars: int
    variant_name: str
    compression_stage: int


@dataclass
class PromptSelection:
    messages: list[dict[str, str]]
    prompt_text: str
    prompt_ids: list[int]
    prompt_tokens: int
    cluster_status_included: bool
    snapshot_chars: int
    variant_name: str
    compression_stage: int
    pre_compression_tokens: int
    over_budget: bool = False


@dataclass(frozen=True)
class AssistantHistoryAlignment:
    prefix_ids: list[int]
    completion_ids: list[int]
    logprobs: list[float]
    suffix_ids: list[int]
    trimmed_token_ids: list[int] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return len(self.prefix_ids) + len(self.completion_ids) + len(self.suffix_ids)


@dataclass
class RolloutTranscript:
    messages: list[dict[str, str]]
    prompt_ids: list[int] = field(default_factory=list)
    completion_ids: list[int] = field(default_factory=list)
    logprobs: list[float] = field(default_factory=list)
    env_mask: list[int] = field(default_factory=list)

    def sync_prompt(self, current_prompt_ids: list[int]) -> int:
        """Append external prompt delta tokens before the next assistant turn."""
        current_prompt_ids = list(current_prompt_ids)
        if not self.prompt_ids:
            self.prompt_ids = current_prompt_ids
            return 0

        expected_prefix = self.prompt_ids + self.completion_ids
        if current_prompt_ids[: len(expected_prefix)] != expected_prefix:
            raise ValueError("prompt ids no longer match the accumulated transcript prefix")

        delta_ids = current_prompt_ids[len(expected_prefix) :]
        self.completion_ids.extend(delta_ids)
        self.logprobs.extend([0.0] * len(delta_ids))
        self.env_mask.extend([0] * len(delta_ids))
        return len(delta_ids)

    def append_assistant(
        self,
        completion_ids: list[int],
        logprobs: list[float],
        text: str,
        *,
        prefix_ids: list[int] | None = None,
        suffix_ids: list[int] | None = None,
    ) -> int:
        """Append assistant tokens and keep the raw assistant text in the transcript."""
        completion_ids = list(completion_ids)
        logprobs = list(logprobs)
        if len(completion_ids) != len(logprobs):
            raise ValueError("assistant completion ids and logprobs must be the same length")

        prefix_ids = list(prefix_ids or [])
        suffix_ids = list(suffix_ids or [])
        if prefix_ids:
            self.completion_ids.extend(prefix_ids)
            self.logprobs.extend([0.0] * len(prefix_ids))
            self.env_mask.extend([0] * len(prefix_ids))
        self.completion_ids.extend(completion_ids)
        self.logprobs.extend(logprobs)
        self.env_mask.extend([1] * len(completion_ids))
        if suffix_ids:
            self.completion_ids.extend(suffix_ids)
            self.logprobs.extend([0.0] * len(suffix_ids))
            self.env_mask.extend([0] * len(suffix_ids))
        self.messages.append({"role": "assistant", "content": text})
        return len(prefix_ids) + len(completion_ids) + len(suffix_ids)

    @property
    def total_tokens(self) -> int:
        return len(self.prompt_ids) + len(self.completion_ids)


def _truncate_text(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "... (truncated)"


@lru_cache(maxsize=1)
def _load_qwen3_acc_thinking_template() -> str:
    return _QWEN3_ACC_THINKING_TEMPLATE_PATH.read_text(encoding="utf-8")


def _uses_qwen3_assistant_history_rewrite(chat_template: str) -> bool:
    return all(marker in chat_template for marker in _QWEN3_ASSISTANT_REWRITE_MARKERS)


def is_qwen3_acc_thinking_template(chat_template: str | None) -> bool:
    return bool(chat_template) and chat_template == _load_qwen3_acc_thinking_template()


def get_rollout_chat_template(tokenizer: Any) -> str | None:
    if get_training_chat_template is None or not hasattr(tokenizer, "chat_template"):
        return None
    chat_template = get_training_chat_template(tokenizer)
    if chat_template is None:
        return None
    if _uses_qwen3_assistant_history_rewrite(chat_template):
        return _load_qwen3_acc_thinking_template()
    return chat_template


def _render_conversation_text(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    chat_template: str | None = None,
) -> str:
    kwargs = {
        "add_generation_prompt": add_generation_prompt,
        "tokenize": False,
    }
    if chat_template is not None:
        kwargs["chat_template"] = chat_template
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("chat_template", None)
        return tokenizer.apply_chat_template(messages, **kwargs)


def _tokenize_chat_template_messages(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    add_generation_prompt: bool,
    chat_template: str | None = None,
) -> list[int]:
    kwargs = {
        "add_generation_prompt": add_generation_prompt,
        "tokenize": True,
    }
    if chat_template is not None:
        kwargs["chat_template"] = chat_template
    try:
        token_ids = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("chat_template", None)
        token_ids = tokenizer.apply_chat_template(messages, **kwargs)

    if isinstance(token_ids, str):
        return tokenize_prompt(tokenizer, token_ids)
    if hasattr(token_ids, "tolist"):
        token_ids = token_ids.tolist()
    return list(token_ids)


def encode_messages_subset_ids(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    chat_template: str | None = None,
) -> list[int]:
    """Tokenize messages using a fixed base so turn boundaries stay stable."""
    if not messages:
        raise ValueError("message subset cannot be empty")

    base_messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "I am a user."},
    ]
    base_ids = _tokenize_chat_template_messages(
        tokenizer,
        base_messages,
        add_generation_prompt=False,
        chat_template=chat_template,
    )
    full_ids = _tokenize_chat_template_messages(
        tokenizer,
        [*base_messages, *messages],
        add_generation_prompt=False,
        chat_template=chat_template,
    )
    if full_ids[: len(base_ids)] != base_ids:
        raise ValueError("message subset encoding did not preserve the fixed base prefix")
    return full_ids[len(base_ids) :]


def get_generation_prompt_ids(
    tokenizer: Any,
    *,
    chat_template: str | None = None,
) -> list[int]:
    empty_user_ids = _tokenize_chat_template_messages(
        tokenizer,
        [{"role": "user", "content": ""}],
        add_generation_prompt=False,
        chat_template=chat_template,
    )
    empty_user_with_prompt_ids = _tokenize_chat_template_messages(
        tokenizer,
        [{"role": "user", "content": ""}],
        add_generation_prompt=True,
        chat_template=chat_template,
    )
    return empty_user_with_prompt_ids[len(empty_user_ids) :]


def implicit_assistant_prefix_ids(
    tokenizer: Any,
    assistant_text: str,
    *,
    chat_template: str | None,
) -> list[int]:
    """Return hidden assistant-history tokens needed for exact append-only alignment."""
    if chat_template is None:
        return []
    assistant_message_ids = render_assistant_history_ids(
        tokenizer,
        [],
        assistant_text,
        chat_template=chat_template,
    )
    completion_ids = tokenize_prompt(tokenizer, assistant_text)
    match_start = _find_subsequence(assistant_message_ids, completion_ids)
    if match_start is None:
        return []
    return assistant_message_ids[:match_start]


def render_conversation_prompt(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    chat_template: str | None = None,
) -> str:
    return _render_conversation_text(
        tokenizer,
        messages,
        add_generation_prompt=True,
        chat_template=chat_template,
    )


def render_conversation_history(
    tokenizer: Any,
    messages: list[dict[str, str]],
    *,
    chat_template: str | None = None,
) -> str:
    return _render_conversation_text(
        tokenizer,
        messages,
        add_generation_prompt=False,
        chat_template=chat_template,
    )


def tokenize_prompt(tokenizer: Any, prompt_text: str) -> list[int]:
    return list(tokenizer(prompt_text, add_special_tokens=False)["input_ids"])


def count_prompt_tokens(tokenizer: Any, prompt_text: str) -> int:
    return len(tokenize_prompt(tokenizer, prompt_text))


def render_assistant_history_ids(
    tokenizer: Any,
    messages_prefix: list[dict[str, str]],
    assistant_text: str,
    *,
    chat_template: str | None = None,
) -> list[int]:
    del messages_prefix
    assistant_message_ids = encode_messages_subset_ids(
        tokenizer,
        [{"role": "assistant", "content": assistant_text}],
        chat_template=chat_template,
    )
    generation_prompt_ids = get_generation_prompt_ids(
        tokenizer,
        chat_template=chat_template,
    )
    if assistant_message_ids[: len(generation_prompt_ids)] != generation_prompt_ids:
        raise ValueError("assistant message ids do not start with the generation prompt")
    return assistant_message_ids[len(generation_prompt_ids) :]


def _find_subsequence(haystack: list[int], needle: list[int]) -> int | None:
    if not needle:
        return 0
    max_start = len(haystack) - len(needle)
    for start in range(max_start + 1):
        if haystack[start : start + len(needle)] == needle:
            return start
    return None


def build_assistant_history_alignment(
    tokenizer: Any,
    messages_prefix: list[dict[str, str]],
    assistant_text: str,
    completion_ids: list[int],
    logprobs: list[float],
    *,
    chat_template: str | None = None,
) -> AssistantHistoryAlignment:
    completion_ids = list(completion_ids)
    logprobs = list(logprobs)
    if len(completion_ids) != len(logprobs):
        raise ValueError("assistant completion ids and logprobs must be the same length")

    history_ids = render_assistant_history_ids(
        tokenizer,
        messages_prefix,
        assistant_text,
        chat_template=chat_template,
    )
    candidate_ids = list(completion_ids)
    candidate_logprobs = list(logprobs)
    trimmed_token_ids: list[int] = []
    trim_token_ids = {
        token_id
        for token_id in (
            getattr(tokenizer, "eos_token_id", None),
            getattr(tokenizer, "pad_token_id", None),
        )
        if token_id is not None
    }

    while True:
        match_start = _find_subsequence(history_ids, candidate_ids)
        if match_start is not None:
            match_end = match_start + len(candidate_ids)
            return AssistantHistoryAlignment(
                prefix_ids=history_ids[:match_start],
                completion_ids=candidate_ids,
                logprobs=candidate_logprobs,
                suffix_ids=history_ids[match_end:],
                trimmed_token_ids=trimmed_token_ids,
            )
        if not candidate_ids or candidate_ids[-1] not in trim_token_ids:
            break
        trimmed_token_ids.insert(0, candidate_ids.pop())
        candidate_logprobs.pop()

    raise ValueError("assistant completion ids are not a contiguous subsequence of rendered assistant history")


def _format_step_footer(obs: Any) -> str:
    steps = getattr(obs, "steps_taken", 0)
    max_steps = getattr(obs, "max_steps", 15)
    remaining = max_steps - steps

    footer = f"Step {steps}/{max_steps}."
    if remaining <= 5 and steps > 0:
        footer += f" WARNING: Only {remaining} steps left! Apply fixes NOW or the incident will timeout."
    else:
        footer += " Diagnose and fix this incident."
    return footer


def format_observation(
    obs: Any,
    *,
    include_cluster_status: bool = True,
    command_output_chars: int = DEFAULT_COMMAND_OUTPUT_CHARS,
    cluster_status_chars: int = DEFAULT_CLUSTER_STATUS_CHARS,
    hint_chars: int = DEFAULT_HINT_CHARS,
) -> str:
    """Format a single environment observation into user-visible text."""
    command_output = _truncate_text(getattr(obs, "command_output", "") or "", command_output_chars)
    cluster_status = _truncate_text(getattr(obs, "cluster_status_summary", "") or "", cluster_status_chars)
    hint = _truncate_text(getattr(obs, "hint", "") or "", hint_chars)

    sections = []
    if command_output:
        sections.append(command_output)
    if include_cluster_status and cluster_status:
        sections.append(f"CURRENT CLUSTER STATUS:\n{cluster_status}")
    if hint:
        sections.append(f"HINT: {hint}")
    sections.append(_format_step_footer(obs))
    return "\n\n".join(section for section in sections if section)


def _build_variants(
    builder,
    cluster_status_text: str,
) -> list[UserMessageVariant]:
    has_cluster_status = bool(cluster_status_text)
    variants = [
        UserMessageVariant(
            content=builder(include_cluster_status=True),
            cluster_status_included=has_cluster_status,
            snapshot_chars=len(cluster_status_text) if has_cluster_status else 0,
            variant_name="full_with_snapshot",
            compression_stage=0,
        )
    ]
    if has_cluster_status:
        variants.append(
            UserMessageVariant(
                content=builder(include_cluster_status=False),
                cluster_status_included=False,
                snapshot_chars=0,
                variant_name="full_no_snapshot",
                compression_stage=1,
            )
        )
    return variants


def build_observation_message_variants(
    obs: Any,
    *,
    command_output_chars: int = DEFAULT_COMMAND_OUTPUT_CHARS,
    cluster_status_chars: int = DEFAULT_CLUSTER_STATUS_CHARS,
    hint_chars: int = DEFAULT_HINT_CHARS,
) -> list[UserMessageVariant]:
    cluster_status = _truncate_text(getattr(obs, "cluster_status_summary", "") or "", cluster_status_chars)
    return _build_variants(
        lambda *, include_cluster_status: format_observation(
            obs,
            include_cluster_status=include_cluster_status,
            command_output_chars=command_output_chars,
            cluster_status_chars=cluster_status_chars,
            hint_chars=hint_chars,
        ),
        cluster_status,
    )


def build_feedback_message(
    command_events: list[dict[str, str]],
    observation: Any,
    *,
    include_cluster_status: bool = True,
    command_output_chars: int = DEFAULT_COMMAND_OUTPUT_CHARS,
    cluster_status_chars: int = DEFAULT_CLUSTER_STATUS_CHARS,
    hint_chars: int = DEFAULT_HINT_CHARS,
) -> str:
    lines = ["RESULTS FROM YOUR LAST RESPONSE:"]
    for idx, event in enumerate(command_events):
        if idx > 0:
            lines.append("")
        lines.append(f"$ {event['command']}")

        output = _truncate_text(event.get("output", "") or "", command_output_chars)
        if output:
            lines.append(output)

        error = _truncate_text(event.get("error", "") or "", command_output_chars)
        if error:
            lines.append(f"ERROR: {error}")

        hint = _truncate_text(event.get("hint", "") or "", hint_chars)
        if hint:
            lines.append(f"HINT: {hint}")

    sections = ["\n".join(lines)]
    cluster_status = _truncate_text(getattr(observation, "cluster_status_summary", "") or "", cluster_status_chars)
    if include_cluster_status and cluster_status:
        sections.append(f"CURRENT CLUSTER STATUS:\n{cluster_status}")
    sections.append(_format_step_footer(observation))
    return "\n\n".join(section for section in sections if section)


def build_feedback_message_variants(
    command_events: list[dict[str, str]],
    observation: Any,
    *,
    command_output_chars: int = DEFAULT_COMMAND_OUTPUT_CHARS,
    cluster_status_chars: int = DEFAULT_CLUSTER_STATUS_CHARS,
    hint_chars: int = DEFAULT_HINT_CHARS,
) -> list[UserMessageVariant]:
    cluster_status = _truncate_text(getattr(observation, "cluster_status_summary", "") or "", cluster_status_chars)
    has_cluster_status = bool(cluster_status)
    latest_command_events = command_events[-1:] if command_events else command_events
    variants = [
        UserMessageVariant(
            content=build_feedback_message(
                command_events,
                observation,
                include_cluster_status=True,
                command_output_chars=command_output_chars,
                cluster_status_chars=cluster_status_chars,
                hint_chars=hint_chars,
            ),
            cluster_status_included=has_cluster_status,
            snapshot_chars=len(cluster_status) if has_cluster_status else 0,
            variant_name="full_with_snapshot",
            compression_stage=0,
        )
    ]
    if has_cluster_status:
        variants.append(
            UserMessageVariant(
                content=build_feedback_message(
                    command_events,
                    observation,
                    include_cluster_status=False,
                    command_output_chars=command_output_chars,
                    cluster_status_chars=cluster_status_chars,
                    hint_chars=hint_chars,
                ),
                cluster_status_included=False,
                snapshot_chars=0,
                variant_name="full_no_snapshot",
                compression_stage=1,
            )
        )
    variants.extend([
        UserMessageVariant(
            content=build_feedback_message(
                command_events,
                observation,
                include_cluster_status=False,
                command_output_chars=COMPACT_COMMAND_OUTPUT_CHARS,
                cluster_status_chars=cluster_status_chars,
                hint_chars=COMPACT_HINT_CHARS,
            ),
            cluster_status_included=False,
            snapshot_chars=0,
            variant_name="compact_all_events",
            compression_stage=2,
        ),
        UserMessageVariant(
            content=build_feedback_message(
                latest_command_events,
                observation,
                include_cluster_status=False,
                command_output_chars=COMPACT_COMMAND_OUTPUT_CHARS,
                cluster_status_chars=cluster_status_chars,
                hint_chars=COMPACT_HINT_CHARS,
            ),
            cluster_status_included=False,
            snapshot_chars=0,
            variant_name="compact_latest_event",
            compression_stage=3,
        ),
        UserMessageVariant(
            content=build_feedback_message(
                latest_command_events,
                observation,
                include_cluster_status=False,
                command_output_chars=TERSE_COMMAND_OUTPUT_CHARS,
                cluster_status_chars=cluster_status_chars,
                hint_chars=TERSE_HINT_CHARS,
            ),
            cluster_status_included=False,
            snapshot_chars=0,
            variant_name="terse_latest_event",
            compression_stage=4,
        ),
    ])
    return variants


def build_invalid_output_message_variants(
    raw_text: str,
    observation: Any,
    *,
    invalid_output_chars: int = DEFAULT_INVALID_OUTPUT_CHARS,
    command_output_chars: int = DEFAULT_COMMAND_OUTPUT_CHARS,
    cluster_status_chars: int = DEFAULT_CLUSTER_STATUS_CHARS,
    hint_chars: int = DEFAULT_HINT_CHARS,
) -> list[UserMessageVariant]:
    cluster_status = _truncate_text(getattr(observation, "cluster_status_summary", "") or "", cluster_status_chars)
    has_cluster_status = bool(cluster_status)

    def _build(
        include_cluster_status: bool,
        *,
        invalid_output_chars: int,
        command_output_chars: int,
        hint_chars: int,
    ) -> str:
        invalid_output = _truncate_text((raw_text or "").strip() or "(empty response)", invalid_output_chars)
        sections = [
            "Your last response did not contain a valid kubectl command.",
            f"MODEL OUTPUT:\n{invalid_output}",
            format_observation(
                observation,
                include_cluster_status=include_cluster_status,
                command_output_chars=command_output_chars,
                cluster_status_chars=cluster_status_chars,
                hint_chars=hint_chars,
            ),
        ]
        return "\n\n".join(section for section in sections if section)

    variants = [
        UserMessageVariant(
            content=_build(
                True,
                invalid_output_chars=invalid_output_chars,
                command_output_chars=command_output_chars,
                hint_chars=hint_chars,
            ),
            cluster_status_included=has_cluster_status,
            snapshot_chars=len(cluster_status) if has_cluster_status else 0,
            variant_name="full_with_snapshot",
            compression_stage=0,
        )
    ]
    if has_cluster_status:
        variants.append(
            UserMessageVariant(
                content=_build(
                    False,
                    invalid_output_chars=invalid_output_chars,
                    command_output_chars=command_output_chars,
                    hint_chars=hint_chars,
                ),
                cluster_status_included=False,
                snapshot_chars=0,
                variant_name="full_no_snapshot",
                compression_stage=1,
            )
        )
    variants.extend([
        UserMessageVariant(
            content=_build(
                False,
                invalid_output_chars=COMPACT_INVALID_OUTPUT_CHARS,
                command_output_chars=COMPACT_COMMAND_OUTPUT_CHARS,
                hint_chars=COMPACT_HINT_CHARS,
            ),
            cluster_status_included=False,
            snapshot_chars=0,
            variant_name="compact_no_snapshot",
            compression_stage=2,
        ),
        UserMessageVariant(
            content=_build(
                False,
                invalid_output_chars=TERSE_INVALID_OUTPUT_CHARS,
                command_output_chars=TERSE_COMMAND_OUTPUT_CHARS,
                hint_chars=TERSE_HINT_CHARS,
            ),
            cluster_status_included=False,
            snapshot_chars=0,
            variant_name="terse_no_snapshot",
            compression_stage=3,
        ),
    ])
    return variants


def choose_user_message_variant(
    tokenizer: Any,
    messages_prefix: list[dict[str, str]],
    variants: list[UserMessageVariant],
    *,
    max_prompt_tokens: int,
    chat_template: str | None = None,
) -> PromptSelection:
    last_selection: PromptSelection | None = None
    pre_compression_tokens: int | None = None
    for variant in variants:
        messages = [*messages_prefix, {"role": "user", "content": variant.content}]
        prompt_text = render_conversation_prompt(tokenizer, messages, chat_template=chat_template)
        prompt_ids = tokenize_prompt(tokenizer, prompt_text)
        if pre_compression_tokens is None:
            pre_compression_tokens = len(prompt_ids)
        selection = PromptSelection(
            messages=messages,
            prompt_text=prompt_text,
            prompt_ids=prompt_ids,
            prompt_tokens=len(prompt_ids),
            cluster_status_included=variant.cluster_status_included,
            snapshot_chars=variant.snapshot_chars,
            variant_name=variant.variant_name,
            compression_stage=variant.compression_stage,
            pre_compression_tokens=pre_compression_tokens,
            over_budget=len(prompt_ids) > max_prompt_tokens,
        )
        if not selection.over_budget:
            return selection
        last_selection = selection

    if last_selection is None:
        raise ValueError("at least one user message variant is required")
    return last_selection
