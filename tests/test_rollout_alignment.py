from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rollout_transcript import (
    EMPTY_THINK_PREAMBLE,
    RolloutTranscript,
    build_assistant_history_alignment,
    implicit_assistant_prefix_ids,
    tokenize_prompt,
)


class TrainingLikeTokenizer:
    chat_template = "fake-template"

    def apply_chat_template(
        self,
        messages,
        add_generation_prompt=True,
        tokenize=False,
        chat_template=None,
    ):
        rendered = []
        for message in messages:
            content = message["content"]
            if (
                chat_template == "training-template"
                and message["role"] == "assistant"
                and not content.lstrip().startswith("<think>")
            ):
                content = f"{EMPTY_THINK_PREAMBLE}{content}"
            rendered.append(f"<{message['role']}>{content}</{message['role']}>")
        if add_generation_prompt:
            rendered.append("<assistant>")
        return "".join(rendered)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) for ch in text]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(token_id) for token_id in ids)


class SpecialTokenTokenizer(TrainingLikeTokenizer):
    all_special_ids = [0, 1]

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(ch) + 10 for ch in text]}

    def decode(self, ids, skip_special_tokens=False):
        rendered = []
        for token_id in ids:
            if token_id in self.all_special_ids:
                if skip_special_tokens:
                    continue
                rendered.append(f"<special:{token_id}>")
            else:
                rendered.append(chr(token_id - 10))
        return "".join(rendered)


def test_implicit_assistant_prefix_ids_added_for_plain_command_with_training_template():
    tokenizer = TrainingLikeTokenizer()

    prefix_ids = implicit_assistant_prefix_ids(
        tokenizer,
        "kubectl get pods",
        chat_template="training-template",
    )

    assert prefix_ids == tokenize_prompt(tokenizer, EMPTY_THINK_PREAMBLE)


def test_implicit_assistant_prefix_ids_skipped_for_explicit_think_block():
    tokenizer = TrainingLikeTokenizer()

    prefix_ids = implicit_assistant_prefix_ids(
        tokenizer,
        "<think>\ntriage first\n</think>\n\nkubectl get pods",
        chat_template="training-template",
    )

    assert prefix_ids == []


def test_build_assistant_history_alignment_adds_hidden_prefix_and_suffix():
    tokenizer = TrainingLikeTokenizer()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "obs1"},
    ]
    assistant_text = "kubectl get pods"
    raw_completion_ids = tokenize_prompt(tokenizer, assistant_text)

    alignment = build_assistant_history_alignment(
        tokenizer,
        messages,
        assistant_text,
        raw_completion_ids,
        [-0.1] * len(raw_completion_ids),
        chat_template="training-template",
    )

    assert alignment.prefix_ids == tokenize_prompt(tokenizer, EMPTY_THINK_PREAMBLE)
    assert alignment.suffix_ids == tokenize_prompt(tokenizer, "</assistant>")
    assert alignment.completion_ids == raw_completion_ids
    assert alignment.trimmed_token_ids == []


def test_build_assistant_history_alignment_preserves_explicit_think_blocks():
    tokenizer = TrainingLikeTokenizer()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "obs1"},
    ]
    assistant_text = "<think>\ntriage first\n</think>\n\nkubectl get pods"
    raw_completion_ids = tokenize_prompt(tokenizer, assistant_text)

    alignment = build_assistant_history_alignment(
        tokenizer,
        messages,
        assistant_text,
        raw_completion_ids,
        [-0.1] * len(raw_completion_ids),
        chat_template="training-template",
    )

    assert alignment.prefix_ids == []
    assert alignment.suffix_ids == tokenize_prompt(tokenizer, "</assistant>")
    assert alignment.completion_ids == raw_completion_ids


def test_build_assistant_history_alignment_strips_hidden_special_tokens():
    tokenizer = SpecialTokenTokenizer()
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "obs1"},
    ]
    assistant_text = "<think>\ntriage first\n</think>\n\nkubectl get pods"
    visible_completion_ids = tokenize_prompt(tokenizer, assistant_text)
    raw_completion_ids = [0, *visible_completion_ids, 1]

    alignment = build_assistant_history_alignment(
        tokenizer,
        messages,
        assistant_text,
        raw_completion_ids,
        [-0.1] * len(raw_completion_ids),
        chat_template="training-template",
    )

    assert alignment.prefix_ids == []
    assert alignment.suffix_ids == tokenize_prompt(tokenizer, "</assistant>")
    assert alignment.completion_ids == visible_completion_ids
    assert alignment.trimmed_token_ids == [0, 1]


def test_rollout_transcript_sync_prompt_accepts_hidden_assistant_prefix_and_suffix():
    tokenizer = TrainingLikeTokenizer()
    transcript = RolloutTranscript(messages=[{"role": "system", "content": "sys"}])
    prompt_text = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "obs1"},
        ],
        add_generation_prompt=True,
        tokenize=False,
        chat_template="training-template",
    )
    prompt_ids = tokenize_prompt(tokenizer, prompt_text)
    transcript.sync_prompt(prompt_ids)
    transcript.messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "obs1"},
    ]

    assistant_text = "kubectl get pods"
    raw_completion_ids = tokenize_prompt(tokenizer, assistant_text)
    alignment = build_assistant_history_alignment(
        tokenizer,
        transcript.messages,
        assistant_text,
        raw_completion_ids,
        [-0.1] * len(raw_completion_ids),
        chat_template="training-template",
    )
    transcript.append_assistant(
        alignment.completion_ids,
        alignment.logprobs,
        assistant_text,
        prefix_ids=alignment.prefix_ids,
        suffix_ids=alignment.suffix_ids,
    )

    followup_prompt_text = tokenizer.apply_chat_template(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "obs1"},
            {"role": "assistant", "content": assistant_text},
            {"role": "user", "content": "obs2"},
        ],
        add_generation_prompt=True,
        tokenize=False,
        chat_template="training-template",
    )
    followup_prompt_ids = tokenize_prompt(tokenizer, followup_prompt_text)

    env_delta_tokens = transcript.sync_prompt(followup_prompt_ids)

    assert env_delta_tokens == len(tokenize_prompt(tokenizer, "<user>obs2</user><assistant>"))
    assert transcript.env_mask == (
        [0] * len(alignment.prefix_ids)
        + [1] * len(raw_completion_ids)
        + [0] * len(alignment.suffix_ids)
        + [0] * env_delta_tokens
    )
