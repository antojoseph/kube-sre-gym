from types import SimpleNamespace

from prompt_utils import apply_chat_template_without_thinking, strip_think_blocks
from train import build_bounded_prompt


class QwenTemplateTokenizer:
    def apply_chat_template(
        self,
        messages,
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    ):
        rendered = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        if add_generation_prompt:
            rendered += "\n<|im_start|>assistant\n"
            if enable_thinking is False:
                rendered += "<think>\n\n</think>\n\n"
        return rendered

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


class LegacyQwenTemplateTokenizer:
    def apply_chat_template(
        self,
        messages,
        add_generation_prompt=True,
        tokenize=False,
    ):
        rendered = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages)
        if add_generation_prompt:
            rendered += "\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        return rendered

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": text.split()}


def test_apply_chat_template_strips_empty_qwen_think_preamble():
    tokenizer = QwenTemplateTokenizer()

    prompt = apply_chat_template_without_thinking(
        tokenizer,
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ],
    )

    assert prompt.endswith("<|im_start|>assistant\n")
    assert "<think>\n\n</think>\n\n" not in prompt


def test_apply_chat_template_strips_empty_preamble_on_typeerror_fallback():
    tokenizer = LegacyQwenTemplateTokenizer()

    prompt = apply_chat_template_without_thinking(
        tokenizer,
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ],
    )

    assert prompt.endswith("<|im_start|>assistant\n")
    assert "<think>\n\n</think>\n\n" not in prompt


def test_strip_think_blocks_removes_reasoning_and_keeps_command():
    text = "<think>\ncheck pods first\n</think>\n\nkubectl get pods -A"

    assert strip_think_blocks(text) == "kubectl get pods -A"


def test_build_bounded_prompt_strips_empty_qwen_think_preamble():
    tokenizer = QwenTemplateTokenizer()
    observation = SimpleNamespace(
        command_output="Current command output",
        cluster_status_summary="cluster-summary",
        hint="Check the failing namespace.",
        steps_taken=1,
        max_steps=15,
    )

    prompt = build_bounded_prompt(
        tokenizer,
        "system instructions stay intact",
        observation,
        [],
        max_prompt_tokens=200,
    )

    assert prompt["over_budget"] is False
    assert prompt["prompt_text"].endswith("<|im_start|>assistant\n")
    assert "<think>\n\n</think>\n\n" not in prompt["prompt_text"]
