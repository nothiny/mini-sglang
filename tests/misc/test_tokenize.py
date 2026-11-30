from __future__ import annotations

import pytest
import torch
from transformers import AutoTokenizer

from minisgl.message import TokenizeQueryMsg
from minisgl.tokenizer.tokenize import TokenizeManager

MODEL = "Qwen/Qwen3-0.6B"

PROMPTS = [
    "Hello world",
    "The quick brown fox jumps over the lazy dog.",
    "Mini-SGLang is a lightweight inference framework.",
]

CHAT_PAYLOAD = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of France?"},
]


@pytest.fixture(scope="module")
def manager() -> TokenizeManager:
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL)
    except Exception as e:  # pragma: no cover - depends on model availability
        pytest.skip(f"cannot load tokenizer for {MODEL}: {e}")
    return TokenizeManager(tokenizer)


def _msgs(payloads):
    return [TokenizeQueryMsg(uid=i, text=p) for i, p in enumerate(payloads)]


def test_batch_tokenize_matches_single(manager: TokenizeManager) -> None:
    batched = manager.tokenize(_msgs(PROMPTS))
    single = [manager.tokenize(_msgs([p]))[0] for p in PROMPTS]
    assert len(batched) == len(PROMPTS)
    for a, b in zip(batched, single, strict=True):
        assert a.dtype == torch.int32
        assert torch.equal(a, b)


def test_batch_tokenize_mixed_payloads(manager: TokenizeManager) -> None:
    payloads = [PROMPTS[0], CHAT_PAYLOAD, PROMPTS[1]]
    results = manager.tokenize(_msgs(payloads))
    # chat payload must equal the manually rendered template
    rendered = manager.tokenizer.apply_chat_template(
        CHAT_PAYLOAD, tokenize=False, add_generation_prompt=True
    )
    expected = manager.tokenize(_msgs([rendered]))[0]
    assert torch.equal(results[1], expected)
    assert torch.equal(results[0], manager.tokenize(_msgs([PROMPTS[0]]))[0])


if __name__ == "__main__":
    pytest.main([__file__])
