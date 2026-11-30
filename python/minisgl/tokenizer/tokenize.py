from __future__ import annotations

from typing import List, Union

import torch
from minisgl.message import TokenizeMsg, TokenizeQueryMsg
from transformers import PreTrainedTokenizerBase

TokenizePayloadMsg = Union[TokenizeMsg, TokenizeQueryMsg]


class TokenizeManager:
    def __init__(self, tokenizer: PreTrainedTokenizerBase) -> None:
        self.tokenizer = tokenizer

    def _render_prompt(self, msg: TokenizePayloadMsg) -> str:
        if isinstance(msg.text, list):
            prompt = self.tokenizer.apply_chat_template(
                msg.text,
                tokenize=False,
                add_generation_prompt=True,
            )
            assert isinstance(prompt, str)
            return prompt
        return msg.text

    def tokenize(self, msgs: List[TokenizePayloadMsg]) -> List[torch.Tensor]:
        """Tokenize a batch of messages.

        Prompts are rendered first (chat template, when needed), then encoded
        in a single batched call so that the fast (Rust) tokenizer can
        parallelize across the batch.
        """
        prompts = [self._render_prompt(msg) for msg in msgs]
        encoded = self.tokenizer(prompts)["input_ids"]
        return [torch.tensor(ids, dtype=torch.int32) for ids in encoded]
