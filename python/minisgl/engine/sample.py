from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional

import torch
from minisgl.utils import is_sm90_supported, nvtx_annotate

if TYPE_CHECKING:
    from minisgl.core import Batch, Req


@dataclass
class PenaltyData:
    """Scattered logits penalties, indexed by (row, token) pairs.

    Repetition penalty (HF semantics) rescales logits of every token that
    appeared in the prompt or the generated output. Frequency/presence
    penalties (OpenAI semantics) add a bias to generated tokens only.
    """

    # repetition penalty: unique (row, token) pairs, multiplicative rescale
    rep_rows: torch.Tensor  # int64 [n]
    rep_toks: torch.Tensor  # int64 [n]
    rep_vals: torch.Tensor  # float32 [n]
    # frequency/presence penalty: unique (row, token) pairs, additive bias
    bias_rows: torch.Tensor  # int64 [n]
    bias_toks: torch.Tensor  # int64 [n]
    bias_vals: torch.Tensor  # float32 [n]


@dataclass
class BatchSamplingArgs:
    temperatures: torch.Tensor | None
    top_k: torch.Tensor | None = None
    top_p: torch.Tensor | None = None
    min_p: torch.Tensor | None = None
    penalties: PenaltyData | None = None


def make_device_tensor(data: List, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.tensor(data, dtype=dtype, pin_memory=True).to(device, non_blocking=True)


def apply_penalties(logits: torch.Tensor, penalties: PenaltyData) -> None:
    """Apply logits penalties in place. `logits` is [bs, vocab] on device."""
    if penalties.rep_rows.numel() > 0:
        vals = logits[penalties.rep_rows, penalties.rep_toks]
        factors = penalties.rep_vals.to(logits.dtype)
        logits[penalties.rep_rows, penalties.rep_toks] = torch.where(
            vals > 0, vals / factors, vals * factors
        )
    if penalties.bias_rows.numel() > 0:
        logits[penalties.bias_rows, penalties.bias_toks] += penalties.bias_vals.to(logits.dtype)


def apply_min_p(probs: torch.Tensor, min_p: torch.Tensor) -> torch.Tensor:
    """Zero out probabilities below `min_p * max_prob` and renormalize.

    Unlike top-p, min-p is scale-relative filtering. The renormalization keeps
    the distribution valid for the downstream top-k/top-p samplers.
    """
    threshold = min_p.unsqueeze(-1) * probs.max(dim=-1, keepdim=True).values
    probs = torch.where(probs >= threshold, probs, torch.zeros_like(probs))
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def sample_impl(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_k: torch.Tensor | int | None,
    top_p: torch.Tensor | float | None,
    min_p: torch.Tensor | float | None,
) -> torch.Tensor:
    import flashinfer.sampling as sampling

    probs = sampling.softmax(logits, temperatures, enable_pdl=is_sm90_supported())
    if min_p is not None:
        probs = apply_min_p(probs, min_p)

    if top_k is None and top_p is None:
        return sampling.sampling_from_probs(probs)

    if top_p is None:
        assert top_k is not None
        return sampling.top_k_sampling_from_probs(probs, top_k)

    if top_k is None:
        assert top_p is not None
        return sampling.top_p_sampling_from_probs(probs, top_p)

    assert top_k is not None and top_p is not None
    return sampling.top_k_top_p_sampling_from_probs(probs, top_k, top_p)


@dataclass
class Sampler:
    device: torch.device
    vocab_size: int

    def prepare(
        self, batch: Batch, pending_tokens: Optional[Dict[int, int]] = None
    ) -> BatchSamplingArgs:
        params = [r.sampling_params for r in batch.reqs]
        if all(p.is_greedy for p in params):
            return BatchSamplingArgs(temperatures=None)

        MIN_P = MIN_T = 1e-6
        ts = [max(0.0 if p.is_greedy else p.temperature, MIN_T) for p in params]
        top_ks = [p.top_k if p.top_k >= 1 else self.vocab_size for p in params]
        top_ps = [min(max(p.top_p, MIN_P), 1.0) for p in params]
        min_ps = [p.min_p for p in params]
        temperatures = make_device_tensor(ts, torch.float32, self.device)
        top_k, top_p, min_p = None, None, None
        if any(k != self.vocab_size for k in top_ks):
            top_k = make_device_tensor(top_ks, torch.int32, self.device)
        if any(p < 1.0 for p in top_ps):
            top_p = make_device_tensor(top_ps, torch.float32, self.device)
        if any(m > 0.0 for m in min_ps):
            min_p = make_device_tensor(min_ps, torch.float32, self.device)
        penalties = None
        if any(p.needs_penalties for p in params):
            penalties = self._prepare_penalties(batch.reqs, params, pending_tokens)
        return BatchSamplingArgs(
            temperatures, top_k=top_k, top_p=top_p, min_p=min_p, penalties=penalties
        )

    def _prepare_penalties(
        self,
        reqs: List[Req],
        params: List,
        pending_tokens: Optional[Dict[int, int]],
    ) -> PenaltyData:
        """Build penalty tensors from per-request token histories.

        `pending_tokens` carries the tokens of the in-flight batch (overlap
        scheduling), which have been sampled but not yet appended to the
        requests, so penalty counts stay exact.
        """
        rep_rows, rep_toks, rep_vals = [], [], []
        bias_rows, bias_toks, bias_vals = [], [], []
        for row, (req, p) in enumerate(zip(reqs, params, strict=True)):
            if not p.needs_penalties:
                continue
            pending = pending_tokens.get(req.uid) if pending_tokens else None

            if p.repetition_penalty != 1.0:
                # repetition penalty applies to prompt + generated tokens
                appeared = set(req.input_ids.tolist())
                if pending is not None:
                    appeared.add(pending)
                for tok in appeared:
                    rep_rows.append(row)
                    rep_toks.append(tok)
                    rep_vals.append(p.repetition_penalty)

            if p.frequency_penalty != 0.0 or p.presence_penalty != 0.0:
                # frequency/presence penalties apply to generated tokens only
                counts: Dict[int, int] = {}
                for tok in req.output_ids.tolist():
                    counts[tok] = counts.get(tok, 0) + 1
                if pending is not None:
                    counts[pending] = counts.get(pending, 0) + 1
                for tok, count in counts.items():
                    value = count * p.frequency_penalty - p.presence_penalty
                    if value != 0.0:
                        bias_rows.append(row)
                        bias_toks.append(tok)
                        bias_vals.append(value)

        return PenaltyData(
            rep_rows=make_device_tensor(rep_rows, torch.int64, self.device),
            rep_toks=make_device_tensor(rep_toks, torch.int64, self.device),
            rep_vals=make_device_tensor(rep_vals, torch.float32, self.device),
            bias_rows=make_device_tensor(bias_rows, torch.int64, self.device),
            bias_toks=make_device_tensor(bias_toks, torch.int64, self.device),
            bias_vals=make_device_tensor(bias_vals, torch.float32, self.device),
        )

    @nvtx_annotate("Sampler")
    def sample(self, logits: torch.Tensor, args: BatchSamplingArgs) -> torch.Tensor:
        with torch.cuda.nvtx.range("Sampler"):
            if args.temperatures is None:  # greedy sampling
                return torch.argmax(logits, dim=-1)
            logits = logits.float()
            if args.penalties is not None:
                apply_penalties(logits, args.penalties)
            return sample_impl(logits, args.temperatures, args.top_k, args.top_p, args.min_p)
