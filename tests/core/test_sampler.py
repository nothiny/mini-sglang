from __future__ import annotations

import pytest
import torch

from minisgl.core import Batch, Req, SamplingParams
from minisgl.engine.sample import BatchSamplingArgs, Sampler, apply_min_p, apply_penalties

VOCAB = 16
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_req(uid: int, prompt: list, params: SamplingParams, generated: list = ()) -> Req:
    req = Req(
        input_ids=torch.tensor(prompt, dtype=torch.int32),
        table_idx=0,
        cached_len=0,
        output_len=32,
        uid=uid,
        sampling_params=params,
        cache_handle=None,  # type: ignore[arg-type]
    )
    for token in generated:
        req.append_host(torch.tensor([token], dtype=torch.int32))
    return req


def _make_batch(reqs: list) -> Batch:
    return Batch(reqs=reqs, phase="decode")


def test_is_greedy_and_needs_penalties() -> None:
    base = SamplingParams()
    assert base.is_greedy
    assert not base.needs_penalties

    assert not SamplingParams(temperature=0.7).is_greedy
    assert not SamplingParams(temperature=0.7, top_k=8).is_greedy
    assert not SamplingParams(temperature=0.7, top_p=0.9).is_greedy
    assert not SamplingParams(temperature=0.7, min_p=0.1).is_greedy
    assert not SamplingParams(temperature=0.7, frequency_penalty=0.5).is_greedy
    assert not SamplingParams(temperature=0.7, presence_penalty=-1.0).is_greedy
    assert not SamplingParams(temperature=0.7, repetition_penalty=1.3).is_greedy

    greedy_with_penalty = SamplingParams(temperature=0.0, repetition_penalty=1.5)
    assert not greedy_with_penalty.is_greedy
    assert greedy_with_penalty.needs_penalties


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sampler tests require CUDA")
def test_repetition_penalty() -> None:
    params = SamplingParams(temperature=0.7, repetition_penalty=1.5)
    # prompt = [5], generated = [7, 7, 9] -> appeared = {5, 7, 9}
    req = _make_req(0, [5, 7, 7, 9], params)
    sampler = Sampler(DEVICE, VOCAB)
    args = sampler.prepare(_make_batch([req]))
    assert args.penalties is not None

    torch.cuda.synchronize()
    logits = torch.zeros(1, VOCAB, device=DEVICE)
    logits[0, 5] = 2.0  # positive logit: divided by the penalty
    logits[0, 7] = -1.0  # negative logit: multiplied by the penalty
    logits[0, 9] = 1.0
    apply_penalties(logits, args.penalties)
    assert logits[0, 5].item() == pytest.approx(2.0 / 1.5)
    assert logits[0, 7].item() == pytest.approx(-1.0 * 1.5)
    assert logits[0, 9].item() == pytest.approx(1.0 / 1.5)
    # untouched token
    assert logits[0, 0].item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sampler tests require CUDA")
def test_frequency_presence_penalty() -> None:
    params = SamplingParams(temperature=0.7, frequency_penalty=1.0, presence_penalty=0.5)
    # prompt = [3], generated = [7, 7, 9]: counts 7 -> 2, 9 -> 1
    req = _make_req(0, [3], params, generated=[7, 7, 9])
    sampler = Sampler(DEVICE, VOCAB)
    args = sampler.prepare(_make_batch([req]))
    assert args.penalties is not None

    torch.cuda.synchronize()
    logits = torch.zeros(1, VOCAB, device=DEVICE)
    apply_penalties(logits, args.penalties)
    # bias: 7 -> 2 * 1.0 - 0.5, 9 -> 1 * 1.0 - 0.5; prompt token 3 untouched
    assert logits[0, 7].item() == pytest.approx(1.5)
    assert logits[0, 9].item() == pytest.approx(0.5)
    assert logits[0, 3].item() == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sampler tests require CUDA")
def test_penalty_counts_pending_tokens() -> None:
    # Under overlap scheduling the last sampled token is not yet in input_ids.
    # It must still be counted (prompt = [2], appended = [4], pending = 4).
    params = SamplingParams(temperature=0.7, frequency_penalty=1.0)
    req = _make_req(0, [2], params, generated=[4])
    sampler = Sampler(DEVICE, VOCAB)
    args = sampler.prepare(_make_batch([req]), pending_tokens={0: 4})
    assert args.penalties is not None

    torch.cuda.synchronize()
    logits = torch.zeros(1, VOCAB, device=DEVICE)
    apply_penalties(logits, args.penalties)
    assert logits[0, 4].item() == pytest.approx(2.0)  # counted twice
    assert logits[0, 2].item() == 0.0  # prompt tokens are not frequency-penalized


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sampler tests require CUDA")
def test_penalty_only_for_configured_requests() -> None:
    plain = SamplingParams(temperature=0.7)
    penalized = SamplingParams(temperature=0.7, presence_penalty=1.0)
    batch = _make_batch(
        [_make_req(0, [1, 2], plain), _make_req(1, [3], penalized, generated=[4, 4])]
    )
    sampler = Sampler(DEVICE, VOCAB)
    args = sampler.prepare(batch)
    assert args.penalties is not None

    torch.cuda.synchronize()
    logits = torch.zeros(2, VOCAB, device=DEVICE)
    apply_penalties(logits, args.penalties)
    assert logits[0].abs().sum().item() == 0.0  # row 0 untouched
    assert logits[1, 4].item() == pytest.approx(-1.0)


def test_apply_min_p() -> None:
    if not torch.cuda.is_available():
        pytest.skip("sampler tests require CUDA")
    probs = torch.tensor([[0.5, 0.3, 0.15, 0.05]], device=DEVICE)
    min_p = torch.tensor([0.3], device=DEVICE)
    filtered = apply_min_p(probs, min_p)
    assert filtered[0, 3].item() == 0.0
    assert filtered[0].sum().item() == pytest.approx(1.0)
    assert filtered[0, 0].item() == pytest.approx(0.5 / 0.95)
    assert filtered[0, 1].item() == pytest.approx(0.3 / 0.95)
    assert filtered[0, 2].item() == pytest.approx(0.15 / 0.95)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sampler tests require CUDA")
def test_sample_repetition_penalty_changes_choice() -> None:
    # Greedy would pick token 6, but it appeared before and gets penalized.
    params = SamplingParams(temperature=1e-7, repetition_penalty=2.0, ignore_eos=True)
    req = _make_req(0, [6, 0], params)
    sampler = Sampler(DEVICE, VOCAB)
    args = sampler.prepare(_make_batch([req]))

    logits = torch.full((1, VOCAB), -10.0, device=DEVICE)
    logits[0, 6] = 3.0  # argmax before penalties
    logits[0, 2] = 2.5  # argmax after penalizing token 6 (3.0 / 2.0 < 2.5)
    next_token = sampler.sample(logits, args)
    assert next_token.item() == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sampler tests require CUDA")
def test_greedy_batch_skips_sampling_args() -> None:
    req = _make_req(0, [1, 2, 3], SamplingParams())
    sampler = Sampler(DEVICE, VOCAB)
    args = sampler.prepare(_make_batch([req]))
    assert isinstance(args, BatchSamplingArgs)
    assert args.temperatures is None
    assert args.penalties is None


if __name__ == "__main__":
    pytest.main([__file__])
