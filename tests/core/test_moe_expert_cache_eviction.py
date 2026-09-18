from __future__ import annotations

import pytest
import torch
from minisgl.moe.expert_eviction import (
    SUPPORTED_EXPERT_EVICTION_POLICIES,
    FrequencyDecayExpertPolicy,
    LFUExpertPolicy,
    LRUExpertPolicy,
    LRUKExpertPolicy,
    create_expert_eviction_policy,
)


def _steps(pairs):
    """Convert [(now_ms, [ids...])] into (ids, now_ns) steps."""
    for now_ms, ids in pairs:
        yield ids, now_ms * 1_000_000


def _simulate(policy, stream, capacity, num_experts):
    """Tiny cache simulator mirroring ExpertResidentCache's control plane."""

    resident: dict[int, int] = {}
    free = list(range(capacity))
    hits = misses = 0
    for ids, now_ns in stream:
        requested = set(ids)
        for expert_id in ids:
            if expert_id in resident:
                hits += 1
                policy.on_hit(expert_id, now_ns)
                continue
            misses += 1
            if free:
                slot = free.pop()
            else:
                eligible = [e for e in resident if e not in requested]
                victim = policy.select_victim(eligible, now_ns)
                slot = resident.pop(victim)
                policy.on_evict(victim, now_ns)
            resident[expert_id] = slot
            policy.on_load(expert_id, now_ns)
    return hits, misses


def _decode_stream(hot=9, stride=2, churn_n=16, churn_every=3, steps=300, step_ms=50):
    """A decode-shaped route stream that reproduces LRU route thrash.

    Each step routes to a 6-expert sliding window over ``hot`` hot experts
    (advancing ``stride`` per step), and every ``churn_every``-th step replaces
    one route with a one-off churn expert. With cache capacity 8 the union of
    recent routes exceeds capacity while remaining cyclic, which is the regime
    where strict LRU thrashes and frequency-aware policies keep the hot set.
    """

    stream = []
    for step in range(steps):
        start = (step * stride) % hot
        ids = [(start + offset) % hot for offset in range(6)]
        if step % churn_every == churn_every - 1:
            ids[-1] = hot + (step % churn_n)
        stream.append((ids, step * step_ms))
    return stream


def test_lru_evicts_least_recent() -> None:
    policy = LRUExpertPolicy()
    now = 1_000_000_000
    policy.on_load(1, now)
    policy.on_load(2, now + 10)
    policy.on_hit(1, now + 20)
    assert policy.select_victim([1, 2], now + 30) == 2


def test_lfu_prefers_hot_experts_under_route_drift() -> None:
    # Capacity 8, a 6-expert sliding window over 9 hot experts, plus one-off
    # churn routes: strict LRU keeps evicting hot experts that are about to be
    # rerouted (thrash), LFU keeps the hot set and always sacrifices churn.
    stream = _decode_stream()
    capacity = 8
    lru_hits, lru_misses = _simulate(LRUExpertPolicy(), stream, capacity, 9 + 16)
    lfu_hits, lfu_misses = _simulate(LFUExpertPolicy(), stream, capacity, 9 + 16)
    lru_rate = lru_hits / (lru_hits + lru_misses)
    lfu_rate = lfu_hits / (lfu_hits + lfu_misses)
    assert lru_rate < 0.72
    assert lfu_rate > lru_rate + 0.1
    assert lfu_rate > 0.8


def test_frequency_decay_forgets_stale_hotness() -> None:
    policy = FrequencyDecayExpertPolicy(half_life_seconds=1.0)
    now = 1_000_000_000
    # Expert 1 was hot long ago; expert 2 was touched just now.
    for i in range(10):
        policy.on_hit(1, now + i)
    policy.on_hit(2, now + 20_000_000_000)
    # After ~5.8 half-lives expert 1's frequency has decayed below expert 2's.
    assert policy.select_victim([1, 2], now + 20_000_000_000) == 1


def test_lru_k_evicts_rarely_accessed_first() -> None:
    policy = LRUKExpertPolicy(k=2)
    now = 1_000_000_000
    policy.on_load(1, now)
    policy.on_load(2, now + 10)
    policy.on_hit(2, now + 20)
    policy.on_hit(2, now + 30)
    # Expert 1 has a single observation; it is evicted before the K-complete one.
    assert policy.select_victim([1, 2], now + 40) == 1


def test_unknown_policy_name_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown expert cache eviction policy"):
        create_expert_eviction_policy("arc")


def test_registry_names_are_unique() -> None:
    assert len(set(SUPPORTED_EXPERT_EVICTION_POLICIES)) == len(
        SUPPORTED_EXPERT_EVICTION_POLICIES
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_resident_cache_hit_rate_improves_with_lfu() -> None:
    from minisgl.moe.weights import ExpertResidentCache

    num_experts, capacity, hidden, intermediate = 28, 8, 32, 16
    w1 = torch.randn(num_experts, 2 * intermediate, hidden, dtype=torch.bfloat16)
    w2 = torch.randn(num_experts, hidden, intermediate, dtype=torch.bfloat16)
    stream = _decode_stream(steps=150)

    rates = {}
    for name in ("lru", "lfu", "frequency-decay"):
        cache = ExpertResidentCache(
            w1,
            w2,
            None,
            None,
            capacity=capacity,
            device=torch.device("cuda"),
            eviction_policy=create_expert_eviction_policy(name),
        )
        for ids, _ in stream:
            plan = cache.prepare(torch.tensor(ids, dtype=torch.int32, device="cuda"))
            if plan.transfers:
                torch.cuda.current_stream().wait_event(plan.transfers[-1].ready_event)
        total = cache.hits + cache.misses
        rates[name] = cache.hits / total

    assert rates["lru"] < 0.72
    assert rates["lfu"] > rates["lru"] + 0.1
    assert rates["frequency-decay"] > rates["lru"] + 0.1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_resident_cache_default_policy_matches_lru() -> None:
    from minisgl.moe.weights import ExpertResidentCache

    num_experts, capacity, hidden, intermediate = 6, 3, 8, 4
    w1 = torch.randn(num_experts, 2 * intermediate, hidden, dtype=torch.bfloat16)
    w2 = torch.randn(num_experts, hidden, intermediate, dtype=torch.bfloat16)
    stream = [(0, 1, 2), (3,), (0, 1), (4, 5), (2,), (3, 0), (5, 4, 1)]

    def run(cache):
        for ids in stream:
            plan = cache.prepare(torch.tensor(ids, dtype=torch.int32, device="cuda"))
            if plan.transfers:
                torch.cuda.current_stream().wait_event(plan.transfers[-1].ready_event)
        return cache.hits, cache.misses, dict(cache._expert_to_slot)

    default = ExpertResidentCache(
        w1, w2, None, None, capacity=capacity, device=torch.device("cuda")
    )
    lru = ExpertResidentCache(
        w1,
        w2,
        None,
        None,
        capacity=capacity,
        device=torch.device("cuda"),
        eviction_policy=LRUExpertPolicy(),
    )
    assert run(default) == run(lru)
