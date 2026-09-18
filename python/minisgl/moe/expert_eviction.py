from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from typing import Deque, Dict, Sequence, Tuple


class BaseExpertEvictionPolicy(ABC):
    """Victim-selection interface for the per-layer GPU expert cache.

    The cache owns slots, transfers, and the expert-to-slot mapping; a policy
    only observes the control-plane stream of resident/missing expert IDs and
    chooses which resident expert to evict when a slot is needed. Replacement
    metadata deliberately persists across evictions: route streams revisit the
    same experts, and forgetting that history is exactly what makes strict LRU
    thrash on cyclic route patterns.
    """

    name = "base"

    def on_load(self, expert_id: int, now_ns: int) -> None:
        """An expert was admitted to the cache."""

    def on_hit(self, expert_id: int, now_ns: int) -> None:
        """A requested expert was already resident."""

    def on_evict(self, expert_id: int, now_ns: int) -> None:
        """A resident expert was selected for eviction."""

    @abstractmethod
    def select_victim(self, eligible: Sequence[int], now_ns: int) -> int:
        """Choose one of ``eligible`` resident experts to evict."""


def _require_eligible(eligible: Sequence[int]) -> None:
    if not eligible:
        raise ValueError("select_victim requires at least one eligible expert")


class LRUExpertPolicy(BaseExpertEvictionPolicy):
    name = "lru"

    def __init__(self) -> None:
        self.last_access_ns: Dict[int, int] = {}

    def on_load(self, expert_id: int, now_ns: int) -> None:
        self.last_access_ns[expert_id] = now_ns

    def on_hit(self, expert_id: int, now_ns: int) -> None:
        self.last_access_ns[expert_id] = now_ns

    def select_victim(self, eligible: Sequence[int], now_ns: int) -> int:
        _require_eligible(eligible)
        return min(
            eligible,
            key=lambda expert_id: (self.last_access_ns.get(expert_id, 0), expert_id),
        )


class LFUExpertPolicy(BaseExpertEvictionPolicy):
    """Lowest access count with recency as the tie-breaker.

    Counts are remembered after eviction so a hot expert that briefly loses its
    slot regains priority when reloaded. Stale counts decay only through the
    recency tie-breaker; workloads with drifting routes should prefer
    ``frequency-decay``.
    """

    name = "lfu"

    def __init__(self) -> None:
        self.access_count: Dict[int, int] = {}
        self.last_access_ns: Dict[int, int] = {}

    def _touch(self, expert_id: int, now_ns: int) -> None:
        self.access_count[expert_id] = self.access_count.get(expert_id, 0) + 1
        self.last_access_ns[expert_id] = now_ns

    def on_load(self, expert_id: int, now_ns: int) -> None:
        self._touch(expert_id, now_ns)

    def on_hit(self, expert_id: int, now_ns: int) -> None:
        self._touch(expert_id, now_ns)

    def select_victim(self, eligible: Sequence[int], now_ns: int) -> int:
        _require_eligible(eligible)
        return min(
            eligible,
            key=lambda expert_id: (
                self.access_count.get(expert_id, 0),
                self.last_access_ns.get(expert_id, 0),
                expert_id,
            ),
        )


class FrequencyDecayExpertPolicy(BaseExpertEvictionPolicy):
    """Lowest exponentially decayed access frequency.

    ``frequency = frequency * 2^(-elapsed / half_life) + 1`` on every load or
    hit, evaluated again at selection time. This keeps LFU's protection against
    cyclic thrash while forgetting route distributions that are no longer
    current.
    """

    name = "frequency-decay"

    def __init__(self, half_life_seconds: float = 60.0) -> None:
        if not math.isfinite(half_life_seconds) or half_life_seconds <= 0:
            raise ValueError("half_life_seconds must be greater than 0")
        self.half_life_ns = half_life_seconds * 1_000_000_000
        self.frequency: Dict[int, float] = {}
        self.last_update_ns: Dict[int, int] = {}
        self.last_access_ns: Dict[int, int] = {}

    def _decay(self, expert_id: int, now_ns: int) -> float:
        elapsed_ns = max(now_ns - self.last_update_ns.get(expert_id, 0), 0)
        frequency = self.frequency.get(expert_id, 0.0)
        return frequency * math.exp(-math.log(2) * elapsed_ns / self.half_life_ns)

    def _touch(self, expert_id: int, now_ns: int) -> None:
        self.frequency[expert_id] = self._decay(expert_id, now_ns) + 1.0
        self.last_update_ns[expert_id] = now_ns
        self.last_access_ns[expert_id] = now_ns

    def on_load(self, expert_id: int, now_ns: int) -> None:
        self._touch(expert_id, now_ns)

    def on_hit(self, expert_id: int, now_ns: int) -> None:
        self._touch(expert_id, now_ns)

    def select_victim(self, eligible: Sequence[int], now_ns: int) -> int:
        _require_eligible(eligible)
        return min(
            eligible,
            key=lambda expert_id: (
                self._decay(expert_id, now_ns),
                self.last_access_ns.get(expert_id, 0),
                expert_id,
            ),
        )


class LRUKExpertPolicy(BaseExpertEvictionPolicy):
    """Evict the expert whose K-th most recent access is oldest.

    Experts with fewer than K recorded accesses are evicted first, which filters
    out one-off routes before touching the repeatedly-used set.
    """

    name = "lru-k"

    def __init__(self, k: int = 2) -> None:
        if k < 1:
            raise ValueError("k must be at least 1")
        self.k = k
        self.access_history: Dict[int, Deque[int]] = {}

    def _touch(self, expert_id: int, now_ns: int) -> None:
        self.access_history.setdefault(expert_id, deque(maxlen=self.k)).append(now_ns)

    def on_load(self, expert_id: int, now_ns: int) -> None:
        self._touch(expert_id, now_ns)

    def on_hit(self, expert_id: int, now_ns: int) -> None:
        self._touch(expert_id, now_ns)

    def _priority(self, expert_id: int) -> Tuple[bool, int, int]:
        history = self.access_history.get(expert_id)
        if not history:
            return False, 0, expert_id
        if len(history) < self.k:
            return False, history[-1], expert_id
        return True, history[0], expert_id

    def select_victim(self, eligible: Sequence[int], now_ns: int) -> int:
        _require_eligible(eligible)
        return min(eligible, key=self._priority)


_EXPERT_EVICTION_POLICIES = {
    LRUExpertPolicy.name: LRUExpertPolicy,
    LFUExpertPolicy.name: LFUExpertPolicy,
    FrequencyDecayExpertPolicy.name: FrequencyDecayExpertPolicy,
    LRUKExpertPolicy.name: LRUKExpertPolicy,
}

SUPPORTED_EXPERT_EVICTION_POLICIES = tuple(sorted(_EXPERT_EVICTION_POLICIES))


def create_expert_eviction_policy(name: str) -> BaseExpertEvictionPolicy:
    try:
        return _EXPERT_EVICTION_POLICIES[name]()
    except KeyError:
        raise ValueError(
            f"Unknown expert cache eviction policy '{name}'; "
            f"expected one of {', '.join(SUPPORTED_EXPERT_EVICTION_POLICIES)}"
        ) from None


def create_configured_expert_eviction_policy() -> BaseExpertEvictionPolicy:
    # Imported lazily: the config module instantiates a default MoeBackendConfig at
    # import time, which would otherwise create a cycle through this module.
    from .config import get_moe_backend_config

    return create_expert_eviction_policy(
        get_moe_backend_config().expert_cache_eviction_policy
    )


__all__ = [
    "SUPPORTED_EXPERT_EVICTION_POLICIES",
    "BaseExpertEvictionPolicy",
    "FrequencyDecayExpertPolicy",
    "LFUExpertPolicy",
    "LRUExpertPolicy",
    "LRUKExpertPolicy",
    "create_configured_expert_eviction_policy",
    "create_expert_eviction_policy",
]
