from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Any, List, Tuple

import torch
from minisgl.distributed import DistributedInfo
from minisgl.utils import cached_load_hf_config

if TYPE_CHECKING:
    from minisgl.models import ModelConfig
    from minisgl.moe import MoeBackendConfig


@dataclass(frozen=True)
class EngineConfig:
    model_path: str
    tp_info: DistributedInfo
    dtype: torch.dtype
    max_running_req: int = 256
    attention_backend: str = "auto"
    moe_backend: str = "auto"
    moe_enable_workspace_cache: bool = True
    moe_small_m_threshold: int = 0
    moe_autotune: bool = False
    expert_parallel_size: int = 1
    moe_expert_parallel_overlap: bool = True
    moe_expert_parallel_dispatch: str = "dynamic"
    moe_expert_placement: str = "contiguous"
    moe_replicated_experts: Tuple[int, ...] = ()
    moe_expert_quantization: str = "none"
    moe_expert_offload: bool = False
    moe_expert_cache_size: int = 0
    moe_expert_cache_eviction_policy: str = "lru"
    moe_expert_offload_overlap: bool = True
    moe_expert_offload_wave_size: int = 8
    cuda_graph_bs: List[int] | None = None
    cuda_graph_max_bs: int | None = None
    page_size: int = 1
    memory_ratio: float = 0.9
    distributed_timeout: float = 60.0
    use_dummy_weight: bool = False
    use_pynccl: bool = True
    max_seq_len_override: int | None = None
    num_page_override: int | None = None  # if not None, will override the number of pages

    # Hierarchical KV cache (L1 GPU -> L2 pinned RAM -> L3 local storage).
    enable_hicache: bool = False
    hicache_size_gb: float | None = None
    hicache_ratio: float = 1.0
    hicache_storage_size_gb: float | None = None
    hicache_storage_ratio: float = 0.0
    hicache_storage_path: str | None = None
    hicache_io_workers: int = 2
    hicache_staging_pages: int = 8
    hicache_promote_storage: bool = True
    hicache_policy: str = "cost"
    hicache_recompute_us_per_token: float = 50.0
    hicache_host_bandwidth_gib_s: float = 12.0
    hicache_storage_bandwidth_gib_s: float = 3.0
    hicache_cost_margin: float = 1.1
    hicache_prefetch: bool = True
    hicache_transfer_backend: str = "auto"

    @cached_property
    def hf_config(self) -> Any:
        return cached_load_hf_config(self.model_path)

    @cached_property
    def model_config(self) -> ModelConfig:
        from minisgl.models import ModelConfig

        return ModelConfig.from_hf(self.hf_config)

    @property
    def max_seq_len(self) -> int:
        if self.max_seq_len_override is not None:
            return self.max_seq_len_override
        return self.model_config.rotary_config.max_position

    @property
    def max_forward_len(self) -> int:
        return self.max_seq_len

    @property
    def moe_backend_config(self) -> MoeBackendConfig:
        from minisgl.moe import MoeBackendConfig

        ep_rank = self.tp_info.rank if self.expert_parallel_size > 1 else 0
        return MoeBackendConfig(
            enable_workspace_cache=self.moe_enable_workspace_cache,
            small_m_threshold=self.moe_small_m_threshold,
            autotune=self.moe_autotune,
            expert_parallel_size=self.expert_parallel_size,
            expert_parallel_rank=ep_rank,
            expert_parallel_overlap=self.moe_expert_parallel_overlap,
            expert_parallel_dispatch=self.moe_expert_parallel_dispatch,  # type: ignore[arg-type]
            expert_placement=self.moe_expert_placement,  # type: ignore[arg-type]
            replicated_experts=self.moe_replicated_experts,
            expert_quantization=self.moe_expert_quantization,  # type: ignore[arg-type]
            expert_offload=self.moe_expert_offload,
            expert_cache_size=self.moe_expert_cache_size,
            expert_cache_eviction_policy=self.moe_expert_cache_eviction_policy,
            expert_offload_overlap=self.moe_expert_offload_overlap,
            expert_offload_wave_size=self.moe_expert_offload_wave_size,
        )

    @property
    def distributed_addr(self) -> str:
        return "tcp://127.0.0.1:2333"
