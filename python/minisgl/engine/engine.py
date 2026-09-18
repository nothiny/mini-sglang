from __future__ import annotations

from datetime import timedelta
from typing import Any, Dict, NamedTuple, Tuple

import torch
from minisgl.attention import create_attention_backend
from minisgl.core import Batch, Context, Req, set_global_ctx
from minisgl.distributed import destroy_distributed, enable_pynccl_distributed, set_tp_info
from minisgl.kvcache import create_kvcache_pool
from minisgl.layers import get_moe_expert_cache_bytes, prepare_moe_weights, set_rope_device
from minisgl.models import create_model, load_weight
from minisgl.moe import create_moe_backend, set_moe_backend_config
from minisgl.utils import div_even, init_logger, is_sm90_supported, is_sm100_supported, torch_dtype

from .config import EngineConfig
from .graph import GraphRunner, get_free_memory, mem_GB
from .sample import BatchSamplingArgs, Sampler

logger = init_logger(__name__)


class ForwardOutput(NamedTuple):
    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    copy_done_event: torch.cuda.Event
    forward_start_event: torch.cuda.Event
    extend_tokens: int


class Engine:
    def __init__(self, config: EngineConfig):
        assert not torch.cuda.is_initialized()
        set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)
        _adjust_config(config)
        set_moe_backend_config(config.moe_backend_config)

        self.device = torch.device(f"cuda:{config.tp_info.rank}")
        torch.cuda.set_device(self.device)
        torch.manual_seed(42)
        self.stream = torch.cuda.Stream()
        torch.cuda.set_stream(self.stream)
        self.dtype = config.dtype
        self.ctx = Context(config.page_size)
        set_global_ctx(self.ctx)

        self.tp_cpu_group = self._init_communication(config)
        init_free_memory = self._sync_get_memory()[1]
        logger.info_rank0(f"Free memory before loading model: {mem_GB(init_free_memory)}")

        # ======================= Model initialization ========================
        set_rope_device(self.device)
        with torch.device("meta"), torch_dtype(config.dtype):
            self.model = create_model(config.model_config)
        self.model.load_state_dict(self._load_weight_state_dict(config))
        if config.model_config.is_moe:
            prepare_moe_weights(self.model, self.device)

        # ======================= KV cache initialization ========================
        self.kv_bytes_per_token = _get_kv_bytes_per_token(config)
        self.num_pages = self._determine_num_pages(init_free_memory, config)
        num_tokens = self.num_pages * config.page_size
        self.ctx.kv_cache = self.kv_cache = create_kvcache_pool(
            model_config=config.model_config,
            num_pages=self.num_pages + 1,  # +1 for dummy page
            page_size=config.page_size,
            device=self.device,
            dtype=self.dtype,
        )

        # ======================= Page table initialization ========================
        # NOTE: 1. aligned to 128 bytes; 2. store raw locations instead of pages
        self.max_seq_len = min(config.max_seq_len, num_tokens)
        aligned_max_seq_len = _align_up_32(self.max_seq_len)
        self.ctx.page_table = self.page_table = torch.zeros(  # + 1 for dummy request
            (config.max_running_req + 1, aligned_max_seq_len),
            dtype=torch.int32,
            device=self.device,
        )

        # ======================= Attention & MoE backend initialization ========================
        self.ctx.attn_backend = self.attn_backend = create_attention_backend(
            config.attention_backend, config.model_config
        )
        if config.model_config.is_moe:
            self.ctx.moe_backend = self.moe_backend = create_moe_backend(
                config.moe_backend,
                config.moe_backend_config,
            )

        # ======================= Sampler initialization ========================
        self.sampler = Sampler(self.device, config.model_config.vocab_size)

        post_free_memory = self._sync_get_memory()[0]
        logger.info_rank0(f"Free memory after initialization: {mem_GB(post_free_memory)}")

        # ======================= Graph capture initialization ========================
        self.dummy_req = Req(
            input_ids=torch.tensor([0], dtype=torch.int32, device="cpu"),
            table_idx=config.max_running_req,
            cached_len=0,
            output_len=1,
            uid=-1,
            sampling_params=None,  # type: ignore
            cache_handle=None,  # type: ignore
        )
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)  # point to dummy page
        self.graph_runner = GraphRunner(
            stream=self.stream,
            device=self.device,
            model=self.model,
            attn_backend=self.attn_backend,
            cuda_graph_bs=config.cuda_graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
            free_memory=init_free_memory,
            max_seq_len=aligned_max_seq_len,
            vocab_size=config.model_config.vocab_size,
            dummy_req=self.dummy_req,
        )

    def _init_communication(self, config: EngineConfig) -> torch.distributed.ProcessGroup:
        if config.tp_info.size == 1 or config.use_pynccl:
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            max_bytes = (
                config.max_forward_len * config.model_config.hidden_size * self.dtype.itemsize
            )
            enable_pynccl_distributed(config.tp_info, tp_cpu_group, max_bytes)
        else:
            torch.distributed.init_process_group(
                backend="nccl",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.new_group(backend="gloo")
            assert tp_cpu_group is not None
        return tp_cpu_group

    def _load_weight_state_dict(self, config: EngineConfig) -> Dict[str, torch.Tensor]:
        if config.use_dummy_weight:
            return {
                k: torch.randn_like(v, device=self.device)
                for k, v in self.model.state_dict().items()
            }
        else:
            return {
                key: (
                    value
                    if config.moe_expert_quantization != "none" and ".experts." in key
                    else value.to(self.dtype)
                )
                for key, value in load_weight(config.model_path, self.device)
            }

    def _determine_num_pages(self, old_free_memory: int, config: EngineConfig) -> int:
        new_free_memory = self._sync_get_memory()[1]
        cache_per_page = self.kv_bytes_per_token * config.page_size
        num_pages = config.num_page_override
        if num_pages is None:
            model_memory = old_free_memory - new_free_memory
            expert_cache_memory = 0
            if config.moe_expert_offload:
                expert_cache_memory = get_moe_expert_cache_bytes(
                    self.model,
                    config.moe_expert_cache_size,
                )
                logger.info_rank0(
                    f"Reserving {mem_GB(expert_cache_memory)} for the GPU expert cache"
                )
            available_memory = (
                int(config.memory_ratio * old_free_memory) - model_memory - expert_cache_memory
            )
            num_pages = available_memory // cache_per_page

        assert num_pages > 1, "Not enough memory for KV cache, try reducing --num-pages"
        num_tokens = num_pages * config.page_size
        real_kv_size = num_pages * cache_per_page
        logger.info(f"Allocating {num_tokens} tokens for KV cache, K + V = {mem_GB(real_kv_size)}")
        return num_pages

    def _sync_get_memory(self) -> Tuple[int, int]:
        """Get the min and max free memory across TP ranks."""
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        free_memory = get_free_memory(self.device)
        free_mem_tensor = torch.tensor([free_memory, -free_memory], device="cpu", dtype=torch.int64)
        torch.distributed.all_reduce(
            free_mem_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
        )
        min_free_memory = int(free_mem_tensor[0].item())
        max_free_memory = -int(free_mem_tensor[1].item())
        if max_free_memory - min_free_memory > 2 * 1024 * 1024 * 1024:
            logger.error(
                f"Memory across TP ranks are imbalanced:"
                f" min {mem_GB(min_free_memory)}, max {mem_GB(max_free_memory)}"
            )
            raise RuntimeError("Memory across TP ranks are imbalanced")

        return min_free_memory, max_free_memory

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        assert torch.cuda.current_stream() == self.stream
        extend_tokens = sum(req.extend_len for req in batch.reqs)
        forward_start_event = torch.cuda.Event(enable_timing=True)
        forward_start_event.record(self.stream)
        with self.ctx.forward_batch(batch):
            if self.graph_runner.can_use_cuda_graph(batch):
                logits = self.graph_runner.replay(batch)
            else:
                logits = self.model.forward()

        for req in batch.reqs:
            req.complete_one()

        next_tokens_gpu = self.sampler.sample(logits[: batch.size], args).to(torch.int32)
        next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
        copy_done_event = torch.cuda.Event(enable_timing=True)
        copy_done_event.record(self.stream)
        return ForwardOutput(
            next_tokens_gpu,
            next_tokens_cpu,
            copy_done_event,
            forward_start_event,
            extend_tokens,
        )

    def shutdown(self) -> None:
        self.graph_runner.destroy_cuda_graphs()
        torch.distributed.destroy_process_group()
        destroy_distributed()


def _align_up_32(num: int) -> int:
    return (num + 31) // 32 * 32


def _get_kv_bytes_per_token(config: EngineConfig) -> int:
    if config.model_config.is_mla:
        return (
            (config.model_config.kv_lora_rank + config.model_config.qk_rope_head_dim)
            * config.dtype.itemsize
            * config.model_config.num_layers
        )
    return (
        2  # key + value
        * config.model_config.head_dim
        * div_even(config.model_config.num_kv_heads, config.tp_info.size, allow_replicate=True)
        * config.dtype.itemsize
        * config.model_config.num_layers
    )


def _adjust_config(config: EngineConfig) -> None:
    def override(attr: str, value: Any) -> None:  # this is dangerous, use with caution
        object.__setattr__(config, attr, value)

    if config.attention_backend == "auto":
        backend = "trtllm" if is_sm100_supported() else ("fa,fi" if is_sm90_supported() else "fi")
        override("attention_backend", backend)
        logger.info_rank0(f"Auto-selected attention backend: {config.attention_backend}")

    if "trtllm" in config.attention_backend and config.page_size not in [16, 32, 64]:
        override("page_size", 64)
        logger.warning_rank0("Page size is overridden to 64 for TRTLLM backend")

    if config.model_config.is_mla and (config.cuda_graph_bs != [] or config.cuda_graph_max_bs != 0):
        override("cuda_graph_bs", [])
        override("cuda_graph_max_bs", 0)
        logger.warning_rank0(
            "CUDA graphs are disabled for MLA attention: the flashinfer 0.6.17 "
            "tvm-ffi MLA kernel launches do not survive graph capture (see "
            "docs/mla_design.md, CUDA graph section)."
        )

    if config.model_config.is_moe and config.moe_backend == "auto":
        override("moe_backend", "fused")
        logger.info_rank0(f"Auto-selected MoE backend: {config.moe_backend}")

    if config.expert_parallel_size not in (1, config.tp_info.size):
        raise ValueError("expert_parallel_size currently must be 1 or equal tensor parallel size")
    if config.expert_parallel_size > 1:
        if not config.model_config.is_moe:
            raise ValueError("expert parallelism requires an MoE model")
        div_even(config.model_config.num_experts, config.expert_parallel_size)
        if config.use_pynccl:
            override("use_pynccl", False)
            logger.warning_rank0(
                "Expert parallel All-to-All requires torch NCCL; disabling PyNCCL."
            )
        if config.moe_expert_parallel_dispatch == "dynamic" and (
            config.cuda_graph_bs != [] or config.cuda_graph_max_bs != 0
        ):
            override("cuda_graph_bs", [])
            override("cuda_graph_max_bs", 0)
            logger.warning_rank0(
                "CUDA graphs are disabled for variable-size expert-parallel dispatch."
            )
        invalid_replicas = tuple(
            expert_id
            for expert_id in config.moe_replicated_experts
            if expert_id >= config.model_config.num_experts
        )
        if invalid_replicas:
            raise ValueError(
                f"replicated expert IDs are outside the model range: {invalid_replicas}"
            )
    elif config.moe_replicated_experts:
        raise ValueError("replicated experts require expert_parallel_size greater than one")

    if config.moe_expert_offload:
        if not config.model_config.is_moe:
            raise ValueError("expert offload requires an MoE model")
        if config.cuda_graph_bs != [] or config.cuda_graph_max_bs != 0:
            override("cuda_graph_bs", [])
            override("cuda_graph_max_bs", 0)
            logger.warning_rank0("CUDA graphs are disabled for dynamic expert cache residency.")

    if config.moe_expert_quantization != "none" and not config.model_config.is_moe:
        raise ValueError("expert quantization requires an MoE model")
