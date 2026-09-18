from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from typing import List, Tuple

import torch
from minisgl.distributed import DistributedInfo
from minisgl.moe.expert_eviction import SUPPORTED_EXPERT_EVICTION_POLICIES
from minisgl.scheduler import SchedulerConfig
from minisgl.utils import init_logger


@dataclass(frozen=True)
class ServerArgs(SchedulerConfig):
    server_host: str = "127.0.0.1"
    server_port: int = 1919
    num_tokenizer: int = 0
    silent_output: bool = False

    @property
    def share_tokenizer(self) -> bool:
        return self.num_tokenizer == 0

    @property
    def zmq_frontend_addr(self) -> str:
        return "ipc:///tmp/minisgl_3" + self._unique_suffix

    @property
    def zmq_tokenizer_addr(self) -> str:
        if self.share_tokenizer:
            return self.zmq_detokenizer_addr
        result = "ipc:///tmp/minisgl_4" + self._unique_suffix
        assert result != self.zmq_detokenizer_addr
        return result

    @property
    def tokenizer_create_addr(self) -> bool:
        return self.share_tokenizer

    @property
    def backend_create_detokenizer_link(self) -> bool:
        return not self.share_tokenizer

    @property
    def frontend_create_tokenizer_link(self) -> bool:
        return not self.share_tokenizer

    @property
    def distributed_addr(self) -> str:
        return f"tcp://127.0.0.1:{self.server_port + 1}"


def parse_args(args: List[str], run_shell: bool = False) -> Tuple[ServerArgs, bool]:
    """
    Parse command line arguments and return an EngineConfig.

    Args:
        args: Command line arguments (e.g., sys.argv[1:])

    Returns:
        EngineConfig instance with parsed arguments
    """
    from minisgl.attention import validate_attn_backend
    from minisgl.kvcache import SUPPORTED_CACHE_MANAGER, SUPPORTED_EVICTION_POLICIES
    from minisgl.moe import SUPPORTED_MOE_BACKENDS

    parser = argparse.ArgumentParser(description="MiniSGL Server Arguments")

    parser.add_argument(
        "--model-path",
        "--model",
        type=str,
        required=True,
        help="The path of the model weights. This can be a local folder or a Hugging Face repo ID.",
    )

    parser.add_argument(
        "--dtype",
        type=str,
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Data type for model weights and activations. 'auto' will use FP16 for FP32/FP16 models and BF16 for BF16 models.",
    )

    parser.add_argument(
        "--tensor-parallel-size",
        "--tp-size",
        type=int,
        default=1,
        help="The tensor parallelism size.",
    )

    parser.add_argument(
        "--max-running-requests",
        type=int,
        dest="max_running_req",
        default=ServerArgs.max_running_req,
        help="The maximum number of running requests.",
    )

    parser.add_argument(
        "--max-seq-len-override",
        type=int,
        default=ServerArgs.max_seq_len_override,
        help="The maximum sequence length override.",
    )

    parser.add_argument(
        "--memory-ratio",
        type=float,
        default=ServerArgs.memory_ratio,
        help="The fraction of GPU memory to use for KV cache.",
    )

    assert ServerArgs.use_dummy_weight == False
    parser.add_argument(
        "--dummy-weight",
        action="store_true",
        dest="use_dummy_weight",
        help="Use dummy weights for testing.",
    )

    assert ServerArgs.use_pynccl == True
    parser.add_argument(
        "--disable-pynccl",
        action="store_false",
        dest="use_pynccl",
        help="Disable PyNCCL for tensor parallelism.",
    )

    parser.add_argument(
        "--host",
        type=str,
        dest="server_host",
        default=ServerArgs.server_host,
        help="The host address for the server.",
    )

    parser.add_argument(
        "--port",
        type=int,
        dest="server_port",
        default=ServerArgs.server_port,
        help="The port number for the server to listen on.",
    )

    parser.add_argument(
        "--cuda-graph-max-bs",
        "--graph",
        type=int,
        default=ServerArgs.cuda_graph_max_bs,
        help="The maximum batch size for CUDA graph capture. None means auto-tuning based on the GPU memory.",
    )

    parser.add_argument(
        "--num-tokenizer",
        "--tokenizer-count",
        type=int,
        default=ServerArgs.num_tokenizer,
        help="The number of tokenizer processes to launch. 0 means the tokenizer is shared with the detokenizer.",
    )

    parser.add_argument(
        "--max-prefill-length",
        "--max-extend-length",
        type=int,
        dest="max_extend_tokens",
        default=ServerArgs.max_extend_tokens,
        help="Chunk Prefill maximum chunk size in tokens.",
    )

    parser.add_argument(
        "--num-pages",
        dest="num_page_override",
        type=int,
        default=ServerArgs.num_page_override,
        help="Set the maximum number of pages for KVCache.",
    )

    parser.add_argument(
        "--page-size",
        type=int,
        default=ServerArgs.page_size,
        help="Set the page size for system management.",
    )

    parser.add_argument(
        "--attention-backend",
        "--attn",
        type=validate_attn_backend,
        default=ServerArgs.attention_backend,
        help="The attention backend to use. If two backends are specified,"
        " the first one is used for prefill and the second one for decode.",
    )

    parser.add_argument(
        "--model-source",
        type=str,
        default="huggingface",
        choices=["huggingface", "modelscope"],
        help="The source to download model from. Either 'huggingface' or 'modelscope'.",
    )

    parser.add_argument(
        "--cache-type",
        "--cache",
        type=str,
        default=ServerArgs.cache_type,
        choices=SUPPORTED_CACHE_MANAGER.supported_names(),
        help="The KV cache management strategy.",
    )

    parser.add_argument(
        "--cache-eviction-policy",
        type=str,
        default=ServerArgs.cache_eviction_policy,
        choices=SUPPORTED_EVICTION_POLICIES.supported_names(),
        help="The victim-selection policy used by the Radix prefix cache.",
    )

    parser.add_argument(
        "--eviction-k",
        type=int,
        default=ServerArgs.eviction_k,
        help="Number of recent accesses retained by the lru-k policy.",
    )

    parser.add_argument(
        "--eviction-half-life",
        type=float,
        default=ServerArgs.eviction_half_life,
        help="Frequency/recency half-life in seconds for decay and cost-aware policies.",
    )

    parser.add_argument(
        "--eviction-ghost-capacity",
        type=int,
        default=ServerArgs.eviction_ghost_capacity,
        help="Maximum number of evicted prefix fingerprints retained for feedback.",
    )

    def parse_adaptive_experts(value: str) -> Tuple[str, ...]:
        experts = tuple(name.strip() for name in value.split(",") if name.strip())
        if not experts:
            raise argparse.ArgumentTypeError("adaptive experts cannot be empty")
        SUPPORTED_EVICTION_POLICIES.assert_supported(experts)
        if "adaptive" in experts:
            raise argparse.ArgumentTypeError("adaptive cannot contain itself as an expert")
        if len(set(experts)) != len(experts):
            raise argparse.ArgumentTypeError("adaptive expert names must be unique")
        return experts

    parser.add_argument(
        "--adaptive-experts",
        type=parse_adaptive_experts,
        default=ServerArgs.adaptive_experts,
        help="Comma-separated experts used by the adaptive policy.",
    )

    parser.add_argument(
        "--adaptive-learning-rate",
        type=float,
        default=ServerArgs.adaptive_learning_rate,
        help="Regret-learning rate used by the adaptive policy.",
    )

    parser.add_argument(
        "--adaptive-seed",
        type=int,
        default=ServerArgs.adaptive_seed,
        help="Random seed for reproducible adaptive expert selection.",
    )

    parser.add_argument(
        "--enable-hicache",
        action="store_true",
        help="Enable hierarchical KV caching in pinned RAM and optional local storage.",
    )
    parser.add_argument(
        "--hicache-size-gb",
        "--hicache-host-size-gb",
        type=float,
        default=ServerArgs.hicache_size_gb,
        help="Pinned-RAM L2 capacity in GiB. Overrides --hicache-ratio.",
    )
    parser.add_argument(
        "--hicache-ratio",
        type=float,
        default=ServerArgs.hicache_ratio,
        help="Pinned-RAM L2 capacity relative to the GPU KV page count.",
    )
    parser.add_argument(
        "--hicache-storage-size-gb",
        type=float,
        default=ServerArgs.hicache_storage_size_gb,
        help="File-backed L3 capacity in GiB. Overrides --hicache-storage-ratio.",
    )
    parser.add_argument(
        "--hicache-storage-ratio",
        type=float,
        default=ServerArgs.hicache_storage_ratio,
        help="File-backed L3 capacity relative to the GPU KV page count.",
    )
    parser.add_argument(
        "--hicache-storage-path",
        type=str,
        default=ServerArgs.hicache_storage_path,
        help="L3 data-file path. A temporary process-scoped file is used when omitted.",
    )
    parser.add_argument(
        "--hicache-io-workers",
        type=int,
        default=ServerArgs.hicache_io_workers,
        help="Number of asynchronous L3 pread/pwrite workers.",
    )
    parser.add_argument(
        "--hicache-staging-pages",
        type=int,
        default=ServerArgs.hicache_staging_pages,
        help="Pinned pages reserved for chunked GPU/storage transfers.",
    )
    parser.add_argument(
        "--disable-hicache-storage-promotion",
        action="store_false",
        dest="hicache_promote_storage",
        help="Restore L3 hits directly without retaining a promoted L2 copy.",
    )
    parser.add_argument(
        "--hicache-policy",
        choices=["cost", "always"],
        default=ServerArgs.hicache_policy,
        help="Choose restores with the online cost model or always use the longest hit.",
    )
    parser.add_argument(
        "--hicache-recompute-us-per-token",
        type=float,
        default=ServerArgs.hicache_recompute_us_per_token,
        help="Initial prefill recomputation prior; updated online from observed batches.",
    )
    parser.add_argument(
        "--hicache-host-bandwidth-gib-s",
        type=float,
        default=ServerArgs.hicache_host_bandwidth_gib_s,
        help="Initial bidirectional GPU/host bandwidth estimate in GiB/s.",
    )
    parser.add_argument(
        "--hicache-storage-bandwidth-gib-s",
        type=float,
        default=ServerArgs.hicache_storage_bandwidth_gib_s,
        help="Initial local-storage bandwidth estimate in GiB/s.",
    )
    parser.add_argument(
        "--hicache-cost-margin",
        type=float,
        default=ServerArgs.hicache_cost_margin,
        help="Required recompute/transfer advantage before cost-based admission.",
    )
    parser.add_argument(
        "--disable-hicache-prefetch",
        action="store_false",
        dest="hicache_prefetch",
        help="Disable lower-tier restore overlap with in-flight decode batches.",
    )
    parser.add_argument(
        "--hicache-transfer-backend",
        choices=["auto", "triton", "torch"],
        default=ServerArgs.hicache_transfer_backend,
        help="GPU page packing backend; auto tunes gather and scatter independently.",
    )

    parser.add_argument(
        "--moe-backend",
        default=ServerArgs.moe_backend,
        choices=["auto"] + SUPPORTED_MOE_BACKENDS.supported_names(),
        help="The MoE backend to use.",
    )

    parser.add_argument(
        "--disable-moe-workspace-cache",
        action="store_false",
        dest="moe_enable_workspace_cache",
        help="Allocate temporary MoE tensors on every forward instead of reusing workspaces.",
    )

    parser.add_argument(
        "--moe-small-m-threshold",
        type=int,
        default=ServerArgs.moe_small_m_threshold,
        help="Use the decode-oriented direct expert kernel up to this token count.",
    )

    parser.add_argument(
        "--moe-autotune",
        action="store_true",
        help="Profile MoE kernel paths and grouped configs once per shape and token bucket.",
    )

    parser.add_argument(
        "--expert-parallel-size",
        type=int,
        default=ServerArgs.expert_parallel_size,
        help="Shard experts across this many ranks; currently 1 or TP size.",
    )

    parser.add_argument(
        "--disable-moe-communication-overlap",
        action="store_false",
        dest="moe_expert_parallel_overlap",
        help="Wait for expert All-to-All before computing rank-local routes.",
    )

    parser.add_argument(
        "--moe-expert-parallel-dispatch",
        choices=("dynamic", "static"),
        default=ServerArgs.moe_expert_parallel_dispatch,
        help="Use compact dynamic EP messages or fixed device-side route buckets.",
    )

    parser.add_argument(
        "--moe-expert-placement",
        choices=("contiguous", "round-robin"),
        default=ServerArgs.moe_expert_placement,
        help="Map global experts to EP ranks contiguously or round-robin.",
    )

    def parse_replicated_experts(value: str) -> Tuple[int, ...]:
        try:
            expert_ids = tuple(int(item.strip()) for item in value.split(",") if item.strip())
        except ValueError as exc:
            raise argparse.ArgumentTypeError("replicated expert IDs must be integers") from exc
        if any(expert_id < 0 for expert_id in expert_ids):
            raise argparse.ArgumentTypeError("replicated expert IDs must be non-negative")
        if len(set(expert_ids)) != len(expert_ids):
            raise argparse.ArgumentTypeError("replicated expert IDs must be unique")
        return expert_ids

    parser.add_argument(
        "--moe-replicated-experts",
        type=parse_replicated_experts,
        default=ServerArgs.moe_replicated_experts,
        help="Comma-separated hot expert IDs replicated on every EP rank.",
    )

    parser.add_argument(
        "--moe-expert-quantization",
        choices=("none", "int8", "fp8"),
        default=ServerArgs.moe_expert_quantization,
        help="Weight-only quantization used for MoE experts.",
    )

    parser.add_argument(
        "--moe-expert-offload",
        action="store_true",
        help="Keep expert weights on CPU and load routed experts into a GPU LRU cache.",
    )

    parser.add_argument(
        "--moe-expert-cache-size",
        type=int,
        default=ServerArgs.moe_expert_cache_size,
        help="Number of experts retained per layer when CPU expert offload is enabled.",
    )

    parser.add_argument(
        "--moe-expert-cache-eviction-policy",
        type=str,
        choices=SUPPORTED_EXPERT_EVICTION_POLICIES,
        default=ServerArgs.moe_expert_cache_eviction_policy,
        help=(
            "Victim selection for the per-layer GPU expert cache. 'lru' preserves the "
            "original behavior; 'lfu', 'frequency-decay' and 'lru-k' keep repeatedly "
            "routed experts resident across cyclic route drift."
        ),
    )

    parser.add_argument(
        "--disable-moe-expert-offload-overlap",
        action="store_false",
        dest="moe_expert_offload_overlap",
        help="Wait for an offload wave before computing instead of overlapping H2D and experts.",
    )

    parser.add_argument(
        "--moe-expert-offload-wave-size",
        type=int,
        default=ServerArgs.moe_expert_offload_wave_size,
        help="Number of newly loaded experts grouped per overlapped compute micro-wave.",
    )

    parser.add_argument(
        "--shell-mode",
        action="store_true",
        help="Run the server in shell mode.",
    )

    # Parse arguments
    kwargs = parser.parse_args(args).__dict__.copy()

    # resolve some arguments
    run_shell |= kwargs.pop("shell_mode")
    if run_shell:
        kwargs["cuda_graph_max_bs"] = 1
        kwargs["max_running_req"] = 1
        kwargs["silent_output"] = True

    if kwargs["model_path"].startswith("~"):
        kwargs["model_path"] = os.path.expanduser(kwargs["model_path"])

    if kwargs["model_source"] == "modelscope":
        model_path = kwargs["model_path"]
        if not os.path.isdir(model_path):
            from modelscope import snapshot_download

            ignore_patterns = []
            if kwargs["use_dummy_weight"]:
                ignore_patterns = ["*.bin", "*.safetensors", "*.pt", "*.ckpt"]
            model_path = snapshot_download(model_path, ignore_patterns=ignore_patterns)
            kwargs["model_path"] = model_path
    del kwargs["model_source"]

    if (dtype_str := kwargs["dtype"]) == "auto":
        from minisgl.utils import cached_load_hf_config

        dtype_str = cached_load_hf_config(kwargs["model_path"]).dtype

    DTYPE_MAP = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    kwargs["dtype"] = DTYPE_MAP[dtype_str] if isinstance(dtype_str, str) else dtype_str
    kwargs["tp_info"] = DistributedInfo(0, kwargs["tensor_parallel_size"])
    del kwargs["tensor_parallel_size"]

    result = ServerArgs(**kwargs)
    try:
        result.eviction_policy_config
        result.moe_backend_config
    except ValueError as error:
        parser.error(str(error))
    logger = init_logger(__name__)
    logger.info(f"Parsed arguments:\n{result}")
    return result, run_shell
