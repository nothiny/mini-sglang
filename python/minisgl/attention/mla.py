from __future__ import annotations

import contextlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Tuple

import torch
from minisgl.core import Batch, get_global_ctx
from minisgl.distributed import get_tp_info

from .base import BaseAttnBackend, BaseAttnMetadata

if TYPE_CHECKING:
    from flashinfer.mla import BatchMLAPagedAttentionWrapper  # type: ignore
    from minisgl.models import ModelConfig

try:
    import tvm_ffi
except ImportError:  # pragma: no cover - flashinfer always ships tvm-ffi
    tvm_ffi = None


def _torch_stream_ctx():
    """Keep tvm-ffi launches on the current torch stream (or capturing graph).

    FlashInfer 0.6.17's MLA module launches through tvm-ffi, which maintains
    its own thread-local stream: kernels do not follow ``torch.cuda.stream()``
    and silently escape CUDA graph capture (the graph records nothing and the
    launch races the torch stream). ``use_torch_stream()`` with no argument
    binds the FFI stream to the current torch stream, or to the graph being
    captured when called inside ``torch.cuda.graph``.
    """

    if tvm_ffi is None:  # pragma: no cover
        return contextlib.nullcontext()
    return tvm_ffi.use_torch_stream()


@dataclass
class MLACaptureData:
    """Persistent device buffers backing the CUDA-graph MLA wrappers."""

    qo_indptr: torch.Tensor  # [max_bs + 1]
    kv_indptr: torch.Tensor  # [max_bs + 1]
    kv_len_arr: torch.Tensor  # [max_bs]
    kv_indices: torch.Tensor  # [max_bs * max_seq_len], ragged

    @classmethod
    def create(cls, max_bs: int, max_seq_len: int, device: torch.device) -> MLACaptureData:
        return cls(
            qo_indptr=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device),
            kv_indptr=torch.arange(0, max_bs + 1, dtype=torch.int32, device=device),
            kv_len_arr=torch.ones((max_bs,), dtype=torch.int32, device=device),
            kv_indices=torch.zeros((max_bs * max_seq_len,), dtype=torch.int32, device=device),
        )


@dataclass
class MLAMetadata(BaseAttnMetadata):
    qo_indptr: torch.Tensor
    kv_indptr: torch.Tensor
    kv_indices: torch.Tensor
    kv_len_arr: torch.Tensor
    num_qo_heads: int
    head_dim_ckv: int
    head_dim_kpe: int
    sm_scale: float
    dtype: torch.dtype
    wrapper: "BatchMLAPagedAttentionWrapper"
    initialized: bool = False

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.qo_indptr[1 : 1 + bs] - 1


class MLAttentionBackend(BaseAttnBackend):
    """Paged MLA attention on the absorbed latent cache.

    The layer does the absorption (``q_abs = W_UK^T q_nope``) and the output
    projection (``o = W_UV z``); this backend only stores ``(c_KV, k_pe)`` and
    runs ``BatchMLAPagedAttentionWrapper`` over them.
    """

    def __init__(self, config: ModelConfig) -> None:
        from flashinfer.mla import BatchMLAPagedAttentionWrapper

        self.config = config
        self.kvcache = get_global_ctx().kv_cache
        self.device = self.kvcache.device
        self.num_qo_heads = config.num_qo_heads // get_tp_info().size
        self.head_dim_ckv = config.kv_lora_rank
        self.head_dim_kpe = config.qk_rope_head_dim
        assert self.head_dim_ckv is not None and self.head_dim_kpe is not None
        self.sm_scale = (config.qk_nope_head_dim + config.qk_rope_head_dim) ** -0.5
        workspace = torch.empty(128 * 1024 * 1024, dtype=torch.int8, device=self.device)
        self.wrapper = BatchMLAPagedAttentionWrapper(workspace, backend="fa2")
        self.last_event = torch.cuda.Event()
        self.last_event.record()
        # CUDA graph state: one graph-mode wrapper per captured batch size, all
        # backed by the shared MLACaptureData buffers and int workspace.
        self.capture_bs: List[int] = []
        self.max_graph_bs = 0
        self.graph_wrappers: Dict[int, "BatchMLAPagedAttentionWrapper"] = {}
        self.capture: MLACaptureData | None = None
        # (q_abs, q_pe, z) buffers per captured batch size. Every tensor passed to
        # the tvm-ffi kernel must be allocated outside capture: graph-pool
        # intermediates silently break the kernel recording.
        self._graph_io: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _plan(self, metadata: MLAMetadata) -> None:
        if metadata.initialized:
            return
        # The planner stages host data and launches an async H2D copy; wait before
        # the next plan mutates that staging buffer.
        self.last_event.synchronize()
        metadata.initialized = True
        with _torch_stream_ctx():
            metadata.wrapper.plan(
                metadata.qo_indptr,
                metadata.kv_indptr,
                metadata.kv_indices,
                metadata.kv_len_arr,
                metadata.num_qo_heads,
                metadata.head_dim_ckv,
                metadata.head_dim_kpe,
                1,
                True,
                metadata.sm_scale,
                metadata.dtype,
                metadata.dtype,
            )
        self.last_event.record()

    def forward_mla(
        self,
        q_abs: torch.Tensor,
        q_pe: torch.Tensor,
        c_kv: torch.Tensor,
        k_pe: torch.Tensor,
        layer_id: int,
        batch: Batch,
    ) -> torch.Tensor:
        self.kvcache.store_mla(c_kv, k_pe, batch.out_loc, layer_id)
        metadata = batch.attn_metadata
        assert isinstance(metadata, MLAMetadata)
        self._plan(metadata)
        ckv = self.kvcache.ckv_cache(layer_id).view(-1, 1, self.head_dim_ckv)
        kpe = self.kvcache.kpe_cache(layer_id).view(-1, 1, self.head_dim_kpe)
        if getattr(metadata.wrapper, "_use_cuda_graph", False):
            # Inside a captured graph: route the kernel through persistent
            # buffers. tvm-ffi launches are not recorded when they touch
            # tensors allocated from the capture-time graph pool, so the
            # in-graph q_abs/q_pe are copied into stable buffers and the
            # output lands in a stable z buffer. The copies themselves are
            # ordinary captured kernels.
            q_abs_buf, q_pe_buf, z_buf = self._graph_io[q_abs.shape[0]]
            q_abs_buf.copy_(q_abs)
            q_pe_buf.copy_(q_pe)
            with _torch_stream_ctx():
                metadata.wrapper.run(q_abs_buf, q_pe_buf, ckv, kpe, out=z_buf)
            return z_buf
        with _torch_stream_ctx():
            return metadata.wrapper.run(q_abs, q_pe, ckv, kpe)

    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs
        host = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}
        q_lens = [req.extend_len for req in reqs]
        kv_lens = [req.device_len for req in reqs]
        qo_indptr = torch.tensor([0] + q_lens, **host).cumsum_(0)
        kv_indptr = torch.tensor([0] + kv_lens, **host).cumsum_(0)
        page_table = get_global_ctx().page_table
        kv_indices = torch.cat([page_table[req.table_idx, : req.device_len] for req in reqs])
        batch.attn_metadata = MLAMetadata(
            qo_indptr=qo_indptr.to(self.device, non_blocking=True),
            kv_indptr=kv_indptr.to(self.device, non_blocking=True),
            kv_indices=kv_indices.to(torch.int32),
            kv_len_arr=torch.tensor(kv_lens, **host).to(self.device, non_blocking=True),
            num_qo_heads=self.num_qo_heads,
            head_dim_ckv=self.head_dim_ckv,
            head_dim_kpe=self.head_dim_kpe,
            sm_scale=self.sm_scale,
            dtype=self.kvcache.dtype,
            wrapper=self.wrapper,
        )

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        raise NotImplementedError("MLA attention uses forward_mla")

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        # The capture plumbing below implements the correct recipe (persistent
        # metadata buffers, worst-case-length planning so the baked-in launch
        # grid covers every replay, stable kernel I/O buffers), but the fa2 MLA
        # kernel itself cannot be captured on this stack: its tvm-ffi launcher
        # does not record into the capturing graph, and one attempted capture
        # leaves subsequent launches silently producing zeros. Re-enable after
        # upgrading flashinfer/tvm-ffi and validating with
        # tests/core/test_mla_cuda_graph.py. The engine force-disables MLA CUDA
        # graphs in the meantime.
        raise NotImplementedError(
            "CUDA graph capture for the flashinfer 0.6.17 MLA kernel is not "
            "supported; see docs/mla_design.md"
        )

    def prepare_for_capture(self, batch: Batch) -> None:
        from flashinfer.mla import BatchMLAPagedAttentionWrapper

        bs = batch.size
        assert bs in self.capture_bs and bs not in self.graph_wrappers and self.capture is not None
        capture = self.capture
        wrapper = BatchMLAPagedAttentionWrapper(
            self.wrapper._float_workspace_buffer,
            use_cuda_graph=True,
            qo_indptr=capture.qo_indptr[: bs + 1],
            kv_indptr=capture.kv_indptr[: bs + 1],
            kv_indices=capture.kv_indices,
            kv_len_arr=capture.kv_len_arr[:bs],
            backend="fa2",
        )
        # NOTE: each graph wrapper keeps its own int workspace. Sharing the
        # base wrapper's buffer made replay read stale plan data (the captured
        # launch args and the eager plan writes interleaved).
        self.graph_wrappers[bs] = wrapper
        self._graph_io[bs] = (
            torch.empty(
                bs,
                self.num_qo_heads,
                self.head_dim_ckv,
                dtype=self.kvcache.dtype,
                device=self.device,
            ),
            torch.empty(
                bs,
                self.num_qo_heads,
                self.head_dim_kpe,
                dtype=self.kvcache.dtype,
                device=self.device,
            ),
            torch.empty(
                bs,
                self.num_qo_heads,
                self.head_dim_ckv,
                dtype=self.kvcache.dtype,
                device=self.device,
            ),
        )

        # Plan for the worst case the graph must serve. The fa2 MLA kernel reads
        # per-request lengths and work assignment from device arrays, but the
        # launch grid is baked in at capture time: planning with max_seq_len
        # requests guarantees enough CTAs for every replay, and the extra CTAs
        # simply observe an empty work range at shorter lengths. Planning with
        # the dummy requests' length-1 metadata would under-size the grid and
        # silently drop split-KV work at replay.
        max_len = self.capture_max_seq_len
        device = self.device
        metadata = MLAMetadata(
            qo_indptr=capture.qo_indptr[: bs + 1].clone(),
            kv_indptr=torch.arange(
                0, (bs + 1) * max_len, max_len, dtype=torch.int32, device=device
            ),
            kv_indices=capture.kv_indices,  # content is irrelevant for planning
            kv_len_arr=torch.full((bs,), max_len, dtype=torch.int32, device=device),
            num_qo_heads=self.num_qo_heads,
            head_dim_ckv=self.head_dim_ckv,
            head_dim_kpe=self.head_dim_kpe,
            sm_scale=self.sm_scale,
            dtype=self.kvcache.dtype,
            wrapper=wrapper,
        )
        batch.attn_metadata = metadata
        self._plan(metadata)

    def prepare_for_replay(self, batch: Batch) -> None:
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, MLAMetadata) and not metadata.initialized
        assert self.capture is not None and bs in self.capture_bs
        metadata.wrapper = self.graph_wrappers[bs]
        self._plan(metadata)


__all__ = ["MLAMetadata", "MLAttentionBackend"]
