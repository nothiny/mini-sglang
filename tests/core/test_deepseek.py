"""DeepSeek-V2 / mini-deepseek integration tests.

The config test is pure CPU. The end-to-end benchmark lives in
``benchmark/offline/bench_deepseek.py`` because loading the 30 GiB checkpoint
takes minutes.
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

DEEPSEEK_V2_LITE = "/home/yzd/models/DeepSeek-V2-Lite"


@pytest.mark.skipif(
    not os.path.exists(DEEPSEEK_V2_LITE), reason="DeepSeek-V2-Lite is not available"
)
def test_deepseek_v2_lite_config_maps_to_mla_moe() -> None:
    from minisgl.models.config import ModelConfig
    from transformers import AutoConfig

    hf_config = AutoConfig.from_pretrained(DEEPSEEK_V2_LITE, trust_remote_code=False)
    config = ModelConfig.from_hf(hf_config)

    assert config.is_mla
    assert config.is_moe
    assert (config.kv_lora_rank, config.qk_nope_head_dim, config.qk_rope_head_dim) == (512, 128, 64)
    assert config.v_head_dim == 128
    assert (config.num_experts, config.n_shared_experts, config.num_experts_per_tok) == (64, 2, 6)
    assert config.moe_intermediate_size == 1408
    assert config.first_k_dense_replace == 1
    assert config.moe_layer_freq == 1
    assert not config.norm_topk_prob


def test_tiny_deepseek_moe_matches_explicit_routed_and_shared_reference(monkeypatch) -> None:
    """Exercise routing, packed experts and shared experts as one DeepSeek block."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    import minisgl.core as core
    import minisgl.distributed.info as distributed_info
    import torch.nn.functional as F
    from minisgl.distributed import DistributedInfo
    from minisgl.models.config import ModelConfig, RotaryConfig
    from minisgl.models.deepseek_v2 import DeepseekV2MoE
    from minisgl.moe.fused import FusedMoe

    monkeypatch.setattr(distributed_info, "_TP_INFO", DistributedInfo(0, 1))
    backend = FusedMoe()
    monkeypatch.setattr(core, "_GLOBAL_CTX", SimpleNamespace(moe_backend=backend))
    hidden_size, intermediate_size, experts, top_k = 64, 32, 4, 2
    config = ModelConfig(
        num_layers=2,
        num_qo_heads=2,
        num_kv_heads=2,
        head_dim=80,
        hidden_size=hidden_size,
        vocab_size=128,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rotary_config=RotaryConfig(80, 80, 64, 10000.0, None),
        hidden_act="silu",
        tie_word_embeddings=False,
        num_experts=experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=intermediate_size,
        norm_topk_prob=False,
        model_type="deepseek_v2",
        architectures=["DeepseekV2ForCausalLM"],
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=64,
        v_head_dim=16,
        n_shared_experts=1,
        first_k_dense_replace=1,
    )
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("cuda"):
            module = DeepseekV2MoE(config)
    finally:
        torch.set_default_dtype(previous_dtype)

    generator = torch.Generator(device="cuda").manual_seed(7)
    with torch.no_grad():
        for tensor in module.state_dict().values():
            tensor.copy_(
                torch.randn(
                    tensor.shape, dtype=tensor.dtype, device=tensor.device, generator=generator
                )
                * 0.03
            )
    hidden = torch.randn(7, hidden_size, dtype=torch.bfloat16, device="cuda", generator=generator)
    actual = module.forward(hidden)

    logits = F.linear(hidden, module.gate.weight).float()
    probabilities = torch.softmax(logits, dim=-1)
    route_weights, route_ids = torch.topk(probabilities, top_k, dim=-1)
    routed = torch.zeros_like(hidden)
    for token in range(hidden.shape[0]):
        for route in range(top_k):
            expert = int(route_ids[token, route])
            gate_up = F.linear(hidden[token], module.experts.gate_up_proj[expert])
            gate, up = gate_up.chunk(2)
            value = F.linear(F.silu(gate) * up, module.experts.down_proj[expert])
            routed[token] += value * route_weights[token, route].to(value.dtype)
    assert module.shared_experts is not None
    shared_gate_up = F.linear(hidden, module.shared_experts.gate_up_proj.weight)
    shared_gate, shared_up = shared_gate_up.chunk(2, dim=-1)
    shared = F.linear(F.silu(shared_gate) * shared_up, module.shared_experts.down_proj.weight)
    torch.testing.assert_close(actual, routed + shared, atol=3e-2, rtol=3e-2)
