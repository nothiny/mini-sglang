"""End-to-end MLA regression on a synthetic tiny DeepSeek-V2 checkpoint.

Builds a random-weight checkpoint (2 layers, 4 heads, MLA + routed + shared
experts) small enough to keep every expert resident, then checks greedy
generation through the full engine (tokenizer, scheduler, radix cache, MLA
backend, fused MoE). Also pins down that CUDA graphs stay disabled for MLA
until the flashinfer/tvm-ffi capture issue is resolved (see docs/mla_design.md).
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

TINY_CONFIG = {
    "architectures": ["DeepseekV2ForCausalLM"],
    "model_type": "deepseek_v2",
    "torch_dtype": "bfloat16",
    "vocab_size": 512,
    "hidden_size": 128,
    "intermediate_size": 96,
    "moe_intermediate_size": 64,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "q_lora_rank": None,
    "kv_lora_rank": 64,
    "qk_nope_head_dim": 32,
    "qk_rope_head_dim": 64,
    "v_head_dim": 32,
    "n_routed_experts": 4,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "first_k_dense_replace": 1,
    "moe_layer_freq": 1,
    "norm_topk_prob": False,
    "scoring_func": "softmax",
    "topk_method": "greedy",
    "routed_scaling_factor": 1.0,
    "tie_word_embeddings": True,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "max_position_embeddings": 512,
}
TOKENIZER_SOURCE = Path("/home/yzd/models/DeepSeek-V2-Lite")
PROMPTS = [[5, 17, 230, 99, 4], [88, 12, 305, 41, 7], [150, 2, 263, 60, 8]]


def build_tiny_checkpoint(directory: Path, seed: int = 0) -> None:
    """Write a deterministic random-weight DeepSeek-V2-Lite-shaped checkpoint."""

    rng = torch.Generator().manual_seed(seed)
    hidden = TINY_CONFIG["hidden_size"]
    heads = TINY_CONFIG["num_attention_heads"]
    nope, rope, v = (
        TINY_CONFIG["qk_nope_head_dim"],
        TINY_CONFIG["qk_rope_head_dim"],
        TINY_CONFIG["v_head_dim"],
    )
    rank = TINY_CONFIG["kv_lora_rank"]
    dense_i = TINY_CONFIG["intermediate_size"]
    moe_i = TINY_CONFIG["moe_intermediate_size"]
    experts = TINY_CONFIG["n_routed_experts"]
    shared_i = moe_i * TINY_CONFIG["n_shared_experts"]

    def rand(*shape: int, scale: float = 0.04) -> torch.Tensor:
        return (torch.randn(*shape, generator=rng) * scale).to(torch.bfloat16).contiguous()

    state = {"model.embed_tokens.weight": rand(TINY_CONFIG["vocab_size"], hidden)}
    for layer in range(TINY_CONFIG["num_hidden_layers"]):
        prefix = f"model.layers.{layer}"
        is_moe = layer >= TINY_CONFIG["first_k_dense_replace"]
        state[f"{prefix}.input_layernorm.weight"] = torch.ones(hidden).to(torch.bfloat16)
        state[f"{prefix}.post_attention_layernorm.weight"] = torch.ones(hidden).to(torch.bfloat16)
        state[f"{prefix}.self_attn.q_proj.weight"] = rand(heads * (nope + rope), hidden)
        state[f"{prefix}.self_attn.kv_a_proj_with_mqa.weight"] = rand(rank + rope, hidden)
        state[f"{prefix}.self_attn.kv_a_layernorm.weight"] = torch.ones(rank).to(torch.bfloat16)
        state[f"{prefix}.self_attn.kv_b_proj.weight"] = rand(heads * (nope + v), rank)
        state[f"{prefix}.self_attn.o_proj.weight"] = rand(hidden, heads * v)
        if is_moe:
            state[f"{prefix}.mlp.gate.weight"] = rand(experts, hidden)
            for expert in range(experts):
                state[f"{prefix}.mlp.experts.{expert}.gate_proj.weight"] = rand(moe_i, hidden)
                state[f"{prefix}.mlp.experts.{expert}.up_proj.weight"] = rand(moe_i, hidden)
                state[f"{prefix}.mlp.experts.{expert}.down_proj.weight"] = rand(hidden, moe_i)
            state[f"{prefix}.mlp.shared_experts.gate_proj.weight"] = rand(shared_i, hidden)
            state[f"{prefix}.mlp.shared_experts.up_proj.weight"] = rand(shared_i, hidden)
            state[f"{prefix}.mlp.shared_experts.down_proj.weight"] = rand(hidden, shared_i)
        else:
            state[f"{prefix}.mlp.gate_proj.weight"] = rand(dense_i, hidden)
            state[f"{prefix}.mlp.up_proj.weight"] = rand(dense_i, hidden)
            state[f"{prefix}.mlp.down_proj.weight"] = rand(hidden, dense_i)
    state["model.norm.weight"] = torch.ones(hidden).to(torch.bfloat16)

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(TINY_CONFIG))
    save_file(state, str(directory / "model.safetensors"))
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        source = TOKENIZER_SOURCE / name
        if source.exists() and not (directory / name).exists():
            (directory / name).write_bytes(source.read_bytes())


def run_engine(model_dir: str, cuda_graph_bs: list, max_tokens: int) -> dict:
    """Run one engine in a subprocess (the engine owns process-global state)."""

    script = (
        "import json, torch\n"
        "from minisgl.core import SamplingParams\n"
        "from minisgl.llm import LLM\n"
        f"llm = LLM({model_dir!r}, attention_backend='fi', max_seq_len_override=256,\n"
        "          max_extend_tokens=256, max_running_req=4,\n"
        f"          cuda_graph_bs={cuda_graph_bs}, memory_ratio=0.5,\n"
        "          dtype=torch.bfloat16)\n"
        f"prompts = {PROMPTS!r}\n"
        "sampling = SamplingParams(temperature=0, max_tokens=%d, ignore_eos=True)\n"
        "outputs = llm.generate(prompts, sampling)\n"
        "graphs_disabled = (llm.engine.graph_runner.max_graph_bs == 0)\n"
        "print('RESULT=' + json.dumps({'tokens': [o['token_ids'] for o in outputs],\n"
        "                               'graphs_disabled': graphs_disabled}))\n"
        "llm.shutdown()\n"
    ) % max_tokens
    completed = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=str(Path(__file__).resolve().parents[2]),
    )
    if completed.returncode != 0:
        raise AssertionError(f"engine subprocess failed:\n{completed.stderr[-2000:]}")
    result_line = next(line for line in completed.stdout.splitlines() if line.startswith("RESULT="))
    return json.loads(result_line[len("RESULT=") :])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.skipif(not TOKENIZER_SOURCE.exists(), reason="tokenizer source is not available")
def test_tiny_deepseek_e2e_greedy_is_deterministic(tmp_path) -> None:
    model_dir = tmp_path / "tiny-deepseek"
    build_tiny_checkpoint(model_dir, seed=7)

    first = run_engine(str(model_dir), cuda_graph_bs=[], max_tokens=24)
    second = run_engine(str(model_dir), cuda_graph_bs=[], max_tokens=24)
    assert first["tokens"] == second["tokens"], "greedy decode must be reproducible"
    assert all(len(tokens) == 24 for tokens in first["tokens"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.skipif(not TOKENIZER_SOURCE.exists(), reason="tokenizer source is not available")
def test_engine_disables_cuda_graphs_for_mla(tmp_path) -> None:
    """Requesting graphs must not corrupt MLA decode; they are force-disabled."""

    model_dir = tmp_path / "tiny-deepseek"
    build_tiny_checkpoint(model_dir, seed=7)

    eager = run_engine(str(model_dir), cuda_graph_bs=[], max_tokens=24)
    requested = run_engine(str(model_dir), cuda_graph_bs=[1, 2, 4], max_tokens=24)
    assert requested["graphs_disabled"], "engine must disable CUDA graphs for MLA"
    assert eager["tokens"] == requested["tokens"]
