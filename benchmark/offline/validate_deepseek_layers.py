"""Compare every DeepSeek-V2-Lite MLA layer with transformers, one layer at a time.

Only the attention projections are loaded, so this is suitable for a 12 GiB GPU
and does not require two complete model replicas.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from experiment_utils import collect_environment, write_json_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/home/yzd/models/DeepSeek-V2-Lite")
    parser.add_argument("--layers", default="all", help="Layer IDs, e.g. 0,3,26")
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--atol", type=float, default=3e-2)
    parser.add_argument("--rtol", type=float, default=3e-2)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output", default="results/deepseek_layers.json")
    args = parser.parse_args()
    if args.tokens < 2:
        parser.error("--tokens must be at least 2")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")

    from minisgl.distributed.info import set_tp_info, try_get_tp_info
    from minisgl.layers.mla import MLAttention
    from minisgl.layers.rotary import set_rope_device
    from minisgl.models.config import ModelConfig

    if try_get_tp_info() is None:
        set_tp_info(0, 1)
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.deepseek_v2.modeling_deepseek_v2 import (
        DeepseekV2Attention,
        DeepseekV2RotaryEmbedding,
    )

    model = Path(args.model).expanduser()
    hf_config = AutoConfig.from_pretrained(model, trust_remote_code=False)
    hf_config._attn_implementation = "eager"
    config = ModelConfig.from_hf(hf_config)
    selected = (
        list(range(config.num_layers))
        if args.layers == "all"
        else [int(value) for value in args.layers.split(",")]
    )
    if any(layer < 0 or layer >= config.num_layers for layer in selected):
        parser.error("layer ID is outside the model")

    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    names = ("q_proj", "kv_a_proj_with_mqa", "kv_a_layernorm", "kv_b_proj", "o_proj")
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(args.seed)
    hidden = torch.randn(
        args.tokens, config.hidden_size, dtype=torch.bfloat16, device=device, generator=generator
    )
    positions = torch.arange(args.tokens, dtype=torch.int32, device=device)
    batch = hidden.unsqueeze(0)
    rotary = DeepseekV2RotaryEmbedding(hf_config).to(device)
    position_embeddings = rotary(batch, positions.unsqueeze(0))
    mask = torch.full(
        (1, 1, args.tokens, args.tokens),
        torch.finfo(torch.bfloat16).min,
        device=device,
        dtype=torch.bfloat16,
    ).triu(1)
    set_rope_device(device)
    rows = []
    for layer_id in selected:
        tensors = {}
        for name in names:
            key = f"model.layers.{layer_id}.self_attn.{name}.weight"
            with safe_open(str(model / index[key]), framework="pt", device="cpu") as handle:
                tensors[name] = handle.get_tensor(key).to(device=device, dtype=torch.bfloat16)
        hf_attn = (
            DeepseekV2Attention(hf_config, layer_idx=layer_id).to(device).to(torch.bfloat16).eval()
        )
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device(device):
                ours = MLAttention(config, layer_id=layer_id)
        finally:
            torch.set_default_dtype(previous)
        with torch.no_grad():
            for name in names:
                getattr(hf_attn, name).weight.copy_(tensors[name])
            ours.load_qkv_a_weight(tensors["q_proj"], tensors["kv_a_proj_with_mqa"])
            for name in ("kv_a_layernorm", "kv_b_proj", "o_proj"):
                getattr(ours, name).weight.copy_(tensors[name])
            expected, _ = hf_attn(
                batch, attention_mask=mask, position_embeddings=position_embeddings
            )
            actual = ours.forward(hidden, positions, causal=True)
        difference = (actual.float() - expected.view(args.tokens, config.hidden_size).float()).abs()
        rows.append(
            {
                "layer": layer_id,
                "max_abs_error": difference.max().item(),
                "mean_abs_error": difference.mean().item(),
                "passed": bool(
                    torch.allclose(
                        actual,
                        expected.view(args.tokens, config.hidden_size),
                        atol=args.atol,
                        rtol=args.rtol,
                    )
                ),
                "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            }
        )
        del tensors, hf_attn, ours, actual, expected
        gc.collect()
        torch.cuda.empty_cache()

    report = {
        "environment": collect_environment(str(model)),
        "config": vars(args),
        "layers": rows,
        "passed": all(row["passed"] for row in rows),
    }
    write_json_result(args.output, report)
    print("DEEPSEEK_LAYER_VALIDATION=" + json.dumps(report, sort_keys=True))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
