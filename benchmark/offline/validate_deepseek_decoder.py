"""Validate real dense and MoE decoder layers against transformers sequentially.

The checker keeps only one reference layer and one Mini-SGLang layer resident, so
it avoids loading two complete DeepSeek-V2-Lite models.
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from experiment_utils import collect_environment, write_json_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/home/yzd/models/DeepSeek-V2-Lite")
    parser.add_argument("--layers", default="0,1", help="Dense and/or MoE decoder layer IDs")
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--atol", type=float, default=8e-2)
    parser.add_argument("--rtol", type=float, default=5e-2)
    parser.add_argument("--seed", type=int, default=321)
    parser.add_argument("--output", default="results/deepseek_decoder_layers.json")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")

    import minisgl.core as core
    from minisgl.distributed.info import set_tp_info, try_get_tp_info
    from minisgl.layers.rotary import set_rope_device
    from minisgl.models.config import ModelConfig
    from minisgl.models.deepseek_v2 import DeepseekV2DecoderLayer
    from minisgl.moe.fused import FusedMoe
    from safetensors import safe_open
    from transformers import AutoConfig
    from transformers.models.deepseek_v2.modeling_deepseek_v2 import (
        DeepseekV2DecoderLayer as HFDecoderLayer,
    )
    from transformers.models.deepseek_v2.modeling_deepseek_v2 import (
        DeepseekV2RotaryEmbedding,
    )

    if try_get_tp_info() is None:
        set_tp_info(0, 1)
    model = Path(args.model).expanduser()
    hf_config = AutoConfig.from_pretrained(model, trust_remote_code=False)
    hf_config._attn_implementation = "eager"
    config = ModelConfig.from_hf(hf_config)
    layer_ids = [int(value) for value in args.layers.split(",")]
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    device = torch.device("cuda")
    set_rope_device(device)

    def checkpoint_tensor(key: str) -> torch.Tensor:
        with safe_open(str(model / index[key]), framework="pt", device="cpu") as handle:
            return handle.get_tensor(key).to(device=device, dtype=torch.bfloat16)

    def make_layer(layer_id: int):
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device(device):
                return DeepseekV2DecoderLayer(config, layer_id)
        finally:
            torch.set_default_dtype(previous)

    rows = []
    for layer_id in layer_ids:
        if not 0 <= layer_id < config.num_layers:
            parser.error(f"invalid layer {layer_id}")
        torch.cuda.reset_peak_memory_stats()
        previous = torch.get_default_dtype()
        torch.set_default_dtype(torch.bfloat16)
        try:
            with torch.device(device):
                reference = HFDecoderLayer(hf_config, layer_idx=layer_id).eval()
        finally:
            torch.set_default_dtype(previous)
        ours = make_layer(layer_id)
        prefix = f"model.layers.{layer_id}."
        with torch.no_grad():
            for relative, target in reference.state_dict().items():
                target.copy_(checkpoint_tensor(prefix + relative))
            ours.input_layernorm.weight.copy_(checkpoint_tensor(prefix + "input_layernorm.weight"))
            ours.post_attention_layernorm.weight.copy_(
                checkpoint_tensor(prefix + "post_attention_layernorm.weight")
            )
            for name in ("kv_a_layernorm", "kv_b_proj", "o_proj"):
                getattr(ours.self_attn, name).weight.copy_(
                    checkpoint_tensor(prefix + f"self_attn.{name}.weight")
                )
            ours.self_attn.load_qkv_a_weight(
                checkpoint_tensor(prefix + "self_attn.q_proj.weight"),
                checkpoint_tensor(prefix + "self_attn.kv_a_proj_with_mqa.weight"),
            )
            is_moe = layer_id >= config.first_k_dense_replace and (
                (layer_id - config.first_k_dense_replace) % config.moe_layer_freq == 0
            )
            if not is_moe:
                ours.mlp.gate_up_proj.weight.copy_(
                    torch.cat(
                        [
                            checkpoint_tensor(prefix + "mlp.gate_proj.weight"),
                            checkpoint_tensor(prefix + "mlp.up_proj.weight"),
                        ]
                    )
                )
                ours.mlp.down_proj.weight.copy_(checkpoint_tensor(prefix + "mlp.down_proj.weight"))
            else:
                ours.mlp.gate.weight.copy_(checkpoint_tensor(prefix + "mlp.gate.weight"))
                for expert in range(config.num_experts):
                    ours.mlp.experts.gate_up_proj[expert].copy_(
                        torch.cat(
                            [
                                checkpoint_tensor(
                                    prefix + f"mlp.experts.{expert}.gate_proj.weight"
                                ),
                                checkpoint_tensor(prefix + f"mlp.experts.{expert}.up_proj.weight"),
                            ]
                        )
                    )
                    ours.mlp.experts.down_proj[expert].copy_(
                        checkpoint_tensor(prefix + f"mlp.experts.{expert}.down_proj.weight")
                    )
                assert ours.mlp.shared_experts is not None
                ours.mlp.shared_experts.gate_up_proj.weight.copy_(
                    torch.cat(
                        [
                            checkpoint_tensor(prefix + "mlp.shared_experts.gate_proj.weight"),
                            checkpoint_tensor(prefix + "mlp.shared_experts.up_proj.weight"),
                        ]
                    )
                )
                ours.mlp.shared_experts.down_proj.weight.copy_(
                    checkpoint_tensor(prefix + "mlp.shared_experts.down_proj.weight")
                )

        generator = torch.Generator(device=device).manual_seed(args.seed + layer_id)
        hidden = torch.randn(
            1,
            args.tokens,
            config.hidden_size,
            dtype=torch.bfloat16,
            device=device,
            generator=generator,
        )
        positions = torch.arange(args.tokens, dtype=torch.int32, device=device)
        rotary = DeepseekV2RotaryEmbedding(hf_config).to(device)
        embeddings = rotary(hidden, positions.unsqueeze(0))
        mask = torch.full(
            (1, 1, args.tokens, args.tokens),
            torch.finfo(torch.bfloat16).min,
            device=device,
            dtype=torch.bfloat16,
        ).triu(1)
        core._GLOBAL_CTX = SimpleNamespace(
            batch=SimpleNamespace(positions=positions), attn_backend=None, moe_backend=FusedMoe()
        )
        with torch.no_grad():
            expected = reference(hidden, attention_mask=mask, position_embeddings=embeddings)
            output, residual = ours.forward(hidden.view(args.tokens, config.hidden_size))
            actual = output + residual
        difference = (actual.float() - expected.view_as(actual).float()).abs()
        rows.append(
            {
                "layer": layer_id,
                "kind": "moe" if is_moe else "dense",
                "max_abs_error": difference.max().item(),
                "mean_abs_error": difference.mean().item(),
                "passed": bool(
                    torch.allclose(actual, expected.view_as(actual), atol=args.atol, rtol=args.rtol)
                ),
                "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            }
        )
        core._GLOBAL_CTX = None
        del reference, ours, hidden, expected, actual, output, residual
        gc.collect()
        torch.cuda.empty_cache()

    report = {
        "environment": collect_environment(str(model)),
        "config": vars(args),
        "layers": rows,
        "passed": all(row["passed"] for row in rows),
    }
    write_json_result(args.output, report)
    print("DEEPSEEK_DECODER_VALIDATION=" + json.dumps(report, sort_keys=True))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
