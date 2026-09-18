"""Sequential engine benchmark separating first-use, novel-prefix and KV-warm requests.

Timing is engine-observed, not HTTP TTFT. Novel prefixes retain whatever experts
previous requests populated; they do not imply every subsequently routed expert hits.
"""

from __future__ import annotations

import argparse
import json
import time

import torch
from experiment_utils import (
    collect_environment,
    percentile,
    process_peak_rss_bytes,
    write_json_result,
)
from minisgl.core import SamplingParams
from minisgl.llm import LLM
from minisgl.moe.expert_eviction import SUPPORTED_EXPERT_EVICTION_POLICIES


class TimedLLM(LLM):
    def offline_send_result(self, reply):
        now = time.perf_counter()
        for msg in reply:
            self.token_times.setdefault(msg.uid, []).append(now)
        super().offline_send_result(reply)

    def generate(self, prompts, sampling_params):
        self.token_times = {}
        return super().generate(prompts, sampling_params)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/home/yzd/models/DeepSeek-V2-Lite")
    parser.add_argument("--attention-backend", default="fi")
    parser.add_argument("--expert-offload", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--expert-cache-size", type=int, default=8)
    parser.add_argument(
        "--expert-cache-eviction-policy",
        type=str,
        choices=SUPPORTED_EXPERT_EVICTION_POLICIES,
        default="lru",
        help="Victim selection for the per-layer GPU expert cache.",
    )
    parser.add_argument("--expert-quantization", choices=("none", "fp8", "int8"), default="none")
    parser.add_argument("--max-seq-len", type=int, default=256)
    parser.add_argument("--prompt-tokens", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--memory-ratio", type=float, default=0.8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="results/deepseek.json")
    args = parser.parse_args()
    if min(args.prompt_tokens, args.max_tokens, args.repeats) < 1 or args.warmup < 0:
        parser.error("token counts/repeats must be positive and warmup nonnegative")
    if args.prompt_tokens + args.max_tokens > args.max_seq_len:
        parser.error("prompt + output must fit max-seq-len")
    return args


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    kwargs = {
        "attention_backend": args.attention_backend,
        "max_seq_len_override": args.max_seq_len,
        "max_extend_tokens": args.max_seq_len,
        "max_running_req": 1,
        "cuda_graph_bs": [],
        "memory_ratio": args.memory_ratio,
        "moe_expert_offload": args.expert_offload,
        "moe_expert_cache_size": args.expert_cache_size,
        "moe_expert_cache_eviction_policy": args.expert_cache_eviction_policy,
        "moe_expert_quantization": args.expert_quantization,
    }
    started = time.perf_counter()
    llm = TimedLLM(args.model, **kwargs)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - started
    # Collect after engine init: querying CUDA device properties would initialize
    # the CUDA context, which the engine asserts it owns.
    environment = collect_environment(args.model)
    rows = []
    report = {
        "environment": environment,
        "config": vars(args),
        "load_seconds": load_seconds,
        "timing": "engine host delivery; CUDA synchronized at request boundaries",
        "first_use_includes_jit": True,
        "requests": rows,
        "completed": False,
    }
    try:
        vocab = (
            llm.engine.config.model_config.vocab_size
            if hasattr(llm.engine, "config")
            else len(llm.tokenizer)
        )
        count = 1 + args.warmup + args.repeats
        if count >= vocab:
            raise ValueError("too many distinct prefixes for vocabulary")
        generator = torch.Generator().manual_seed(args.seed)
        prompts = torch.randint(0, vocab, (count, args.prompt_tokens), generator=generator).tolist()
        # Different first tokens guarantee no prefix reuse, including between warmups.
        for index, prompt in enumerate(prompts):
            prompt[0] = index + 1
        sampling = SamplingParams(temperature=0, max_tokens=args.max_tokens, ignore_eos=True)
        backend = getattr(llm.engine, "moe_backend", None)

        def counters():
            return backend.expert_cache_stats() if hasattr(backend, "expert_cache_stats") else {}

        def run(phase, prompt):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = counters()
            start = time.perf_counter()
            output = llm.generate([prompt], sampling)[0]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            stamps = llm.token_times.get(0, [])
            after = counters()
            row = {
                "phase": phase,
                "input_ids": prompt,
                "output_ids": output["token_ids"],
                "total_seconds": elapsed,
                "engine_ttft_seconds": stamps[0] - start if stamps else None,
                "decode_intervals_seconds": [b - a for a, b in zip(stamps, stamps[1:])],
                "total_generated_tokens_per_second": len(output["token_ids"]) / elapsed,
                "expert_counters_delta": {
                    key: value - before.get(key, 0) for key, value in after.items()
                },
                "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "process_peak_rss_bytes": process_peak_rss_bytes(),
            }
            rows.append(row)
            write_json_result(args.output, report)

        run("first_use", prompts[0])
        for prompt in prompts[1 : 1 + args.warmup]:
            run("warmup_novel_prefix", prompt)
        for prompt in prompts[1 + args.warmup :]:
            run("expert_warm_novel_prefix", prompt)
            run("same_prefix_repeat", prompt)
        report["summary"] = {
            phase: {
                "samples": len(group),
                "median_total_seconds": percentile([row["total_seconds"] for row in group], 0.5),
            }
            for phase in ("first_use", "expert_warm_novel_prefix", "same_prefix_repeat")
            if (group := [row for row in rows if row["phase"] == phase])
        }
        report["completed"] = True
    finally:
        write_json_result(args.output, report)
        llm.shutdown()
    print("DEEPSEEK_BENCHMARK_RESULT=" + json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
