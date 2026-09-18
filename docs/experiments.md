# Reproducible experiments

Every reported run should retain the environment, raw per-request samples, and the exact command.
Do not compare results produced from a dirty tree without recording the diff separately.

## Environment manifest

```bash
python benchmark/offline/collect_environment.py \
  --model /home/yzd/models/DeepSeek-V2-Lite \
  --output results/environment.json
```

The manifest records the commit and dirty state, command, package/CUDA versions, GPU, CPU,
RAM/swap, filesystem, and a hash of model configuration/index metadata.

## DeepSeek validation

Validate all real MLA layers without loading two full models:

```bash
python benchmark/offline/validate_deepseek_layers.py --layers all \
  --output results/deepseek_attention_layers.json
```

Validate a real dense layer and a real MoE/shared-expert decoder layer:

```bash
python benchmark/offline/validate_deepseek_decoder.py --layers 0,1 \
  --output results/deepseek_decoder_layers.json
```

The decoder validator loads one layer at a time. It reports maximum/mean absolute error and fails
when the configured tolerance is exceeded.

## DeepSeek staged benchmark

```bash
python benchmark/offline/bench_deepseek.py \
  --model /home/yzd/models/DeepSeek-V2-Lite \
  --expert-offload --expert-cache-size 8 --repeats 3 \
  --output results/deepseek.json
```

The phases are intentionally distinct:

- `first_use`: may include JIT and cold expert transfers;
- `expert_warm_novel_prefix`: a unique first token prevents prefix-KV reuse;
- `same_prefix_repeat`: immediately repeats that request and permits KV reuse.

Reported TTFT is engine-observed host delivery, not HTTP/network TTFT. Each raw row contains token
intervals, expert hit/miss/H2D deltas, and GPU/process memory peaks. The JSON is updated after each
request so an interrupted expensive run still leaves partial data with `completed=false`.
