# Inkling-2-Small on TPU v7x

[thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) (594B parameters, 17B active, NVFP4 checkpoint) served with [sglang-torchtpu](https://github.com/sgl-project/sglang-torchtpu). All TPU numbers are from our own runs in December 2026.

**Read this first.** The runs used the `lmsysorg/sglang:inkling-2-mini-tpu` image plus a set of kernel patches that are not in this repo. On the stock image the same 4-chip host does 283 tok/s/chip at concurrency 64 and cannot start at concurrency 128, and the 8-chip and prefill/decode configs do not start at all.

## Benchmarks

### One host, 4 chips

| Workload (input / output tokens) | Concurrency | Decode tok/s/chip | Decode tok/s/user | End-to-end tok/s/chip |
| --- | --- | --- | --- | --- |
| 8K / 1K | 64 | 867 | 54 | 381 |
| 8K / 1K | 128 | 980 | 31 | 378 |
| 1K / 1K | 128 | 1,027 | 32 | 776 |
| Real prompts, 1.4K / 1K | 64 | 694 | 43 | not measured |
| Real prompts, 1.4K / 1K | 128 | 893 | 28 | 604 |

- "Decode" is steady state after prefill. "End-to-end" includes prefill. Per-user is decode throughput divided by concurrency.
- The 8K/1K and 1K/1K rows use random-token prompts with speculative acceptance pinned at 3.5 tokens per step. The real-prompt rows use whatever the draft model actually accepts.
- A single request runs at 233 tok/s. Time to first token is 124 ms for a 1K prompt and 400 ms for an 8K prompt.
- GSM8K, 100 questions, temperature 0: 99 to 100 correct.

![Decode throughput by concurrency, and where decode time goes](assets/decode_scaling_tpu7x.svg)

### Multi-turn agent traffic, 8 chips

Two 4-chip replicas behind an llm-d router, replaying the InferenceX AgentX 256k traces for 900 s per run. Each cell is "KV cache in HBM only / with host-DRAM cache added".

| Concurrency | Total tok/s/chip | Output tok/s/chip | TTFT p90 | Prefix cache hit |
| --- | --- | --- | --- | --- |
| 16 | 8,474 / 8,328 | 68 / 67 | 1.6 s / 1.5 s | 91% / 92% |
| 32 | 13,263 / 13,683 | 100 / 106 | 2.0 s / 2.0 s | 89% / 91% |
| 48 | 13,406 / 16,238 | 101 / 125 | 6.1 s / 2.9 s | 55% / 90% |
| 64 | 9,293 / 14,721 | 64 / 115 | 30.7 s / 5.5 s | 35% / 53% |

The host cache makes no real difference until the working set outgrows HBM, which happens between 32 and 48 sessions. Past that point the HBM-only setup starts evicting prefixes and recomputing them.

GSM8K through the router: 96 to 97 correct out of 100.

![AgentX throughput and TTFT, with and without the host cache](assets/agentx_hicache_scaling.svg)

### Other layouts

Per-user speed here is 1 / mean time per output token, so it includes stalls caused by prefill.

| Layout | Chips | Workload | End-to-end tok/s/chip | tok/s/user |
| --- | --- | --- | --- | --- |
| One host (as above) | 4 | 8K / 1K, concurrency 128 | 378 | 19 |
| 2 prefill hosts + 2 decode hosts | 16 | 8K / 1K, concurrency 256 | 298 | 60 |
| One host (as above) | 4 | 1K / 1K, concurrency 128 | 776 | 30 |
| 2 prefill hosts + 2 decode hosts | 16 | 1K / 1K, concurrency 256 | 459 | 36 |
| FP8 weights across 2 hosts | 8 | 1K / 1K, concurrency 192 | 496 | 23 |

- Splitting prefill and decode costs about 20% of per-chip throughput on long prompts and gives each user about 3x the speed. On short prompts it is a loss.
- FP8 across 8 chips is slower per chip than NVFP4 on 4. Its uses are single-stream speed (247 tok/s for one request) and more room for KV cache.

### Against NVIDIA GB300

Prices are the SemiAnalysis InferenceX TCO rates: 1.21 USD per chip-hour for TPU v7x and 2.31 USD per GPU-hour for GB300.

| | TPU v7x | GB300 |
| --- | --- | --- |
| 8K / 1K decode at batch 64, tok/s per chip | 867 | 2,316 |
| Same, million output tokens per USD | 2.58 | 3.61 |
| 8K / 1K decode at about 78 tok/s/user, million output tokens per USD | 1.91 | 5.68 |
| Agent traces, best million output tokens per USD | 0.372 at 35 tok/s/user | 0.300 at 85 tok/s/user |

GB300 is ahead on decode: 2.7x per chip at batch 64, 1.4x per dollar, and about 3x per dollar when both run at the same per-user speed. The GB300 decode figures come from the SGLang blog (4 GPUs, same model, decode only).

The agent row is not a like-for-like comparison. The GB300 figure is NVIDIA's Dynamo result on a different Inkling checkpoint and a different trace set, because nobody has published Inkling-2-Small agent numbers on GB300. Read it as a rough indication.

![Output tokens per dollar against per-user speed](assets/price_perf_vs_gb300.svg)

## Configs

| You want | Script | Hardware |
| --- | --- | --- |
| Best throughput per chip, up to 256K context | [sglang/serve_256k_hicache.sh](sglang/serve_256k_hicache.sh) | 4 chips, one host |
| The full 1M context | [sglang/serve_1m.sh](sglang/serve_1m.sh) | 4 chips, one host |
| Fast per-user speed on long prompts | [sglang/serve_pd_raiden.sh](sglang/serve_pd_raiden.sh) | 4 chips per worker, 131K context |
| Fastest single stream, or more KV room | [sglang/serve_8chip_fp8.sh](sglang/serve_8chip_fp8.sh) | 8 chips, two hosts, 131K context |
| Several replicas behind a cache-aware router | [gke-llmd/](gke-llmd/) | GKE |

Start with the first one:

```bash
# multi-turn traffic: prefix cache plus host-DRAM cache
HICACHE_MODE=on ./sglang/serve_256k_hicache.sh

# single-turn traffic: HBM only
HICACHE_MODE=off ./sglang/serve_256k_hicache.sh
```

On GKE:

```bash
kubectl create configmap inkling2-serve-script \
  --from-file=serve_256k_hicache.sh=sglang/serve_256k_hicache.sh
kubectl apply -f gke-llmd/tpu-deployment.yaml
kubectl apply -f gke-llmd/llmd-router.yaml
```

The GKE manifests are cleaned-up versions of what we ran, with cluster-specific selectors removed. They have not been re-applied in this form.

### Settings that matter

- **1M context caps concurrency at 64.** With 512-token pages the attention page table does not fit beyond that. This is why the 256K config is the default.
- **Host cache size.** `--hicache-ratio 1.3` is what fits when the 366 GiB of weights sit in tmpfs on the same host. We did not test larger ratios.
- **Router cache size must match the server.** In `llmd-router.yaml`, keep `autoTune: false` and set `lruCapacityPerServer` to HBM blocks plus host blocks: 18695 at ratio 1.3, 8128 with the host cache off. With the host cache on and the router left at 8128, p90 TTFT at 64 sessions was 10.1 s instead of 5.5 s.
- **`LIBTPU_INIT_ARGS`.** The scripts reserve 8 GiB of HBM and turn on overlap of collectives with compute. Keep both.
- **`SGLANG_TPU_NVFP4_E4M3_SCALES=1`.** Off by default. Frees about 60 GiB of HBM per host, which goes to KV cache.
- **8 chips at concurrency 256** needs `--swa-full-tokens-ratio` of at least 0.16. At 0.14 the sliding-window pool fills at 244 requests and requests get retracted.

### Newer sglang-torchtpu builds

We have not run these. Upstream has since renamed the tool parser to `inkling2` (set `TOOL_CALL_PARSER=inkling2`) and added `SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER=1` for speculative decoding.
