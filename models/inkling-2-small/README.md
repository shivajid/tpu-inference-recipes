# Inkling-2-Small on TPU v7x (SGLang + Raiden HiCache + llm-d)

Serving configurations and live silicon benchmarks for [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) (594B total / 17B active, 48 hybrid layers: 40 SWA + 8 Global + ShortConv, 384 routed experts top-8, 5-layer DSpark MTP `d=8`, 393.5 GB NVFP4/MXFP8 checkpoint) on Google Cloud TPU v7x using [sglang-torchtpu](https://github.com/sgl-project/sglang-torchtpu).

## TL;DR — Pick Your Topology

TPU v7x does not have native FP4 MXU hardware (only BF16 and FP8). Because 384 fine-grained experts keep decode arithmetic intensity at 38–76 FLOPs/byte (well below the 313 FLOPs/byte BF16 ridge point), **decode is HBM-bandwidth and collective bound**. Packing experts as NVFP4 W4A16 on a **single 4-chip host (`TP=8 / EP=8`, 8 TensorCores)** beats 8-chip host-dequantized FP8 W8A8 by ~1.8x per chip.

| Config | Hardware | Context & Batch | Global FP8 KV Capacity | Best For | Script |
| --- | --- | --- | --- | --- | --- |
| **4-chip NVFP4 + Raiden HiCache** *(default)* | 4x TPU v7x (`2x2x1`, `TP=8/EP=8`) | 256K ctx, up to `C=128` | 4.16M HBM + 5.41M Host DRAM (`ratio=1.3`) | Highest tok/s/chip & multi-turn agentic workloads | [serve_256k_hicache.sh](sglang/serve_256k_hicache.sh) |
| **4-chip NVFP4 1M Context** | 4x TPU v7x (`2x2x1`, `TP=8/EP=8`) | 1M ctx, up to `C=64` | 5.50M HBM tokens | Full 1M context on a single host | [serve_1m.sh](sglang/serve_1m.sh) |
| **8-chip Native FP8 W8A8** | 8x TPU v7x (`2x2x2`, `TP=16/EP=16`) | 131K–1M ctx, up to `C=256` | 4.35M (`C=256`) / ~7.39M (1M ctx) | Peak single-user speed (`247 tok/s/u`) or >5.5M HBM KV | [serve_8chip_fp8.sh](sglang/serve_8chip_fp8.sh) |
| **16-chip Raiden P/D (`2P+2D`)** | 4x 4-chip TPU v7x (`TP=8/EP=8` each) | 256K ctx, `C=256`+ | 4.16M HBM per decode worker | Strict interactivity SLA (`60–76 tok/s/u` on 8K/1K) | [serve_pd_raiden.sh](sglang/serve_pd_raiden.sh) |
| **Multi-replica GKE + `llm-d`** | `N` x 4-chip TPU v7x + Envoy/EPP | 256K ctx, prefix-sticky | Combined HBM + Host DRAM (`18,695` blocks/replica) | Production multi-turn coding / AgentX clusters | [gke-llmd/](gke-llmd/) |

---

## Quick Start

### 1. Single-host 4x TPU v7x (256K ctx, `C=128`, Raiden HiCache ON)

Container: `lmsysorg/sglang:inkling-2-mini-tpu` (JAX 0.11.2, PyTorch 2.11.0, libtpu 0.0.50; see [Stack & Version Notes](#stack--version-notes) for upstream flags).

```bash
# Multi-turn / AgentX (prefix caching + Raiden Host-DRAM HiCache)
HICACHE_MODE=on HICACHE_RATIO=1.3 ./sglang/serve_256k_hicache.sh

# HBM-only (no Host-DRAM offload)
HICACHE_MODE=off ./sglang/serve_256k_hicache.sh
```

### 2. Full 1M Context (`C=64`)

At `page_size=512` and 1M context, RPA's 1 MiB scalar memory (SMEM) page-table limit caps concurrency at `C=64`:

```bash
./sglang/serve_1m.sh

# Single-turn synthetic benchmarking (skips Mamba radix snapshots for ~15% faster cold 8K prefill)
DISABLE_RADIX_CACHE=1 GRAMMAR_BACKEND=none ENABLE_MULTIMODAL=0 ./sglang/serve_1m.sh
```

### 3. Multi-replica GKE with HiCache-Aware `llm-d` Routing

```bash
kubectl create configmap inkling2-serve-script \
  --from-file=serve_256k_hicache.sh=sglang/serve_256k_hicache.sh

kubectl apply -f gke-llmd/tpu-deployment.yaml
kubectl apply -f gke-llmd/llmd-router.yaml
```

> **Important `llm-d` EPP setting:** Leave `autoTune: false` and set `lruCapacityPerServer` to match your **combined HBM + Host DRAM blocks** (`18695` at `--hicache-ratio 1.3`, vs. `8128` for HBM-only). If EPP stays at the HBM-only default, it prematurely expires warm sessions from its shadow LRU, bounces turns across replicas, and nearly doubles `p90` TTFT (`10.1 s` vs. `5.5 s` in our `C=64` ablation).

---

## What Actually Moves the Needle (Tuning Notes)

Every flag in the scripts is there for a measured reason:

- **Native E4M3 NVFP4 scales + `align_to=128` (`SGLANG_TPU_NVFP4_E4M3_SCALES=1`):** Still `False` by default in `sglang_tpu`. Keeping native E4M3 block scales instead of BF16 frees **60.2 GiB HBM** per 4-chip host (`45.75 GiB/core` weights, expanding 1M-ctx global FP8 KV by `+34.4%` to `5.50M` tokens) and cuts MoE latency 9–13%.
- **FP4-via-FP8 widening (`SGLANG_TPU_FP4_DEQUANT_VIA_FP8=1`):** Also `False` by default; bit-identical widening with fewer VPU ops.
- **XLA collective-compute overlap (`LIBTPU_INIT_ARGS`):** Reserve 8 GiB HBM (`--xla_tpu_user_reserved_hbm_bytes=8589934592`) and enable async collective fusion + TC overlap + latency-hiding scheduler (`rerun=10`).
- **Preload `libtcmalloc_minimal.so.4` + `SGLANG_TPU_HICACHE_TRIM_BEFORE_ALLOC=1`:** Prevents glibc heap fragmentation during 366 GiB weight loading and reclaims ~9 GiB before Raiden host pools allocate.
- **Host RAM budget for HiCache:** On a 4-chip host with ~943 GiB RAM, keeping 366 GiB of weights in tmpfs leaves room for `--hicache-ratio 1.3` (`318 GB` Host DRAM: `5.41M` Full KV + `432K` SWA KV + `916` ShortConv slots). Mounting weights from **Hyperdisk ML** frees that tmpfs RAM and opens up `--hicache-ratio 2.5–3.0` (`~600–750 GB` Host DRAM).
- **SWA sizing at high batch:** Each running request holds up to 2,048 SWA tokens. On 8-chip `C=256`, `--swa-full-tokens-ratio` must be `>= 0.16` (we default to `0.18`); `0.14` saturates at 244 requests and triggers retractions.
- **Flags to avoid on `TP=8`:** Do **not** set `SGLANG_TPU_FUSED_RS_BLOCKDIAG_ROWS=8`, `SGLANG_TPU_FUSED_RS_EP_RUN_WRITE=1`, `SGLANG_TPU_FUSED_RS_STAGING_SLOTS=6`, or disable SparseCore collectives—all regressed throughput or overflowed VMEM in live profiling traces.

### Stack & Version Notes

The benchmark numbers below were measured on `lmsysorg/sglang:inkling-2-mini-tpu` (`sglang-torchtpu` [PR #2162](https://github.com/sgl-project/sglang-torchtpu/pull/2162)) with kernel patches for bounded-semaphore `mamba_state_rows` + Pallas `sconv` (eliminating the `C=64` cliff), `align_to=128` + full-N `tile_m=128` MoE crossover, SPMD-uniform distributed TopK + sharded Markov draft, `TP=16` KV-head replication, and the `TpuMambaPool` Raiden P/D hook.

If you run on a **newer upstream `sglang-torchtpu` main** build:
- Add `SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER=1` (routes DSpark to host-padded `TpuBlockSpecWorker`, removing D2H sync stalls).
- Set `TOOL_CALL_PARSER=inkling2` (upstream renamed the Inkling-2 tool parser from `inkling` to `inkling2`).
- Consider testing `SGLANG_TPU_DECODE_SKIP_GUARD_EVAL=1` and `SGLANG_TPU_ENABLE_NN_MODULE_GUARD_FILTER=1` to shave another 0.1–0.3 ms/step of host Dynamo guard overhead.

---

## Benchmarks

All runs were measured on live TPU v7x silicon. Accuracy was verified at `temp=0` on GSM8K (`n=100`): **99–100%** directly on 4-chip NVFP4, **99%** on 8-chip FP8 and 16-chip `1P+3D` Raiden P/D, and **96–97%** end-to-end through the `llm-d` routers.

### 1. 4-Chip TPU v7x Decode Scaling & Optimization Impact

Eliminating the `write_rows` semaphore cliff and tuning NVFP4 MoE + distributed TopK cut `C=64` TensorCore self-time by **2.84x** (`1,767 ms` → `621 ms`) and unlocked `C=128` at `980 tok/s/chip` (`8K/1K`) and `1,027 tok/s/chip` (`1K/1K`).

![4-chip TPU v7x decode scaling and optimization progression](assets/decode_scaling_tpu7x.svg)

| Config (4x TPU v7x, `TP=8/EP=8`) | Workload | Concurrency | Steady Decode (`/chip`) | Interactivity (`tok/s/u`) | E2E (`/chip`) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| PR #2162 Baseline (real DSpark) | `1.36K/1K` | `C=64` | `283 tok/s` | `17.7` | — | Hits `write_rows` cliff; `C=128` fails SMEM |
| Tuned NVFP4 (real DSpark) | `1.36K/1K` | `C=64 / C=128` | `694 / 893 tok/s` | `43.4 / 27.9` | `604` (`C=128`) | `C=1` reaches `233.4 tok/s/u`; `99–100%` GSM8K |
| Tuned NVFP4 (`accept=3.5`) | `8K/1K` | `C=64 / C=128` | **`867 / 980 tok/s`** | `54.2 / 31.4` | `381 / 378` | `C=1` TTFT `400 ms` |
| Tuned NVFP4 (`accept=3.5`) | `1K/1K` | `C=128` | **`1,027 tok/s`** | `32.3` | **`776`** | `C=1` TTFT `124 ms`; 1M ctx fits `5.50M` KV |

**Multi-host topology check (8-chip FP8 & 16-chip Raiden P/D, `accept=3.5`):**
- **8-chip Native FP8 W8A8 (`TP=16/EP=16`):** Reaches `247 tok/s/u` at `C=1` and `668 tok/s/chip` steady decode at `C=256` (`1K/1K`), ~1.8x lower per-chip than 4-chip NVFP4 due to extra weight bytes, cross-host collectives, and `q_heads_per_kv_head=3` global RPA slowdown (`1.72x`).
- **16-chip Raiden P/D (`2P+2D`, 4x 4-chip NVFP4):** Removes prefill-decode interference on `8K/1K`, sustaining `297.7 tok/s/chip` E2E at **`59.6 tok/s/user`** (`C=256`, 3.2x higher interactivity than colocated `C=128`) with `39–49 ms` cross-host Raiden KV + ShortConv transfer (`4.1–4.2 GB/s`). On `1K/1K`, reaches `458.5 tok/s/chip` E2E (`1,074 tok/s/decode-chip`).

---

### 2. Multi-Turn AgentX 256k: Raiden Host-DRAM HiCache + `llm-d`

Measured with a live 16-chip parallel A/B testbed (**8 chips = 2x 4-chip replicas per arm**, each behind a standalone `llm-d` Envoy + EPP router) on the canonical InferenceX AgentX 256k corpus (`900s` per concurrency, `0` dropped HiCache tokens across `>11.5 TB` D2H DMA).

![8-chip AgentX 256k Raiden HiCache throughput and TTFT scaling](assets/agentx_hicache_scaling.svg)

| Concurrency | Arm (`EPP LRU`) | Total `tok/s/chip` | Output `tok/s/chip` | Interactivity `p50` | TTFT `avg / p90` | ITL `p50 / p99` | Prefix Hit (`L1 + L2`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **C=16** | HBM-only (`8,128`) | `8,474` | `68.3` | `72.3/u` | `0.91s / 1.57s` | `13.8 / 39.7 ms` | `91.0%` |
| **C=16** | **HiCache + `llm-d` (`18,695`)** | `8,328` (`-1.7%`) | `67.3` | `69.7/u` | `0.89s / 1.48s` | `14.4 / 48.6 ms` | `92.1%` (`91.7 + 0.4`) |
| **C=32** | HBM-only (`8,128`) | `13,263` | `100.1` | `47.0/u` | `2.05s / 1.99s` | `21.3 / 80.2 ms` | `89.2%` |
| **C=32** | **HiCache + `llm-d` (`18,695`)** | **`13,683` (`+3.2%`)** | **`105.7` (`+5.6%`)** | `44.9/u` | **`1.16s` / `1.97s`** | `22.3 / 72.3 ms` | `91.3%` (`90.6 + 0.7`) |
| **C=48** | HBM-only (`8,128`) | `13,406` | `100.9` | `32.4/u` | `5.91s / 6.11s` | `30.9 / 160.7 ms` | `54.6%` |
| **C=48** | **HiCache + `llm-d` (`18,695`)** | **`16,238` (`+21.1%`)** | **`124.9` (`+23.7%`)** | **`35.0/u`** | **`1.51s / 2.85s`** (`3.9x`) | **`28.6 / 103.3 ms`** | **`90.2%`** (`86.6 + 3.6`) |
| **C=64** | HBM-only (`8,128`) | `9,293` *(cliff)* | `63.6` | `20.2/u` | `15.71s / 30.73s` | `49.6 / 341.0 ms` | `35.0%` |
| **C=64** | **HiCache + `llm-d` (`18,695`)** | **`14,721` (`+58.4%`)** | **`115.2` (`+81.2%`)** | **`24.0/u`** | **`7.36s / 5.52s`** (`5.6x p90`) | **`41.6 / 130.3 ms`** | **`53.3%`** (`46.9 + 6.5`) |

**2x2 ablation at `C=64` (HiCache vs. `llm-d` EPP LRU):**
- Enlarging EPP LRU without HiCache gives **zero gain** (`9,062 tok/s/chip`, `-2.5%`) because HBM still evicts prefixes.
- Enabling HiCache with un-tuned EPP (`lruCapacityPerServer=8128`) delivers most of the throughput lift (`+51.5%`, `14,078 tok/s/chip`), but bounces hot sessions across replicas (`15.9%` L2 reloads, `10.1 s` p90 TTFT).
- Pairing HiCache with `lruCapacityPerServer=18695` (`autoTune: false`) keeps sessions sticky, promoting `17.6M` tokens from L2 back into L1 HBM and cutting `p90` TTFT by another **45%** (`10.1 s` → `5.5 s`) and `p99` ITL by **33%** (`193 ms` → `130 ms`).

---

### 3. Price-Performance vs. NVIDIA GB300

Using public **SemiAnalysis InferenceX TCO rates** (`$1.21/chip-hr` for TPU v7x vs. `$2.31/GPU-hr` for GB300, a `1.91x` cost ratio), GB300 needs roughly ~1.9x per-chip throughput to break even on output tokens per dollar.

Because there is no published Inkling-2-Small AgentX 256k run on GB300 yet, the chart pairs **exact same-model `8K/1K` decode** (SGLang blog 4x GB300 vs. our 4x TPU v7x) alongside **8-chip agentic multi-turn traces** (NVIDIA Dynamo 8x GB300 Inkling-NVFP4 vs. our 8x TPU v7x Inkling-2-Small AgentX 256k).

![Inkling price-performance on TPU v7x vs. NVIDIA GB300](assets/price_perf_vs_gb300.svg)

| Comparison Point | TPU v7x (Ours) | NVIDIA GB300 | Perf/$ Ratio (SemiAnalysis TCO) |
| --- | --- | --- | --- |
| `8K/1K` decode, matched `B=64` (4 chips) | `867 out/ch` (`2.58 M/$`, `54/u`) | `2,316 out/GPU` (`3.61 M/$`, `145/u`) | GB300 leads **1.40x** (`2.67x` raw) |
| `8K/1K` decode, matched `~78 tok/s/u` (4 chips) | `C=32`: `641 out/ch` (`1.91 M/$`) | `C=192`: `3,642 out/GPU` (`5.68 M/$`) | GB300 leads **2.98x** |
| Agentic peak output/$ (8 chips) | `C=48`: `125 out/ch` (`0.372 M/$`, `$2.69/1M out`, `35/u`) | Dynamo Agg `C=20`: `192 out/GPU` (`0.300 M/$`, `$3.33/1M out`, `85/u`) | **TPU v7x leads 1.24x** (GB300 2.4x faster/user) |
| Agentic matched `~70–78 tok/s/u` (8 chips) | `C=16`: `67 out/ch` (`0.200 M/$`) | Dynamo `4P+4D C=16`: `144 out/GPU` (`0.224 M/$`) | Near parity (**0.89x**) |

**Where the remaining TPU v7x headroom is:**
1. **Storage:** Moving the 366 GiB checkpoint off tmpfs onto Hyperdisk ML unlocks `--hicache-ratio 2.5–3.0` (`~14–16M` KV tokens/replica).
2. **Kernels:** Profiling `C=128` decode shows two clear wins—a fused decode relative-bias split-KV attention kernel (`19.5%` of step time) and a fused `wo_ud` all-reduce + `sconv`/`AttnRes` epilogue (`~18.5%`).
