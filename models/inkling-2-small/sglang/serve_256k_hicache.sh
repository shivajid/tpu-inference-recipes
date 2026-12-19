#!/usr/bin/env bash
set -euo pipefail

# Inkling-2-Small on 4x TPU v7x (TP=8 / EP=8, 8 TensorCores)
# Profile: Peak throughput up to C=128 at 256K context with optional Raiden Host-DRAM HiCache.
#
# Container: lmsysorg/sglang:inkling-2-mini-tpu (or newer sglang-torchtpu build with Inkling-2 support)
# Usage:
#   HICACHE_MODE=on HICACHE_RATIO=1.3 ./serve_256k_hicache.sh
#   HICACHE_MODE=off ./serve_256k_hicache.sh

MODEL_PATH="${MODEL_PATH:-thinkingmachines/Inkling-2-Small}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-thinkingmachines/Inkling-2-Small}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"

HICACHE_MODE="${HICACHE_MODE:-on}"               # on | off
HICACHE_RATIO="${HICACHE_RATIO:-1.3}"            # 1.3 w/ tmpfs weights; 2.5-3.0 w/ Hyperdisk ML
HICACHE_WRITE_POLICY="${HICACHE_WRITE_POLICY:-write_through}"
HICACHE_SIZE_GB="${HICACHE_SIZE_GB:-}"           # optional explicit GB override (overrides HICACHE_RATIO)

GRAMMAR_BACKEND="${GRAMMAR_BACKEND:-xgrammar}"   # xgrammar | none
ENABLE_MULTIMODAL="${ENABLE_MULTIMODAL:-1}"      # 1 | 0
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-inkling}"  # inkling (PR #2162 image) | inkling2 (newer upstream)
CACHE_DIR="${CACHE_DIR:-/work/cache/tpu_compile_cache}"

# 1. Preload tcmalloc to avoid glibc RSS fragmentation during weight load and HiCache allocation.
TCMALLOC_LIB="/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"
if [ ! -f "${TCMALLOC_LIB}" ] && command -v apt-get >/dev/null 2>&1; then
  DEBIAN_FRONTEND=noninteractive apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libtcmalloc-minimal4
fi
if [ -f "${TCMALLOC_LIB}" ]; then
  export LD_PRELOAD="${TCMALLOC_LIB}"
fi

mkdir -p "${CACHE_DIR}"

# 2. Core TPU runtime & XLA collective overlap settings.
export SGLANG_PLATFORM=tpu
export TORCH_TPU_TIER2_COMPILATION_CACHE=1
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="${CACHE_DIR}"
export LIBTPU_INIT_ARGS="\
--xla_tpu_user_reserved_hbm_bytes=8589934592 \
--xla_tpu_enable_async_collective_fusion=true \
--xla_tpu_overlap_compute_collective_tc=true \
--xla_tpu_enable_async_collective_fusion_multiple_steps=true \
--xla_tpu_enable_latency_hiding_scheduler=true \
--xla_latency_hiding_scheduler_rerun=10"

# 3. Packed NVFP4 W4A16 MoE, Pallas kernels, and host-path optimizations.
export SGLANG_TPU_INKLING2_NVFP4_EXPERTS=1
export SGLANG_TPU_NVFP4_E4M3_SCALES=1
export SGLANG_TPU_FP4_DEQUANT_VIA_FP8=1
export SGLANG_TPU_FUSED_RS_EARLY_WEIGHT_DMA=1
export SGLANG_TPU_ENABLE_INKLING_SCONV_PALLAS=1
export SGLANG_TPU_INKLING2_ATTN_RES_PALLAS=1
export SGLANG_TPU_ENABLE_ROUTER_TOPK_KERNEL=1
export SGLANG_TPU_ALLOC_DECODE_FAST_PATH=1
export SGLANG_TPU_ENABLE_SCHEDULER_THREAD_PINNING=1
export SGLANG_TPU_FUSED_MOE_PERMUTE_DENSE_THRESHOLD=1024
export SGLANG_TPU_FUSED_MOE_SC_GATHER_MIN_ROWS=1024

# 4. DSpark speculative decoding sync & multimodal hooks.
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_SPEC_TP_SYNC=rng
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE=sglang_tpu.multimodal
export SGLANG_EXTERNAL_MM_MODEL_ARCH=Inkling2ForConditionalGeneration
export TPU_ENABLE_DIAGNOSTIC_COORDINATOR=0
export TPU_DISABLE_DIAGNOSTIC_COORDINATOR=1

ARGS=(
  --model-path "${MODEL_PATH}"
  --served-model-name "${SERVED_MODEL_NAME}"
  --device tpu
  --dtype bfloat16
  --host "${HOST}"
  --port "${PORT}"
  --tp-size 8
  --ep-size 8
  --attention-backend pallas_tpu_rpa_v3
  --moe-runner-backend pallas_tpu_fused_rs
  --kv-cache-dtype fp8_e4m3
  --page-size 512
  --context-length 262144
  --chunked-prefill-size 8192
  --max-running-requests 128
  --torch-compile-max-bs 128
  --mem-fraction-static 0.85
  --mamba-track-interval 512
  --max-mamba-cache-size 704
  --swa-full-tokens-ratio 0.08
  --enable-torch-compile
  --tpu-compile-tracer direct
  --tpu-compile-bs 1 4 8 16 32 64 128
  --tpu-compile-tokens 1024 2048 4096 8192
  --speculative-algorithm DSPARK
  --speculative-draft-model-path "${MODEL_PATH}"
  --speculative-num-draft-tokens 8
  --grammar-backend "${GRAMMAR_BACKEND}"
  --reasoning-parser inkling
  --tool-call-parser "${TOOL_CALL_PARSER}"
  --enable-metrics
  --enable-cache-report
  --watchdog-timeout 1800
)

if [ "${ENABLE_MULTIMODAL}" = "1" ]; then
  ARGS+=(--enable-multimodal)
fi

# 5. Optional Raiden Host-DRAM HiCache (Full KV + SWA KV + ShortConv + Draft KV).
if [ "${HICACHE_MODE}" = "on" ]; then
  export SGLANG_TPU_RAIDEN_COALESCE_PAGES=1
  export SGLANG_TPU_HICACHE_TRIM_BEFORE_ALLOC=1
  export TPU_PREMAPPED_BUFFER_SIZE="${TPU_PREMAPPED_BUFFER_SIZE:-4294967296}"
  ARGS+=(
    --enable-hierarchical-cache
    --hicache-io-backend raiden
    --hicache-mem-layout page_first_fused
    --hicache-write-policy "${HICACHE_WRITE_POLICY}"
  )
  if [ -n "${HICACHE_SIZE_GB}" ]; then
    ARGS+=(--hicache-size "${HICACHE_SIZE_GB}")
  else
    ARGS+=(--hicache-ratio "${HICACHE_RATIO}")
  fi
fi

exec python3 -m sglang.launch_server "${ARGS[@]}"
