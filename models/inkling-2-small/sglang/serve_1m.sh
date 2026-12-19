#!/usr/bin/env bash
set -euo pipefail

# Inkling-2-Small on 4x TPU v7x (TP=8 / EP=8, 8 TensorCores)
# Profile: Full 1M context window (5.50M global FP8 KV tokens), capped at C=64
# to stay within the 1 MiB RPA scalar memory page-table ceiling at page_size=512.
#
# Usage:
#   ./serve_1m.sh
#   DISABLE_RADIX_CACHE=1 GRAMMAR_BACKEND=none ENABLE_MULTIMODAL=0 ./serve_1m.sh  # single-turn synthetic bench

MODEL_PATH="${MODEL_PATH:-thinkingmachines/Inkling-2-Small}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-thinkingmachines/Inkling-2-Small}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"

DISABLE_RADIX_CACHE="${DISABLE_RADIX_CACHE:-0}"  # 0 (prefix caching ON) | 1 (synthetic single-turn)
GRAMMAR_BACKEND="${GRAMMAR_BACKEND:-xgrammar}"   # xgrammar | none
ENABLE_MULTIMODAL="${ENABLE_MULTIMODAL:-1}"      # 1 | 0
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-inkling}"  # inkling | inkling2 (newer upstream)
CACHE_DIR="${CACHE_DIR:-/work/cache/tpu_compile_cache}"

TCMALLOC_LIB="/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"
if [ ! -f "${TCMALLOC_LIB}" ] && command -v apt-get >/dev/null 2>&1; then
  DEBIAN_FRONTEND=noninteractive apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libtcmalloc-minimal4
fi
if [ -f "${TCMALLOC_LIB}" ]; then
  export LD_PRELOAD="${TCMALLOC_LIB}"
fi

mkdir -p "${CACHE_DIR}"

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
  --context-length 1048576
  --chunked-prefill-size 8192
  --max-running-requests 64
  --torch-compile-max-bs 64
  --mem-fraction-static 0.85
  --swa-full-tokens-ratio 0.05
  --enable-torch-compile
  --tpu-compile-tracer direct
  --tpu-compile-bs 1 4 8 16 32 64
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

if [ "${DISABLE_RADIX_CACHE}" = "1" ]; then
  ARGS+=(--disable-radix-cache)
else
  ARGS+=(
    --mamba-track-interval 512
    --max-mamba-cache-size 352
  )
fi

if [ "${ENABLE_MULTIMODAL}" = "1" ]; then
  ARGS+=(--enable-multimodal)
fi

exec python3 -m sglang.launch_server "${ARGS[@]}"
