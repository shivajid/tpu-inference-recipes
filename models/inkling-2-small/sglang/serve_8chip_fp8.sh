#!/usr/bin/env bash
set -euo pipefail

# Inkling-2-Small on 8x TPU v7x (2 hosts, 2x2x2 topology, TP=16 / EP=16)
# Profile: Native FP8 W8A8 (SGLANG_TPU_INKLING2_NVFP4_EXPERTS=0) for peak single-user
# latency (247 tok/s/u at C=1), batch up to C=256, or larger HBM KV headroom (~7.39M at 1M ctx).
#
# Note: Requires 2x KV-head replication in Inkling2Attention (Hkv=8 across TP=16) and
# EP=16 (g=24) FP8 tuned block sizes. Per-chip decode throughput is ~1.8x lower than
# 4-chip packed NVFP4; prefer 2x 4-chip NVFP4 replicas for aggregate throughput.
#
# Usage (run on both hosts):
#   Host 0: HEAD_IP=<host0-ip> NODE_RANK=0 ./serve_8chip_fp8.sh
#   Host 1: HEAD_IP=<host0-ip> NODE_RANK=1 ./serve_8chip_fp8.sh

MODEL_PATH="${MODEL_PATH:-thinkingmachines/Inkling-2-Small}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-thinkingmachines/Inkling-2-Small}"
HEAD_IP="${HEAD_IP:?Set HEAD_IP to node-0 IP address}"
DIST_PORT="${DIST_PORT:-29500}"
NODE_RANK="${NODE_RANK:-${TPU_WORKER_ID:-0}}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"

# SWA_RATIO >= 0.16 (0.18 default) prevents SWA pool saturation at C=256 (256 * 2048 = 524,288 tokens).
SWA_RATIO="${SWA_RATIO:-0.18}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-131072}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-256}"
MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE:-1408}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-inkling}"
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

# Native FP8 W8A8 experts (dequantized on host at load: 35.8 GiB/core across 16 cores).
export SGLANG_TPU_INKLING2_NVFP4_EXPERTS=0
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

exec python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --device tpu \
  --dtype bfloat16 \
  --host "${HOST}" \
  --port "${PORT}" \
  --nnodes 2 \
  --node-rank "${NODE_RANK}" \
  --dist-init-addr "${HEAD_IP}:${DIST_PORT}" \
  --tp-size 16 \
  --ep-size 16 \
  --attention-backend pallas_tpu_rpa_v3 \
  --moe-runner-backend pallas_tpu_fused_rs \
  --kv-cache-dtype fp8_e4m3 \
  --page-size 512 \
  --context-length "${CONTEXT_LENGTH}" \
  --chunked-prefill-size 8192 \
  --max-running-requests "${MAX_RUNNING_REQUESTS}" \
  --torch-compile-max-bs "${MAX_RUNNING_REQUESTS}" \
  --mem-fraction-static 0.85 \
  --mamba-track-interval 512 \
  --max-mamba-cache-size "${MAX_MAMBA_CACHE_SIZE}" \
  --swa-full-tokens-ratio "${SWA_RATIO}" \
  --enable-torch-compile \
  --tpu-compile-tracer direct \
  --tpu-compile-bs 1 4 8 16 32 64 128 192 256 \
  --tpu-compile-tokens 1024 2048 4096 8192 \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path "${MODEL_PATH}" \
  --speculative-num-draft-tokens 8 \
  --grammar-backend xgrammar \
  --enable-multimodal \
  --reasoning-parser inkling \
  --tool-call-parser "${TOOL_CALL_PARSER}" \
  --enable-metrics \
  --enable-cache-report \
  --watchdog-timeout 1800
