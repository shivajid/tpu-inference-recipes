#!/usr/bin/env bash
set -euo pipefail

# Inkling-2-Small prefill/decode worker over Raiden. 4x TPU v7x per worker, TP=8 / EP=8.
# Benchmarked as 2 prefill + 2 decode workers (16 chips).
#
#   ROLE=prefill ./serve_pd_raiden.sh
#   ROLE=decode  ./serve_pd_raiden.sh
#
# Front the workers with sglang-router in PD mode (--pd-disaggregation --policy round_robin).
# See the sglang-router docs for how to list prefill and decode worker URLs.

ROLE="${ROLE:?Set ROLE=prefill or ROLE=decode}"
if [ "${ROLE}" != "prefill" ] && [ "${ROLE}" != "decode" ]; then
  echo "ERROR: ROLE must be 'prefill' or 'decode' (got '${ROLE}')" >&2
  exit 1
fi

MODEL_PATH="${MODEL_PATH:-thinkingmachines/Inkling-2-Small}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-thinkingmachines/Inkling-2-Small}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-131072}"
MAX_RUNNING_REQUESTS="${MAX_RUNNING_REQUESTS:-128}"
MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE:-704}"
SWA_RATIO="${SWA_RATIO:-0.14}"
TOOL_CALL_PARSER="${TOOL_CALL_PARSER:-inkling}"
CACHE_DIR="${CACHE_DIR:-/work/cache/tpu_compile_cache_pd_${ROLE}}"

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
export SGLANG_HOST_IP="${SGLANG_HOST_IP:-${POD_IP:-$(hostname -i | awk '{print $1}')}}"
export TORCH_TPU_TIER2_COMPILATION_CACHE=1
export TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT="${CACHE_DIR}"
export LIBTPU_INIT_ARGS="\
--xla_tpu_user_reserved_hbm_bytes=8589934592 \
--xla_tpu_enable_async_collective_fusion=true \
--xla_tpu_overlap_compute_collective_tc=true \
--xla_tpu_enable_async_collective_fusion_multiple_steps=true \
--xla_tpu_enable_latency_hiding_scheduler=true \
--xla_latency_hiding_scheduler_rerun=10"

# Raiden transfer. Prefill and decode workers must use the same TP size (no resharding).
export SGLANG_RAIDEN_KV_PORT="${SGLANG_RAIDEN_KV_PORT:-31000}"
export SGLANG_RAIDEN_RESHARD="${SGLANG_RAIDEN_RESHARD:-0}"
export SGLANG_RAIDEN_HOST_POOL_GB="${SGLANG_RAIDEN_HOST_POOL_GB:-128}"
export SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM="${SGLANG_TPU_RAIDEN_TRANSFER_PARALLELISM:-8}"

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

ROLE_ARGS=(--disaggregation-mode "${ROLE}")
if [ "${ROLE}" = "prefill" ]; then
  ROLE_ARGS+=(--disaggregation-bootstrap-port "${BOOTSTRAP_PORT}")
else
  ROLE_ARGS+=(--disaggregation-decode-retraction-backup cpu_tensor)
fi

exec python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --device tpu \
  --dtype bfloat16 \
  --host "${HOST}" \
  --port "${PORT}" \
  --tp-size 8 \
  --ep-size 8 \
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
  --tpu-compile-bs 1 4 8 16 32 64 128 \
  --tpu-compile-tokens 1024 8192 \
  --speculative-algorithm DSPARK \
  --speculative-draft-model-path "${MODEL_PATH}" \
  --speculative-num-draft-tokens 8 \
  --disaggregation-transfer-backend raiden \
  "${ROLE_ARGS[@]}" \
  --grammar-backend xgrammar \
  --enable-multimodal \
  --reasoning-parser inkling \
  --tool-call-parser "${TOOL_CALL_PARSER}" \
  --enable-metrics
