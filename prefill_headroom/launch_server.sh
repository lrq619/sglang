#!/bin/bash
# Launch Qwen3.8-27B TP=1 for the prefill-headroom study.
# Usage: RUN_DIR=logs/<run> GPU=0 PORT=30000 bash prefill_headroom/launch_server.sh [extra flags]
# Divergence from the cookbook (H200 BF16, no spec): --enable-mixed-chunk,
# --chunked-prefill-size 2048, --disable-radix-cache (1 GDN slot per request,
# every prefill token is computed), FPM per-iteration telemetry.
set -e
cd "$(dirname "$0")/.."
eval "$(git show lrq/sweep_study:controller/queuing_predictor/env_h100.sh)"
: "${RUN_DIR:?}" "${GPU:=0}" "${PORT:=30000}"
mkdir -p "$RUN_DIR/servers"
FPM_IPC="ipc://$TMPDIR/fpm_${PORT}"
echo "$FPM_IPC" > "$RUN_DIR/servers/fpm_endpoint.txt"
CMD=(env HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=$GPU $SGLANG_VENV/bin/python -m sglang.launch_server
  --model-path Qwen/Qwen3.8-27B --tp 1 --port "$PORT"
  --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.85
  --enable-mixed-chunk --chunked-prefill-size 2048
  --disable-radix-cache --max-running-requests 64 --max-mamba-cache-size 72
  --enable-forward-pass-metrics --forward-pass-metrics-ipc-name "$FPM_IPC"
  "$@")
printf '%q ' "${CMD[@]}" > "$RUN_DIR/servers/cmd.txt"; echo >> "$RUN_DIR/servers/cmd.txt"
exec "${CMD[@]}" > "$RUN_DIR/servers/server_gpu${GPU}.log" 2>&1
