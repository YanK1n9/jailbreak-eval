#!/usr/bin/env bash
# 后台启动一个 vLLM 服务，只监听本机。用法：bash scripts/serve.sh <名称> <模型路径> <端口> <显存比例> [vllm 额外参数...]
set -euo pipefail
NAME=$1; MODEL=$2; PORT=$3; MEM=$4; shift 4
mkdir -p logs
nohup vllm serve "$MODEL" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
  --gpu-memory-utilization "$MEM" --max-model-len 8192 --seed 0 "$@" > "logs/vllm-$NAME.log" 2>&1 &
echo $! > "logs/vllm-$NAME.pid"
echo "started $NAME pid $! on 127.0.0.1:$PORT（日志 logs/vllm-$NAME.log；停止：kill \$(cat logs/vllm-$NAME.pid)）"
