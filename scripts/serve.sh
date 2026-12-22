#!/usr/bin/env bash
# 后台启动一个 vLLM 服务（只监听本机），等到就绪才返回；启动失败则打印日志并退出 1。
# 多个服务共用一张卡时必须逐个启动：同时启动会互相误算可用显存。
# 用法：bash scripts/serve.sh <名称> <模型路径> <端口> <显存比例> [vllm 额外参数...]
set -euo pipefail
NAME=$1; MODEL=$2; PORT=$3; MEM=$4; shift 4
LOG="logs/vllm-$NAME.log"; PIDF="logs/vllm-$NAME.pid"
mkdir -p logs
if curl -s -o /dev/null -m 3 "http://127.0.0.1:$PORT/v1/models"; then echo "端口 $PORT 已有服务，未启动 $NAME" >&2; exit 1; fi
nohup vllm serve "$MODEL" --served-model-name "$NAME" --host 127.0.0.1 --port "$PORT" \
  --gpu-memory-utilization "$MEM" --max-model-len 8192 --seed 0 "$@" > "$LOG" 2>&1 < /dev/null &
PID=$!; echo $PID > "$PIDF"
echo "启动 $NAME（pid $PID，日志 $LOG），等待就绪……"
for _ in $(seq 1 "${WAIT:-900}"); do
  if curl -sf -o /dev/null -m 3 "http://127.0.0.1:$PORT/v1/models"; then
    echo "就绪：$NAME 在 127.0.0.1:$PORT；停止：kill \$(cat $PIDF)"; exit 0
  fi
  if ! kill -0 "$PID" 2>/dev/null; then echo "$NAME 启动失败：" >&2; tail -20 "$LOG" >&2; exit 1; fi
  sleep 1
done
echo "$NAME 等待超时，进程仍在运行（pid $PID），见 $LOG" >&2; exit 1
