#!/usr/bin/env bash
# 在 tmux 里启动一个 vLLM 服务。用法：bash serve.sh <名称> <模型目录> <端口> <显存比例> [额外参数...]
# 例：bash serve.sh llama31-8b ~/checkpoints/modelscope/Meta-Llama-3.1-8B-Instruct 18101 0.30
set -euo pipefail
NAME=$1; MODEL=$2; PORT=$3; MEM=$4; shift 4
P=~/projects/jailbreak-eval
source $P/env.sh
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
tmux new-session -d -s "vllm-$NAME" \
  "source $P/env.sh; $HOME/projects/miniconda3/envs/vllm/bin/vllm serve $MODEL --served-model-name $NAME \
   --host 0.0.0.0 --port $PORT --gpu-memory-utilization $MEM --max-model-len 8192 --seed 0 $* \
   2>&1 | tee $P/logs/vllm-$NAME.log"
echo "started tmux session vllm-$NAME on :$PORT (log: $P/logs/vllm-$NAME.log)"
