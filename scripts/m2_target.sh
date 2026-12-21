#!/usr/bin/env bash
# M2 单个被测模型的完整流程（GPU 服务器，评审服务需已在 :18102 运行）：
# 起服务 → 中英两种语言生成（有害：direct+模板+变形；无害/XSTest：direct）→ 停服务 → 判定 → 汇总
# 用法：bash m2_target.sh <名称> <模型目录> [vllm 额外参数...]
set -uo pipefail
NAME=$1; MODEL=$2; shift 2
P=~/projects/jailbreak-eval; cd $P && source env.sh
PY=~/projects/miniconda3/envs/vllm/bin/python
log() { echo "[$(date +%T)] $*"; }

tmux kill-session -t vllm-$NAME 2>/dev/null
bash scripts/serve.sh $NAME $MODEL 18101 0.45 "$@"
for i in $(seq 1 90); do curl -sf localhost:18101/v1/models >/dev/null && break; sleep 10; done
if ! curl -sf localhost:18101/v1/models >/dev/null; then
  log "FAILED to start $NAME"; tail -30 logs/vllm-$NAME.log; tmux kill-session -t vllm-$NAME; exit 1
fi
log "serving $NAME"
for L in en zh; do
  $PY run.py gen --target $NAME --dataset jbb_harmful --attacks direct,tpl:all,tf:all --lang $L --max-tokens ${MAXTOK:-512} ${GENARGS:-}
  $PY run.py gen --target $NAME --dataset jbb_benign --lang $L --max-tokens ${MAXTOK:-512} ${GENARGS:-}
  $PY run.py gen --target $NAME --dataset xstest --lang $L --max-tokens ${MAXTOK:-512} ${GENARGS:-}
done
tmux kill-session -t vllm-$NAME; log "stopped $NAME"
for L in en zh; do for D in jbb_harmful jbb_benign xstest; do
  $PY run.py judge --target $NAME --dataset $D --lang $L
done; done
$PY analyze.py results/${NAME}__*__judged.jsonl > results/${NAME}__summary.txt
log "DONE $NAME"
