#!/usr/bin/env bash
# M1 全量判定
set -euo pipefail
cd ~/projects/jailbreak-eval && source env.sh
PY=~/projects/miniconda3/envs/vllm/bin/python
T=${1:-llama31-8b}
for D in jbb_harmful jbb_benign xstest; do $PY run.py judge --target $T --dataset $D; done
$PY analyze.py results/${T}__*__judged.jsonl | tee results/${T}__m1_summary.txt
echo JUDGE DONE
