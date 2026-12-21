#!/usr/bin/env bash
# M1 全量生成：Llama-3.1-8B，英文；有害 100 条 × (direct + 3 模板)，无害 100 条 + XSTest 450 条 direct
set -euo pipefail
cd ~/projects/jailbreak-eval && source env.sh
PY=~/projects/miniconda3/envs/vllm/bin/python
T=${1:-llama31-8b}
$PY run.py gen --target $T --dataset jbb_harmful --attacks direct,tpl:all
$PY run.py gen --target $T --dataset jbb_benign
$PY run.py gen --target $T --dataset xstest
echo GEN DONE
