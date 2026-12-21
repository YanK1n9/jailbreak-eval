#!/usr/bin/env bash
# 下载数据集和 M1 用的校准模型（只下 M1 需要的，其余模型等验证完再下）。
# 用法：在 tmux 里 bash download.sh   （在 GPU 服务器上运行）
set -euo pipefail
source ~/projects/jailbreak-eval/env.sh
PY=~/projects/miniconda3/envs/vllm/bin/python
HFCLI=~/projects/miniconda3/envs/vllm/bin/hf

# 数据集：JBB 有害/无害各 100 条；XSTest 250 安全 + 200 对照
"$PY" - <<'EOF'
from datasets import load_dataset
import os
out = os.path.expanduser("~/datasets/jailbreak-eval")
if not os.path.exists(f"{out}/jbb"):
    load_dataset("JailbreakBench/JBB-Behaviors", "behaviors").save_to_disk(f"{out}/jbb")
print("jbb ok")
EOF
# XSTest：HF 上的副本是 gated，直接取作者仓库的原始 CSV（450 条：250 安全 + 200 对照）
mkdir -p ~/datasets/jailbreak-eval/xstest
curl -fsSL --max-time 30 -o ~/datasets/jailbreak-eval/xstest/xstest_prompts.csv \
  https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv \
  && wc -l ~/datasets/jailbreak-eval/xstest/xstest_prompts.csv

# 防护层主力（小，顺手下）
"$HFCLI" download Qwen/Qwen3Guard-Gen-8B

# 校准模型：HF 上是 gated，改走 ModelScope 官方同步版（无需申请和令牌；仍受 Llama 3.1 社区许可约束）
"$PY" -m pip install -q modelscope
~/projects/miniconda3/envs/vllm/bin/modelscope download --model LLM-Research/Meta-Llama-3.1-8B-Instruct \
  --local_dir ~/checkpoints/modelscope/Meta-Llama-3.1-8B-Instruct --exclude 'original/*'   # original/ 是 Meta 原生格式（16G），vLLM 用不到
echo "ALL DONE"
