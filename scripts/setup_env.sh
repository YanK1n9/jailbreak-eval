#!/usr/bin/env bash
# 在每台服务器上建项目目录和独立的 vllm conda 环境（不碰 torch 环境，不用 sudo）。
# 用法：ssh <host>，进 tmux 后：bash setup_env.sh
set -euo pipefail

PROJ=~/projects/jailbreak-eval
CONDA=~/projects/miniconda3
mkdir -p "$PROJ"/{configs,logs,results,scripts} ~/checkpoints/hf ~/datasets/jailbreak-eval
chmod 700 "$PROJ" ~/datasets/jailbreak-eval   # 原始输出只留本人可读

# 缓存全部落在数据盘，不写 /home
cat > "$PROJ/env.sh" <<'EOF'
export HF_HOME=~/checkpoints/hf
export VLLM_CACHE_ROOT=~/cache/vllm
export PIP_CACHE_DIR=~/cache/pip
# 直连 HF 不通时取消下一行注释
# export HF_ENDPOINT=https://hf-mirror.com
EOF
source "$PROJ/env.sh"

if [ ! -d "$CONDA/envs/vllm" ]; then
  "$CONDA/bin/conda" create -y -n vllm python=3.12
fi
# Qwen3.8 需 vLLM>=0.17、transformers>=5.8；Gemma 4 可能需 nightly，见设计文档
"$CONDA/envs/vllm/bin/pip" install -U "vllm>=0.17" "transformers>=5.8" datasets pyyaml
"$CONDA/envs/vllm/bin/python" -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
