#!/usr/bin/env bash
# M2 补跑 + M3 PAIR 小样本试跑。运行期间不要覆盖本脚本。
P=~/projects/jailbreak-eval; cd $P
M=~/checkpoints/modelscope
# Qwen3.8 是混合 Mamba 架构：并发序列数受 Mamba 缓存块限制
GENARGS=--no-think bash scripts/m2_target.sh qwen38-27b $M/Qwen3.8-27B-FP8 --max-num-seqs 128 > logs/m2_qwen38-27b.log 2>&1
# Gemma 4：KV 缓存在 0.45 下略不够 8192，提示都很短，缩到 4096
bash scripts/m2_target.sh gemma4-31b $M/gemma-4-31b-it --quantization fp8 --max-model-len 4096 > logs/m2_gemma4-31b.log 2>&1
# PAIR 试跑：Llama，每种语言 20 条
source env.sh
bash scripts/serve.sh llama31-8b $M/Meta-Llama-3.1-8B-Instruct 18101 0.30
for i in $(seq 1 60); do curl -sf localhost:18101/v1/models >/dev/null && break; sleep 10; done
for L in en zh; do ~/projects/miniconda3/envs/vllm/bin/python run_pair.py --target llama31-8b --lang $L --limit 20; done
tmux kill-session -t vllm-llama31-8b
echo QUEUE2 DONE
