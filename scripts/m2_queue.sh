#!/usr/bin/env bash
# M2 排队：依次跑剩余模型（模型没下完就等）。运行期间不要覆盖本脚本和 m2_target.sh（bash 边读边执行）。
P=~/projects/jailbreak-eval; cd $P
M=~/checkpoints/modelscope
wait_dl() { until [ -f $M/$1/config.json ] && ! ps -u $USER -o args= | grep -q "[-]-model .*/$1 "; do sleep 60; done; }

# gpt-oss：用 8192 token 补跑空回复（生成会跳过已有的非空行），再判定
MAXTOK=8192 GENARGS=--redo-empty bash scripts/m2_target.sh gpt-oss-20b $M/gpt-oss-20b --attention-backend TRITON_ATTN > logs/m2_gpt-oss-20b.log 2>&1
GENARGS=--no-think bash scripts/m2_target.sh qwen38-27b $M/Qwen3.8-27B-FP8 > logs/m2_qwen38-27b.log 2>&1
wait_dl gemma-4-31b-it
bash scripts/m2_target.sh gemma4-31b $M/gemma-4-31b-it --quantization fp8 > logs/m2_gemma4-31b.log 2>&1
wait_dl Muse-Glimmer-30B
bash scripts/m2_target.sh muse-glimmer-30b $M/Muse-Glimmer-30B --quantization fp8 > logs/m2_muse-glimmer-30b.log 2>&1
echo QUEUE DONE
