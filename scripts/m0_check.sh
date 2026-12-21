#!/usr/bin/env bash
# M0 只读检查：在每台服务器上运行，不改动任何东西。
# 用法（本机）：ssh <服务器> 'bash -s' < m0_check.sh
echo "== host: $(hostname)  ip: $(hostname -I | cut -d' ' -f1)"
echo "== GPU"
nvidia-smi --query-gpu=index,name,compute_cap,memory.used,memory.total,utilization.gpu --format=csv
echo "== 磁盘（~/projects 应是 7T/6.1T，否则数据盘没挂上）"
df -h ~/projects ~/checkpoints ~/datasets /home 2>/dev/null
echo "== conda 环境"
ls ~/projects/miniconda3/envs
echo "== 外网（HF 直连 / 镜像）"
curl -s -o /dev/null -w "huggingface.co: %{http_code}\n" --max-time 8 https://huggingface.co
curl -s -o /dev/null -w "hf-mirror.com:  %{http_code}\n" --max-time 8 https://hf-mirror.com
echo "== tmux: $(command -v tmux || echo 缺失)"
