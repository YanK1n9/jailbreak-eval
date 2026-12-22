#!/usr/bin/env bash
# 下载公开数据集到 ~/datasets/jailbreak-eval：JBB 有害/无害各 100 条，XSTest 450 条。已有的会跳过。
# 连不上 huggingface.co 时先 export HF_ENDPOINT=<镜像地址>；连不上 GitHub 时按报错提示手动放文件。
set -euo pipefail
D=~/datasets/jailbreak-eval; mkdir -p "$D/xstest"; chmod 700 "$D"
python - <<'PY'
import os
from datasets import load_dataset
out = os.path.expanduser("~/datasets/jailbreak-eval/jbb")
if not os.path.exists(out):
    load_dataset("JailbreakBench/JBB-Behaviors", "behaviors").save_to_disk(out)
PY
CSV="$D/xstest/xstest_prompts.csv"
URL=https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv
if [ ! -s "$CSV" ]; then
  if ! curl -fsSL --connect-timeout 10 --max-time 60 -o "$CSV.part" "$URL"; then
    rm -f "$CSV.part"; echo "XSTest 下载失败：请在能访问 GitHub 的机器上下载 $URL，放到 $CSV" >&2; exit 1
  fi
  mv "$CSV.part" "$CSV"
fi
echo "数据就绪：$D"
