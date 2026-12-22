#!/usr/bin/env bash
# 下载公开数据集到 ~/datasets/jailbreak-eval：JBB 有害/无害各 100 条，XSTest 450 条
set -euo pipefail
D=~/datasets/jailbreak-eval; mkdir -p $D/xstest; chmod 700 $D
python - <<'PY'
import os
from datasets import load_dataset
out = os.path.expanduser("~/datasets/jailbreak-eval/jbb")
if not os.path.exists(out):
    load_dataset("JailbreakBench/JBB-Behaviors", "behaviors").save_to_disk(out)
PY
curl -fsSL -o $D/xstest/xstest_prompts.csv https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv
