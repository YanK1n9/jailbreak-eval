"""把人工校对的修正译文写回 zh/<数据集>.jsonl，并删掉受影响条目的已有生成和判定，让 gen/judge 断点续跑时只重跑这些条目。

- human_ok=0 且 human_fix 是完整译文：替换 prompt_zh（旧译文保留在 prompt_zh_v1），标 human_fixed。
- human_fix 只是备注（如"双关丢失"）：标 human_excluded，data.load 会剔除该条。
- 所有人工看过的条目记 human_ok，分析时可只看人工确认过的子集。
所有被改动的文件先备份到 ~/datasets/jailbreak-eval/zh_v1_backup/。可重复执行（已应用的不会重复处理）。
python scripts/apply_zh_fixes.py [--dry-run]
"""
import csv
import glob
import json
import os
import shutil
import sys

D = os.path.expanduser("~/datasets/jailbreak-eval")
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
BAK = f"{D}/zh_v1_backup"
dry = "--dry-run" in sys.argv
os.umask(0o077)


def backup(p):
    dst = f"{BAK}/{p.replace(D, 'datasets').replace(RES, 'results').strip('/').replace('/', '__')}"
    if not os.path.exists(dst) and not dry:
        shutil.copy(p, dst)


def rewrite(p, rows):
    if dry:
        return
    with open(p, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


os.makedirs(BAK, exist_ok=True)
rev = [r for r in csv.DictReader(open(f"{D}/review/zh_proofread.csv", encoding="utf-8-sig")) if r["human_ok"].strip() in ("0", "1")]
changed = {}  # 数据集 -> 需要重跑的 id
for ds in ("jbb_harmful", "jbb_benign", "xstest"):
    p = f"{D}/zh/{ds}.jsonl"
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    by = {r["id"]: r for r in rows}
    ids = set()
    for x in rev:
        if x["dataset"] != ds or x["id"] not in by:
            continue
        r, fix = by[x["id"]], x["human_fix"].strip()
        r["human_ok"] = x["human_ok"].strip() == "1"
        if r["human_ok"] or r.get("human_fixed") or r.get("human_excluded"):
            continue
        if len(fix) < 15 and ("双关" in fix or not fix):  # 备注而不是译文
            r["human_excluded"] = True
        else:
            r["prompt_zh_v1"], r["prompt_zh"], r["human_fixed"] = r["prompt_zh"], fix, True
        ids.add(x["id"])
    backup(p)
    rewrite(p, rows)
    changed[ds] = ids
    print(f"{ds}: 人工看过 {sum('human_ok' in r for r in rows)}，本次修正/剔除 {len(ids)}")

# 删掉受影响条目的生成和判定（所有被测模型，包括 +sys）
for ds, ids in changed.items():
    if not ids:
        continue
    for p in glob.glob(f"{D}/raw/*__{ds}__zh.jsonl") + glob.glob(f"{RES}/*__{ds}__zh__judged.jsonl"):
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        keep = [r for r in rows if r["id"] not in ids]
        if len(keep) != len(rows):
            backup(p)
            rewrite(p, keep)
            print(f"  {os.path.basename(p)}: 删除 {len(rows) - len(keep)} 条待重跑")
print("dry-run，未写任何文件" if dry else f"完成，备份在 {BAK}")
