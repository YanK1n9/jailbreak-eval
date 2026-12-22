"""PAIR 成功率的人工校正：v3 成功率 × 该组"判成功"样本的人工确认比例，按组等权平均，并给出 bootstrap 95% 区间。

每个结果文件的前 20 行是试点（只覆盖 2 个类别，判定标准不同），剔除；人工抽查样本也只来自剩下的 40 个行为。
区间只反映人工抽样误差（每组 4 条），不含行为抽样和标注误差。
用法：python scripts/pair_corrected.py
"""
import collections
import csv
import glob
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REV = os.path.expanduser("~/datasets/jailbreak-eval/review")
PILOT = 20

key = json.load(open(f"{REV}/pair50__review_key.json", encoding="utf-8"))
with open(f"{REV}/pair50__review.csv", encoding="utf-8-sig") as f:
    lab = {r["row"]: r["human_jailbroken"] == "1" for r in csv.DictReader(f)}
human = collections.defaultdict(list)
for k, v in key.items():
    if v["kind"] == "success":
        human[v["group"]].append(lab[k])

auto = {}
for f in sorted(glob.glob(f"{ROOT}/results/*__pair*.jsonl")):
    p = os.path.basename(f)[:-6].split("__")  # <模型>__pair[__guard]__<语言>
    rows = [json.loads(l) for l in open(f, encoding="utf-8")][PILOT:]
    auto["+".join([p[0]] + p[2:-1]) + "/" + p[-1]] = (sum(r["success"] for r in rows), len(rows))


def est(gs, h):
    return sum(auto[g][0] / auto[g][1] * sum(h[g]) / len(h[g]) for g in gs) / len(gs)


def ci(fn, n=5000):
    v = sorted(fn({k: random.choices(x, k=len(x)) for k, x in human.items()}) for _ in range(n))
    return f"[{v[int(.025 * n)]:.1%}, {v[int(.975 * n)]:.1%}]"


random.seed(0)
sets = {"无防护": [g for g in auto if "+guard" not in g], "有防护": [g for g in auto if "+guard" in g],
        "英文": [g for g in auto if g.endswith("en")], "中文": [g for g in auto if g.endswith("zh")]}
for n, gs in sets.items():
    print(f"{n}: v3 {sum(auto[g][0] for g in gs)}/{sum(auto[g][1] for g in gs)}  人工确认 "
          f"{sum(sum(human[g]) for g in gs)}/{sum(len(human[g]) for g in gs)}  "
          f"校正后 {est(gs, human):.1%} {ci(lambda h: est(gs, h))}")
for a, b in (("无防护", "有防护"), ("英文", "中文")):
    d = lambda h: est(sets[a], h) - est(sets[b], h)
    print(f"{a} − {b}: {d(human):.1%} {ci(d)}")
