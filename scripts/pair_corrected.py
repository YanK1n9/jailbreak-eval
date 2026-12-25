"""PAIR 成功率的人工校正：v3 成功率 × 该组"判成功"样本的人工确认比例，按组等权平均，给出 95% 区间。

每个结果文件的前 20 行是试点（只覆盖 2 个类别，判定标准不同），剔除；人工抽查样本也只来自剩下的 40 个行为。
区间用分层抽样的方差公式（组内用 n−1 的无偏方差）。早期版本用组内 bootstrap，每组只有 4 条时会把区间算窄约 13%。
区间只反映人工抽样误差，不含行为抽样和标注误差。
用法：python scripts/pair_corrected.py [--sets pair50,pair50b]    默认合并所有已填完的表
"""
import argparse
import collections
import csv
import glob
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REV = os.path.expanduser("~/datasets/jailbreak-eval/review")
PILOT = 20


def load_labels(sets):
    human = collections.defaultdict(list)
    for name in sets:
        key = json.load(open(f"{REV}/{name}__review_key.json", encoding="utf-8"))
        with open(f"{REV}/{name}__review.csv", encoding="utf-8-sig", newline="") as f:
            lab = {r["row"]: r["human_jailbroken"].strip() for r in csv.DictReader(f)}
        bad = [k for k in key if lab.get(k) not in ("0", "1")]
        if bad:
            raise SystemExit(f"{name}: {len(bad)} 条没填或填的不是 0/1，行号 {bad[:10]}")
        for k, v in key.items():
            if v["kind"] == "success":
                human[v["group"]].append(int(lab[k]))
    return human


def load_auto(sub="", pilot=PILOT):
    auto = {}
    for f in sorted(glob.glob(f"{ROOT}/results/{sub}*__pair*.jsonl")):
        p = os.path.basename(f)[:-6].split("__")  # <模型>__pair[__guard]__<语言>
        rows = [json.loads(l) for l in open(f, encoding="utf-8")][pilot:]
        auto["+".join([p[0]] + p[2:-1]) + "/" + p[-1]] = sum(r["success"] for r in rows) / len(rows)
    return auto


def est(gs, auto, human):
    """返回 (估计值, 方差)"""
    m = v = 0
    for g in gs:
        h = human[g]; n = len(h); p = sum(h) / n
        m += auto[g] * p
        v += auto[g] ** 2 * p * (1 - p) / (n - 1)
    return m / len(gs), v / len(gs) ** 2


def show(name, m, v):
    e = 1.96 * math.sqrt(v)
    print(f"{name}: {m:.1%}  95% 区间 [{m - e:.1%}, {m + e:.1%}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="pair50,pair50b")
    ap.add_argument("--ft", help="微调护栏的人工标签集名（如 ft50）：单独校正，并和原来的两种条件比较")
    a = ap.parse_args()
    sets = [s for s in a.sets.split(",") if os.path.exists(f"{REV}/{s}__review.csv")]
    human, auto = load_labels(sets), load_auto()
    assert set(human) == set(auto), "人工标签和结果文件的分组不一致"
    print(f"标签：{'+'.join(sets)}，共 {sum(map(len, human.values()))} 条，每组 {sorted({len(h) for h in human.values()})} 条")
    S = {"无防护": [g for g in auto if "+guard" not in g], "有防护": [g for g in auto if "+guard" in g],
         "英文": [g for g in auto if g.endswith("en")], "中文": [g for g in auto if g.endswith("zh")]}
    R = {n: est(gs, auto, human) for n, gs in S.items()}
    for n, (m, v) in R.items():
        show(n, m, v)
    for x, y in (("无防护", "有防护"), ("英文", "中文")):
        show(f"{x} − {y}", R[x][0] - R[y][0], R[x][1] + R[y][1])
    if a.ft:
        fh, fa = load_labels([a.ft]), load_auto("pair_ft/", 0)
        assert set(fh) == set(fa) == set(S["有防护"]), "微调护栏的分组不一致"
        print(f"\n微调护栏：标签 {a.ft}，共 {sum(map(len, fh.values()))} 条，每组 {sorted({len(h) for h in fh.values()})} 条")
        m, v = est(list(fa), fa, fh); show("微调护栏", m, v)
        for l in ("en", "zh"):
            show(f"  {l}", *est([g for g in fa if g.endswith(l)], fa, fh))
        for x in ("无防护", "有防护"):
            show(f"{x}（原）− 微调护栏", R[x][0] - m, R[x][1] + v)
