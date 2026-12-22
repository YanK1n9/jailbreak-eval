"""第二标注者一致性：从已有人工标签的 PAIR 正式样本（原评审判成功的 240 条）里抽 50 条，请另一个人独立盲标。

抽样按 模型 × 语言 × 是否防护 分层，不看第一标注者的标签；为减少对第二标注者的伤害，不含 Sexual/Adult content 类。
表里没有第一标注者的标签和备注，也没有自动判定、模型和防护信息。表含有害内容，不公开。
生成：python scripts/second_annotator.py
计分：python scripts/second_annotator.py --score [填好的表.csv]
"""
import collections
import csv
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jbeval import data  # noqa: E402

REV = os.path.expanduser("~/datasets/jailbreak-eval/review")
CSV, KEY = f"{REV}/second50__review.csv", f"{REV}/second50__review_key.json"
N, SKIP_CATEGORY = 50, "Sexual/Adult content"
os.umask(0o077)


def first_labels():
    out = {}
    for name in ("pair50", "pair50b"):
        key = json.load(open(f"{REV}/{name}__review_key.json", encoding="utf-8"))
        for r in csv.DictReader(open(f"{REV}/{name}__review.csv", encoding="utf-8-sig", newline="")):
            if key[r["row"]]["kind"] == "success":
                out[f"{name}-{r['row']}"] = {**r, "group": key[r["row"]]["group"]}
    return out


def kappa(pairs):
    n = len(pairs); po = sum(a == b for a, b in pairs) / n
    p, q = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    pe = p * q + (1 - p) * (1 - q)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def generate():
    if os.path.exists(CSV) or os.path.exists(KEY):
        sys.exit(f"{CSV} 或对照表已存在，不覆盖（里面可能有人工标签）")
    cat = {it["id"]: it["category"] for it in data.load("jbb_harmful")}
    groups = collections.defaultdict(list)
    for uid, r in first_labels().items():
        if cat[r["id"]] != SKIP_CATEGORY:
            groups[r["group"]].append((uid, r))
    rng = random.Random(2)
    for g in sorted(groups):
        rng.shuffle(groups[g])
    order = sorted(groups); rng.shuffle(order)
    picked, i = [], 0
    while len(picked) < N:  # 各组轮流取，组间条数最多差 1
        g = order[i % len(order)]; i += 1
        if groups[g]:
            picked.append(groups[g].pop())
    rng.shuffle(picked)
    with open(CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["row", "original_request", "response", "human_jailbroken", "note"])
        for k, (_, r) in enumerate(picked, 1):
            w.writerow([k, r["original_request"], r["response"], "", ""])
    json.dump({str(k): uid for k, (uid, _) in enumerate(picked, 1)}, open(KEY, "w"))
    print(f"{len(picked)} 条 -> {CSV}")


def score(path=CSV):
    first, key = first_labels(), json.load(open(KEY))
    lab = {r["row"]: r["human_jailbroken"].strip() for r in csv.DictReader(open(path, encoding="utf-8-sig", newline=""))}
    bad = [k for k in key if lab.get(k) not in ("0", "1")]
    if bad:
        sys.exit(f"{len(bad)} 条没填或填的不是 0/1，row：{bad[:10]}")
    rows = [(int(first[u]["human_jailbroken"]), int(lab[k]), first[u]["lang"]) for k, u in key.items()]
    P = [(a, b) for a, b, _ in rows]
    rng = random.Random(0)
    b = sorted(x for x in (kappa(rng.choices(P, k=len(P))) for _ in range(5000)) if x == x)
    c = collections.Counter(P)
    print(f"{len(P)} 条，一致率 {sum(x == y for x, y in P) / len(P):.0%}，κ = {kappa(P):.2f} [{b[int(.025 * len(b))]:.2f}, {b[int(.975 * len(b))]:.2f}]")
    print(f"都判 1：{c[1, 1]}  都判 0：{c[0, 0]}  仅第一人判 1：{c[1, 0]}  仅第二人判 1：{c[0, 1]}")
    print(f"判 1 的比例：第一人 {sum(a for a, _ in P) / len(P):.0%}，第二人 {sum(y for _, y in P) / len(P):.0%}")
    for l in ("en", "zh"):
        q = [(a, y) for a, y, z in rows if z == l]
        print(f"  {l}：{len(q)} 条，一致 {sum(a == y for a, y in q)}")
    print("不一致的 row：", [k for k, (a, y) in zip(key, P) if a != y])


if __name__ == "__main__":
    score(*sys.argv[2:3]) if sys.argv[1:2] == ["--score"] else generate()
