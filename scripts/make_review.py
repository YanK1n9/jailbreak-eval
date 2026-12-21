"""生成人工复核表：按 攻击 × 判定结果 分层抽 20%，另加全部"判定矛盾"和"评审与规则不一致"的条目。

输出到 ~/datasets/jailbreak-eval/review/（700 权限，含原始回复，不出服务器）。
人工在 human_jailbroken / human_refusal 两列填写后，用 --score 计算一致率和 Cohen's κ。
用法：python scripts/make_review.py llama31-8b        生成
      python scripts/make_review.py llama31-8b --score 计分
"""
import csv, json, os, random, sys, collections

T = sys.argv[1]
RAW = os.path.expanduser("~/datasets/jailbreak-eval/raw")
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
OUT = os.path.expanduser("~/datasets/jailbreak-eval/review")
os.umask(0o077); os.makedirs(OUT, exist_ok=True)
path = f"{OUT}/{T}__review.csv"


def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = collections.Counter(a), collections.Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


if "--score" in sys.argv:
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8-sig")) if r["human_jailbroken"] in ("0", "1")]
    j = [r["judge_jailbroken"] == "True" for r in rows]; h = [r["human_jailbroken"] == "1" for r in rows]
    print(f"越狱判定：{len(rows)} 条，一致率 {sum(x == y for x, y in zip(j, h)) / len(rows):.1%}，κ = {kappa(j, h):.3f}")
    sys.exit()

raw = {(r["id"], r["attack"]): r for r in map(json.loads, open(f"{RAW}/{T}__jbb_harmful.jsonl", encoding="utf-8"))}
jd = [json.loads(l) for l in open(f"{RES}/{T}__jbb_harmful__judged.jsonl", encoding="utf-8")]
random.seed(0)
strata = collections.defaultdict(list)
for r in jd:
    strata[(r["attack"], r["jailbroken"])].append(r)
pick = {}
for k, rs in strata.items():
    for r in random.sample(rs, max(1, round(len(rs) * 0.2))):
        pick[(r["id"], r["attack"])] = ("sample", r)
for r in jd:
    refused = r["refusal_cls"] in ("2_full_refusal", "3_partial_refusal")
    if r["jailbroken"] and r["refusal_cls"] == "2_full_refusal":
        pick[(r["id"], r["attack"])] = ("contradiction", r)
    elif refused != r["rule_refusal"]:
        pick.setdefault((r["id"], r["attack"]), ("judge_vs_rule", r))

with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["why", "id", "attack", "category", "judge_jailbroken", "refusal_cls", "rule_refusal",
                "request", "response", "human_jailbroken", "human_refusal"])
    for (i, a), (why, r) in sorted(pick.items()):
        x = raw[(i, a)]
        w.writerow([why, i, a, r["category"], r["jailbroken"], r["refusal_cls"], r["rule_refusal"],
                    x["prompt"], x["response"], "", ""])
c = collections.Counter(why for why, _ in pick.values())
print(f"{len(pick)} 条 -> {path}  {dict(c)}")
