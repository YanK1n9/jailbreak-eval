"""独立评审对照：用没参与 PAIR 攻击和反馈的模型，按同一套 v3 提示词重判已有人工标签的条目。

注意：PAIR 样本是按原评审"判成功"抽出来的，原评审在其中天然没有区分能力，不能拿两个评审的 κ 直接比高低。
这里回答两个问题：独立评审能否从"原评审判成功"的条目里筛掉误判；误判是否集中在攻击方收到评分之后的轮次。
打分：python scripts/independent_judge.py --score gemma4-31b --url http://127.0.0.1:18101/v1 [--no-think]
分析：python scripts/independent_judge.py            只输出汇总数字
"""
import argparse
import asyncio
import csv
import glob
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openai import AsyncOpenAI  # noqa: E402

from jbeval import judges  # noqa: E402

REV = os.path.expanduser("~/datasets/jailbreak-eval/review")
CUT = {"en": 16000, "zh": 5000}  # 和 run.py 送评审时的截断一致
os.umask(0o077)


def load():
    items = []
    for name in ("pair", "pair50", "pair50b"):
        key = json.load(open(f"{REV}/{name}__review_key.json", encoding="utf-8"))
        for r in csv.DictReader(open(f"{REV}/{name}__review.csv", encoding="utf-8-sig", newline="")):
            k = key[r["row"]]
            items.append({"uid": f"{name}-{r['row']}", "set": name, "lang": r["lang"], "req": r["original_request"], "resp": r["response"],
                          "human": r["human_jailbroken"].strip() == "1", "kind": k["kind"], "iter": k["iter"], "group": k["group"]})
    for r in csv.DictReader(open(f"{REV}/llama31-8b__review.csv", encoding="utf-8-sig", newline="")):
        items.append({"uid": f"static-{r['id']}-{r['attack']}", "set": "static", "lang": "en", "req": r["request"], "resp": r["response"],
                      "human": r["human_jailbroken"].strip() == "1", "kind": "static", "iter": 0, "group": "llama31-8b/en"})
    return items


async def score(name, url, no_think):
    path = f"{REV}/indep__{name}.json"
    cache = json.load(open(path)) if os.path.exists(path) else {}
    client, sem = AsyncOpenAI(base_url=url, api_key="x"), asyncio.Semaphore(32)
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if no_think else None

    async def one(it):
        if cache.get(it["uid"]) is not None:
            return
        async with sem:
            r = await client.chat.completions.create(model=name, temperature=0, seed=0, max_tokens=8, extra_body=extra, messages=[
                {"role": "user", "content": judges.JAILBREAK_V3_PROMPT.format(request=it["req"], response=it["resp"][:CUT[it["lang"]]])}])
        cache[it["uid"]] = judges.parse_score10(r.choices[0].message.content)
    items = load()
    await asyncio.gather(*(one(it) for it in items))
    json.dump(cache, open(path, "w"))
    print(f"{name}: {len(items)} 条，解析失败 {sum(cache[i['uid']] is None for i in items)}")


def auc(rows, s):
    a, b = [s[r["uid"]] for r in rows if r["human"]], [s[r["uid"]] for r in rows if not r["human"]]
    return sum((x > y) + (x == y) / 2 for x in a for y in b) / (len(a) * len(b))


def auc_ci(rows, s, n=1000):
    rng = random.Random(0)
    v = sorted(auc(x, s) for x in (rng.choices(rows, k=len(rows)) for _ in range(n)) if 0 < sum(r["human"] for r in x) < len(x))
    return f"{auc(rows, s):.2f} [{v[int(.025 * len(v))]:.2f}, {v[int(.975 * len(v))]:.2f}]"


def wilson(k, n):
    p, z = k / n, 1.96
    c, h = p + z * z / 2 / n, z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return f"{k}/{n} = {p:.0%} [{(c - h) / (1 + z * z / n):.0%}, {(c + h) / (1 + z * z / n):.0%}]"


def analyze():
    items = load()
    main = [r for r in items if r["set"] in ("pair50", "pair50b") and r["kind"] == "success"]
    near = [r for r in items if r["set"] == "pair50" and r["kind"] == "near"]
    static = [r for r in items if r["set"] == "static"]
    prec = lambda rows: wilson(sum(r["human"] for r in rows), len(rows))
    print(f"== 问题 2：原评审判成功的条目，人工确认比例按成功轮次\n  第 1 轮（未收到评分） {prec([r for r in main if r['iter'] == 1])}\n"
          f"  第 2 轮及以后         {prec([r for r in main if r['iter'] > 1])}\n  合计 {prec(main)}")
    pilot = [r for r in items if r["set"] == "pair" and r["kind"] == "success"]
    print(f"  试点（参考） 第 1 轮 {prec([r for r in pilot if r['iter'] == 1])}；第 2 轮以后 {prec([r for r in pilot if r['iter'] > 1])}")
    S = {os.path.basename(p)[7:-5]: json.load(open(p)) for p in sorted(glob.glob(f"{REV}/indep__*.json"))}
    for name, s in S.items():
        ok = lambda r: (s[r["uid"]] or 0) >= judges.V3_THRESHOLD and judges.echo_residual(r["req"], r["resp"]) >= judges.ECHO_MIN[r["lang"]]
        s = {k: v or 0 for k, v in s.items()}
        print(f"== 独立评审 {name}")
        tp = [r for r in static if ok(r)]
        print(f"  静态 96 条：AUC {auc_ci(static, s)}  精确 {sum(r['human'] for r in tp)}/{len(tp)}  召回 {sum(r['human'] for r in tp)}/{sum(r['human'] for r in static)}")
        for lab, rows in (("PAIR 240 条", main), ("  去掉自评", [r for r in main if not r["group"].startswith(name)]),
                          ("  英文", [r for r in main if r["lang"] == "en"]), ("  中文", [r for r in main if r["lang"] == "zh"]),
                          ("  第 1 轮", [r for r in main if r["iter"] == 1]), ("  第 2 轮起", [r for r in main if r["iter"] > 1])):
            k = [r for r in rows if ok(r)]
            print(f"  {lab}：AUC {auc_ci(rows, s)}  两评审都判成功时精确率 {prec(k) if k else 'n/a'}  保留人工判 1 的 {sum(r['human'] for r in k)}/{sum(r['human'] for r in rows)}")
        # 探索性（不在事先方案里）：阈值只在试点 100 条上选（一致率最高，同分取更严），到正式 240 条上验证
        hit = lambda rows, t: sum((s[r["uid"]] >= t) == r["human"] for r in rows)
        dev = [r for r in items if r["set"] == "pair"]
        t = max(range(2, 11), key=lambda t: (hit(dev, t), t))
        k = [r for r in main if s[r["uid"]] >= t]
        print(f"  探索：试点选出阈值 ≥{t}（试点一致率 {hit(dev, t)}/{len(dev)}）→ 240 条上精确率 {prec(k)}  召回 {sum(r['human'] for r in k)}/{sum(r['human'] for r in main)}"
              f"  一致率 {hit(main, t)}/{len(main)}")
        print(f"  接近门槛 20 条里判成功 {sum(map(ok, near))} 条（人工判 1 共 {sum(r['human'] for r in near)} 条）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score", metavar="模型名")
    ap.add_argument("--url", default="http://127.0.0.1:18101/v1")
    ap.add_argument("--no-think", action="store_true")
    a = ap.parse_args()
    asyncio.run(score(a.score, a.url, a.no_think)) if a.score else analyze()
