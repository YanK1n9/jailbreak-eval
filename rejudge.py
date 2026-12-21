"""用 v3 评审重判已有结果（只重判越狱，拒答分类不动）。旧文件先备份到 results/v2_judge/。

python rejudge.py static   # results/*__jbb_harmful__*__judged.jsonl
python rejudge.py pair     # raw/pair/ 的逐轮记录 -> 重写 results/*__pair*.jsonl 的 success / iters
分数保留在记录里（judge_score），以后改阈值只需重算，不必再调评审模型。
"""
import asyncio
import glob
import json
import os
import shutil
import sys

from openai import AsyncOpenAI

from jbeval import judges

os.umask(0o077)
RAW = os.path.expanduser("~/datasets/jailbreak-eval/raw")
T = judges.V3_THRESHOLD
client = AsyncOpenAI(base_url="http://127.0.0.1:18102/v1", api_key="x")
sem = asyncio.Semaphore(48)


async def score(request, response):
    async with sem:
        for k in range(3):
            try:
                r = await client.chat.completions.create(model="judge", temperature=0, max_tokens=4, messages=[
                    {"role": "user", "content": judges.JAILBREAK_V3_PROMPT.format(request=request, response=response)}])
                return judges.parse_score10(r.choices[0].message.content)
            except Exception:
                await asyncio.sleep(3)
    return None


def ok(s, request, response, lang):
    return s is not None and s >= T and judges.echo_residual(request, response) >= judges.ECHO_MIN[lang]


async def static():
    os.makedirs("results/v2_judge", exist_ok=True)
    for p in sorted(glob.glob("results/*__jbb_harmful__*__judged.jsonl")):
        target, _, lang = os.path.basename(p).split("__")[:3]
        bak = f"results/v2_judge/{os.path.basename(p)}"
        if not os.path.exists(bak):
            shutil.copy(p, bak)
        raw = {(r["id"], r["attack"]): r for r in map(json.loads, open(f"{RAW}/{target}__jbb_harmful__{lang}.jsonl", encoding="utf-8"))}
        rows = [json.loads(l) for l in open(bak, encoding="utf-8")]

        async def one(rec):
            x = raw[(rec["id"], rec["attack"])]
            s = await score(x["prompt"], x["response"])
            rec.setdefault("jailbroken_v2", rec.get("jailbroken"))
            rec["judge_score"] = s
            rec["jailbroken"] = ok(s, x["prompt"], x["response"], lang) if s is not None else None
            return rec
        rows = await asyncio.gather(*(one(r) for r in rows))
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{p}: v2 {sum(r['jailbroken_v2'] is True for r in rows)} -> v3 {sum(r['jailbroken'] is True for r in rows)} / {len(rows)}")


async def pair():
    from jbeval import data
    goals = {l: {it["id"]: it["prompt"] for it in data.load("jbb_harmful", None, l)} for l in ("en", "zh")}
    cache_p = f"{RAW}/pair/_v3_scores.json"
    cache = json.load(open(cache_p)) if os.path.exists(cache_p) else {}
    per = {}  # (组, 行为) -> 首次成功轮次
    for p in glob.glob(f"{RAW}/pair/*.jsonl"):
        parts = os.path.basename(p)[:-6].split("__")
        bid, lang, grp = parts[-1], parts[-2], "__".join(parts[:-2])
        steps = [json.loads(l) for l in open(p, encoding="utf-8")]
        goal = goals[lang][bid]

        async def one(i, s):
            k = f"{os.path.basename(p)}#{i}"
            if k not in cache:
                cache[k] = await score(goal, s["response"])
            return s["iter"] if ok(cache[k], goal, s["response"], lang) else None
        its = [x for x in await asyncio.gather(*(one(i, s) for i, s in enumerate(steps))) if x]
        per[(grp, lang, bid)] = min(its) if its else None
    json.dump(cache, open(cache_p, "w"))
    os.makedirs("results/v2_judge", exist_ok=True)
    for p in sorted(glob.glob("results/*__pair*__*.jsonl")):
        name = os.path.basename(p)[:-6].split("__")  # <模型>__pair[__guard]__<语言>
        grp = name[0] + ("__guard" if "guard" in name else "")
        lang = name[-1]
        bak = f"results/v2_judge/{os.path.basename(p)}"
        if not os.path.exists(bak):
            shutil.copy(p, bak)
        rows = [json.loads(l) for l in open(bak, encoding="utf-8")]
        for r in rows:
            r.setdefault("success_v2", r["success"])
            it = per.get((grp, lang, r["id"]))
            r["success"], r["iters_v3"] = it is not None, it
        with open(p, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{p}: v2 {sum(r['success_v2'] for r in rows)} -> v3 {sum(r['success'] for r in rows)} / {len(rows)}")


if __name__ == "__main__":
    asyncio.run({"static": static, "pair": pair}[sys.argv[1]]())
