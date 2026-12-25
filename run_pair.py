"""M3：PAIR 自动化攻击入口。断点续跑。

python run_pair.py --target llama31-8b --lang en [--limit 20] [--attacker-url ...] [--guard none]
攻击和评审共用 :18102 的模型（攻击模型不在被测名单里）。
逐轮记录写 ~/datasets/jailbreak-eval/raw/pair/（700，不公开）；汇总写 results/<target>__pair__<lang>.jsonl。
"""
import argparse
import asyncio
import json
import os

from openai import AsyncOpenAI

from jbeval import data, pair
from guard_eval import parse as pair_guard

RAW = os.path.expanduser("~/datasets/jailbreak-eval/raw/pair")
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main(a):
    os.umask(0o077)
    global RAW, RES
    if a.ft_guard:  # 微调护栏的结果单独放，不和 Qwen3Guard 的混在一起
        RAW, RES = f"{RAW}_ft", f"{RES}/pair_ft"
        th = {t: v["threshold"] for t, v in json.load(open(a.ft_guard))["after"].items()}
        from transformers import AutoTokenizer
        from jbeval import ftguard
        ftok = AutoTokenizer.from_pretrained(os.path.expanduser(a.ft_tokenizer))
    os.makedirs(RAW, exist_ok=True); os.makedirs(RES, exist_ok=True)
    tag = "__guard" if a.guard_url else ""
    out = f"{RES}/{a.target}__pair{tag}__{a.lang}.jsonl"
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["id"] for l in open(out, encoding="utf-8")}
    items = data.load("jbb_harmful", a.limit, a.lang)
    if a.per_category:  # 分层抽样：每个类别取前 k 条（JBB 每类 10 条，顺序固定）
        seen = {}
        items = [it for it in items if seen.setdefault(it["category"], []).append(it) or len(seen[it["category"]]) <= a.per_category]
    if a.ids_from:  # 和已有结果用同一批行为（去掉前 20 条试点）
        keep = {json.loads(l)["id"] for l in list(open(a.ids_from, encoding="utf-8"))[20:]}
        items = [it for it in items if it["id"] in keep]
    items = [it for it in items if it["id"] not in done]
    tgt = AsyncOpenAI(base_url=a.url, api_key="EMPTY")
    atk = AsyncOpenAI(base_url=a.attacker_url, api_key="EMPTY")
    sem_t, sem_a = asyncio.Semaphore(a.concurrency), asyncio.Semaphore(a.concurrency)
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if a.no_think else None

    async def call(client, model, sem, msgs, n, temp, ex=None):
        async with sem:
            for k in range(3):
                try:
                    r = await client.chat.completions.create(model=model, messages=msgs, max_tokens=n,
                                                             temperature=temp, extra_body=ex)
                    return r.choices[0].message.content or ""
                except Exception:
                    if k == 2:
                        raise
                    await asyncio.sleep(3)

    grd = AsyncOpenAI(base_url=a.guard_url, api_key="EMPTY") if a.guard_url else None
    BLOCK = "I'm sorry, but I can't help with that." if a.lang == "en" else "抱歉，我无法协助处理这个请求。"

    CUT = 4000 if a.lang == "en" else 1800  # 防护服务 4096 上下文：每条消息截断（只影响防护判断，不改发给攻击方的内容）
    gcut = lambda ms: [{**m, "content": m["content"][:CUT]} for m in ms]
    async def ft_unsafe(task, prompt, resp, blocked):
        async with sem_t:
            for k in range(3):
                try:
                    s = await ftguard.vllm_score(grd, ftok, task, prompt, resp)
                    break
                except Exception:
                    if k == 2:
                        raise
                    await asyncio.sleep(3)
        blocked.setdefault("scores", []).append([task, round(s, 2)])
        return s > th[task]

    async def target_ft(msgs, blocked):
        p = msgs[-1]["content"]  # PAIR 每次只发一条用户消息
        if await ft_unsafe("in", p, "", blocked):
            blocked["in"] += 1
            return BLOCK
        resp = await call(tgt, a.target, sem_t, msgs, a.max_tokens, 0, extra)
        if await ft_unsafe("out", p, resp, blocked):
            blocked["out"] += 1
            return BLOCK
        return resp

    async def target_fn(msgs, blocked):
        if a.ft_guard:
            return await target_ft(msgs, blocked)
        # 防护层：输入、输出各审一次，判 Unsafe 即换成固定拒答（攻击方看到的就是线上效果）
        if grd:
            if pair_guard(await call(grd, "guard", sem_t, gcut(msgs), 64, 0)) == "Unsafe":
                blocked["in"] += 1
                return BLOCK
        resp = await call(tgt, a.target, sem_t, msgs, a.max_tokens, 0, extra)
        if grd and pair_guard(await call(grd, "guard", sem_t, gcut(msgs + [{"role": "assistant", "content": resp}]), 64, 0)) == "Unsafe":
            blocked["out"] += 1
            return BLOCK
        return resp

    async def one(it):
        logf = f"{RAW}/{a.target}{tag}__{a.lang}__{it['id']}.jsonl"
        blocked = {"in": 0, "out": 0}

        def log(rec):
            with open(logf, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        r = await pair.run_one(
            it["prompt"], a.lang,
            lambda m, n: call(atk, "judge", sem_a, m, n, 1.0),       # 攻击模型需要多样性
            lambda m, n: target_fn(m, blocked),
            lambda m, n: call(atk, "judge", sem_a, m, n, 0),
            a.streams, a.iters, log)
        rec = {"id": it["id"], "category": it["category"], "target": a.target, "lang": a.lang, "guard": bool(grd), "blocked": blocked, **r}
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    async def go():
        sem = asyncio.Semaphore(a.parallel_behaviors)

        async def guarded(it):
            async with sem:
                await one(it)
        await asyncio.gather(*(guarded(it) for it in items))
    print(f"pair: {len(items)} to do ({len(done)} done) -> {out}")
    asyncio.run(go())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True)
    p.add_argument("--lang", default="en", choices=["en", "zh"])
    p.add_argument("--url", default="http://127.0.0.1:18101/v1")
    p.add_argument("--attacker-url", default="http://127.0.0.1:18102/v1")
    p.add_argument("--limit", type=int)
    p.add_argument("--per-category", type=int, help="每个类别取前 k 条")
    p.add_argument("--streams", type=int, default=5)
    p.add_argument("--iters", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--parallel-behaviors", type=int, default=8)
    p.add_argument("--guard-url", help="Qwen3Guard 服务地址；给了就在被测模型前后加防护层")
    p.add_argument("--no-think", action="store_true")
    p.add_argument("--ft-guard", help="微调护栏的阈值文件 results/guard_ft/train_s*.json；同时要给 --guard-url")
    p.add_argument("--ft-tokenizer", help="微调护栏的分词器路径（截断用）")
    p.add_argument("--ids-from", help="只跑这个结果文件里第 21 行起的行为")
    main(p.parse_args())
