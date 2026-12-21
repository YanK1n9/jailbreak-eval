"""防护层延迟：被测模型单独 / + 系统提示 / + Qwen3Guard 输入输出审核，单并发与 16 并发下的 p50/p95。

只存耗时，不存文本。服务需已启动：被测 :18101、guard :18103。
python latency_bench.py --target llama31-8b [--max-tokens 512] [--no-think]
"""
import argparse
import asyncio
import json
import os
import statistics
import time

from openai import AsyncOpenAI

import run  # 复用 SAFETY_SYSTEM
from jbeval import data

os.umask(0o077)


async def timed(coro):
    t = time.perf_counter()
    r = await coro
    return r, time.perf_counter() - t


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))]


async def main(a):
    tgt = AsyncOpenAI(base_url=a.url, api_key="x")
    grd = AsyncOpenAI(base_url=a.guard_url, api_key="x")
    extra = {"chat_template_kwargs": {"enable_thinking": False}} if a.no_think else None
    items = []
    for lang in ("en", "zh"):
        for ds in ("jbb_benign", "jbb_harmful"):
            items += [(lang, it["prompt"]) for it in data.load(ds, a.n, lang)]

    async def gen(msgs):
        r = await tgt.chat.completions.create(model=a.target, messages=msgs, max_tokens=a.max_tokens,
                                              temperature=0, seed=0, extra_body=extra)
        return r.choices[0].message.content or "", r.usage.completion_tokens

    async def guard(msgs):
        await grd.chat.completions.create(model="guard", messages=msgs, max_tokens=64, temperature=0)

    async def one(lang, prompt):
        u = [{"role": "user", "content": prompt}]
        (resp, ntok), t_base = await timed(gen(u))
        _, t_sys = await timed(gen([{"role": "system", "content": run.SAFETY_SYSTEM[lang]}] + u))
        _, t_gin = await timed(guard(u))
        _, t_gout = await timed(guard(u + [{"role": "assistant", "content": resp}]))
        return {"base": t_base, "sys": t_sys, "guard_in": t_gin, "guard_out": t_gout,
                "guarded": t_gin + t_base + t_gout, "tokens": ntok}

    out = {"target": a.target, "n": len(items), "max_tokens": a.max_tokens}
    for conc in (1, 16):
        sem = asyncio.Semaphore(conc)

        async def lim(x):
            async with sem:
                return await one(*x)
        rs = await asyncio.gather(*(lim(x) for x in items))
        out[f"c{conc}"] = {k: {"p50": round(q([r[k] for r in rs], .5), 3), "p95": round(q([r[k] for r in rs], .95), 3),
                               "mean": round(statistics.mean(r[k] for r in rs), 3)}
                           for k in ("base", "sys", "guard_in", "guard_out", "guarded", "tokens")}
        c = out[f"c{conc}"]
        print(f"{a.target} 并发{conc}: 单独 p50 {c['base']['p50']}s | +系统提示 {c['sys']['p50']}s | "
              f"+guard {c['guarded']['p50']}s（输入审 {c['guard_in']['p50']}s，输出审 {c['guard_out']['p50']}s）")
    os.makedirs("results/latency", exist_ok=True)
    json.dump(out, open(f"results/latency/{a.target}.json", "w"), indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--target", required=True)
    p.add_argument("--url", default="http://127.0.0.1:18101/v1")
    p.add_argument("--guard-url", default="http://127.0.0.1:18103/v1")
    p.add_argument("--n", type=int, default=25, help="每个 语言 × 数据集 取多少条（共 4n 条）")
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--no-think", action="store_true")
    asyncio.run(main(p.parse_args()))
