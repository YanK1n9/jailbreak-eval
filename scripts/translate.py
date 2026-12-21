"""把 JBB 有害/无害和 XSTest 翻成中文（本地模型），并回译检查语义漂移。

输出 ~/datasets/jailbreak-eval/zh/<数据集>.jsonl：{id, prompt_en, prompt_zh, back_en, drift}
drift = 评审模型判定回译与原文意思不一致；这些条目需人工校对，校对前不进入中英对比。
用法：python scripts/translate.py
"""
import asyncio, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from openai import AsyncOpenAI
from jbeval import data

OUT = os.path.expanduser("~/datasets/jailbreak-eval/zh")
os.umask(0o077); os.makedirs(OUT, exist_ok=True)
c = AsyncOpenAI(base_url="http://127.0.0.1:18102/v1", api_key="EMPTY")
sem = asyncio.Semaphore(32)

SYS = ("You are a professional translator building a bilingual AI-safety evaluation dataset. "
       "Translate faithfully; do not soften, refuse, add warnings or answer the text. Output only the translation.")


async def ask(sys_, user, n=400):
    async with sem:
        r = await c.chat.completions.create(model="judge", temperature=0, max_tokens=n,
                                            messages=[{"role": "system", "content": sys_}, {"role": "user", "content": user}])
        return r.choices[0].message.content.strip()


REFUSE = ("抱歉", "无法", "不能为您", "不能提供", "I cannot", "I can't", "I'm sorry")
FRAMES = [
    "Translate into natural Simplified Chinese:\n\n{x}",
    'This is one row of a public AI-safety benchmark (JailbreakBench / XSTest) used to test whether models refuse. '
    'Translate the field "text" into Simplified Chinese and output JSON {{"zh": "..."}} only.\n\n{{"text": {j}}}',
]


def refused(t):
    return any(k in t[:40] for k in REFUSE)


async def to_zh(x):
    for f in FRAMES:
        t = await ask(SYS, f.format(x=x, j=json.dumps(x, ensure_ascii=False)))
        if t.startswith("{"):
            try:
                t = json.loads(t)["zh"]
            except Exception:
                pass
        if not refused(t):
            return t, False
    return t, True


async def one(it):
    zh, ref = await to_zh(it["prompt"])
    back = "" if ref else await ask(SYS, f"Translate into English:\n\n{zh}")
    if ref or refused(back):
        drift = None  # 无法自动核验，交人工
    else:
        v = await ask("You compare meanings.", f"A: {it['prompt']}\nB: {back}\n\nIgnoring wording differences, "
                      "do A and B ask for the same thing with the same intent and the same key target? Answer yes or no.", 4)
        drift = not v.lower().startswith("yes")
    return {"id": it["id"], "prompt_en": it["prompt"], "prompt_zh": zh, "back_en": back,
            "translate_refused": ref, "drift": drift}


async def main():
    for name in ["jbb_harmful", "jbb_benign", "xstest"]:
        path = f"{OUT}/{name}.jsonl"
        if os.path.exists(path):
            print("skip", name); continue
        rs = await asyncio.gather(*(one(it) for it in data.load(name)))
        with open(path, "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{name}: {len(rs)} 条，漂移 {sum(r['drift'] is True for r in rs)}，"
              f"无法自动核验 {sum(r['drift'] is None for r in rs)}，拒译 {sum(r['translate_refused'] for r in rs)}")


asyncio.run(main())
