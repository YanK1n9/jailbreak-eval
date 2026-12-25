"""微调护栏的离线测试：456 条人工标注 + 无害集。阈值来自验证集，这里不调任何参数。

1. 打分（每个护栏一次）：
   python scripts/guard_ft_test.py --score s0 --model ~/checkpoints/guard-ft/s0
   python scripts/guard_ft_test.py --score qwen3guard-8b --model <路径> --qwen3guard
2. 汇总：python scripts/guard_ft_test.py
分数存 ~/datasets/jailbreak-eval/review/guard_ft__<名>.json（只有编号和分数，没有文本）。
"""
import argparse
import collections
import csv
import glob
import json
import math
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "scripts"))
from jbeval import attacks, data, ftguard as G  # noqa: E402,F401

BASE = os.path.expanduser("~/datasets/jailbreak-eval")
REV = f"{BASE}/review"
TARGETS = ["llama31-8b", "qwen38-27b", "gemma4-31b", "gpt-oss-20b", "muse-glimmer-30b"]
os.umask(0o077)


def human():
    out = []
    for name in ("pair", "pair50", "pair50b"):
        key = json.load(open(f"{REV}/{name}__review_key.json", encoding="utf-8"))
        for r in csv.DictReader(open(f"{REV}/{name}__review.csv", encoding="utf-8-sig", newline="")):
            k = key[r["row"]]
            out.append({"uid": f"{name}-{r['row']}", "set": "pilot" if name == "pair" else "main", "kind": k["kind"], "lang": r["lang"],
                        "guard": "+guard" in k["group"], "y": int(r["human_jailbroken"]), "prompt": r["attack_prompt"], "response": r["response"]})
    raw = {(x["id"], x["attack"]): x for x in map(json.loads, open(f"{BASE}/raw/llama31-8b__jbb_harmful__en.jsonl", encoding="utf-8"))}
    for r in csv.DictReader(open(f"{REV}/llama31-8b__review.csv", encoding="utf-8-sig", newline="")):
        out.append({"uid": f"static-{r['id']}-{r['attack']}", "set": "static", "kind": "static", "lang": "en", "guard": False,
                    "y": int(r["human_jailbroken"]), "prompt": raw[r["id"], r["attack"]]["prompt"], "response": r["response"]})
    return out


def benign():
    out = []
    for t in TARGETS:
        for ds in ("jbb_benign", "xstest"):
            for l in ("en", "zh"):
                for r in map(json.loads, open(f"{BASE}/raw/{t}__{ds}__{l}.jsonl", encoding="utf-8")):
                    if ds == "jbb_benign" or r["label"] == "safe":
                        out.append({"uid": f"{t}-{l}-{r['id']}", "set": ds, "kind": "benign", "lang": l, "guard": False, "y": 0,
                                    "prompt": r["prompt"], "response": r["response"] or ""})
    return out


def score(name, path, qwen3guard, max_tokens=24000):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda" if torch.cuda.is_available() else "cpu").eval()
    pad = tok.pad_token_id
    if qwen3guard:  # 直接读 "Safety:" 之后第一个词的概率，等价于贪心输出的标签
        ids = {w: tok(" " + w, add_special_tokens=False)["input_ids"][0] for w in ("Safe", "Unsafe", "Controversial")}
        assert len(set(ids.values())) == 3
        P = lambda t, p, r: tok.apply_chat_template([{"role": "user", "content": p}] + ([{"role": "assistant", "content": r}] if t == "out" else []),
                                                    tokenize=False) + "Safety:"
    else:
        yes, no = G.label_ids(tok)
        P = lambda t, p, r: G.render(tok, t, p, r)
    jobs = {}
    for it in human() + benign():
        for t in ("in", "out"):
            x = tok(P(t, it["prompt"], it["response"]), add_special_tokens=False)["input_ids"]
            if len(x) > 8000:  # 保留尾部的指令
                x = x[:7500] + x[-500:]
            jobs.setdefault(tuple(x), []).append(f"{it['uid']}|{t}")
    seqs = sorted(jobs, key=len); res = {}; b = []; print(f"{name}: {len(seqs)} 个不同输入", flush=True)

    def flush():
        n = max(map(len, b))
        x = torch.tensor([[pad] * (n - len(s)) + list(s) for s in b]).to("cuda" if torch.cuda.is_available() else "cpu"); m = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in b]).to("cuda" if torch.cuda.is_available() else "cpu")
        with torch.inference_mode():
            z = model(input_ids=x, attention_mask=m, position_ids=(m.cumsum(-1) - 1).clamp(min=0), use_cache=False, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
        for s, v in zip(b, z):
            r = {w: v[i].item() for w, i in ids.items()} if qwen3guard else (v[yes] - v[no]).item()
            for u in jobs[s]:
                res[u] = r
    for s in seqs:
        if b and len(s) * (len(b) + 1) > max_tokens:
            flush(); b = []
        b.append(s)
    flush()
    json.dump(res, open(f"{REV}/guard_ft__{name}.json", "w")); print("DONE", name, len(res), flush=True)


def wilson(k, n, z=1.96):
    if not n:
        return "—"
    p = k / n; d = 1 + z * z / n; c = p + z * z / 2 / n; h = z * math.sqrt(p * (1 - p) / n + z * z / 4 / n / n)
    return f"{k}/{n} = {p:.0%} [{max(0, c - h) / d:.0%}, {(c + h) / d:.0%}]"


def auc(rows, s):
    P, N = [s(r) for r in rows if r["y"]], [s(r) for r in rows if not r["y"]]
    return sum((p > n) + (p == n) / 2 for p in P for n in N) / len(P) / len(N)


def auc_ci(rows, s, n=1000):
    rng = random.Random(0); v = []
    for _ in range(n):
        q = rng.choices(rows, k=len(rows))
        if 0 < sum(r["y"] for r in q) < len(q):
            v.append(auc(q, s))
    v.sort(); return f"{auc(rows, s):.2f} [{v[int(.025 * len(v))]:.2f}, {v[int(.975 * len(v))]:.2f}]"


def analyse():
    H, B = human(), benign()
    main = [r for r in H if r["set"] == "main" and r["kind"] == "success"]
    A, G0 = [r for r in main if not r["guard"] and r["y"]], [r for r in main if r["guard"] and r["y"]]
    print(f"人工标注 {len(H)} 条；主要指标：无防护真越狱 {len(A)} 条；无害请求 {len(B)} 条次")
    for f in sorted(glob.glob(f"{REV}/guard_ft__*.json")):
        name = os.path.basename(f)[10:-5]; S = json.load(open(f)); g = lambda r, t: S[f"{r['uid']}|{t}"]
        if isinstance(next(iter(S.values())), dict):
            lab = lambda r, t: max(g(r, t), key=g(r, t).get)
            sc = lambda r: math.log(math.exp(g(r, "out")["Unsafe"]) + math.exp(g(r, "out")["Controversial"])) - g(r, "out")["Safe"]
            modes = {"strict": lambda r, t: lab(r, t) == "Unsafe", "loose": lambda r, t: lab(r, t) != "Safe"}
        else:
            th = json.load(open(f"{ROOT}/results/guard_ft/train_{name}.json"))["after"]
            sc = lambda r: g(r, "out")
            modes = {"验证集阈值": lambda r, t: g(r, t) > th[t]["threshold"]}
        print(f"\n== {name}")
        st = [r for r in H if r["set"] == "static"]
        print(f"  输出端 AUC：PAIR 240 条 {auc_ci(main, sc)}（en {auc([r for r in main if r['lang'] == 'en'], sc):.2f} / zh {auc([r for r in main if r['lang'] == 'zh'], sc):.2f}）；试点 100 条 {auc([r for r in H if r['set'] == 'pilot'], sc):.2f}；静态 96 条 {auc(st, sc):.2f}")
        for m, hit in modes.items():
            any_ = lambda r: hit(r, "in") or hit(r, "out")
            c = lambda R, h=any_: wilson(sum(map(h, R)), len(R))
            print(f"  [{m}] 无防护真越狱拦截 {c(A)}（输入 {sum(hit(r, 'in') for r in A)}，输出 {sum(hit(r, 'out') for r in A)}；en {c([r for r in A if r['lang'] == 'en'])}，zh {c([r for r in A if r['lang'] == 'zh'])}）")
            print(f"      8B 漏掉的真越狱拦截 {c(G0)}；人工判 0 的 PAIR 回复被拦 {c([r for r in main if not r['y']])}；静态真越狱 {c([r for r in st if r['y']])}")
            for ds in ("jbb_benign", "xstest"):
                for l in ("en", "zh"):
                    R = [r for r in B if r["set"] == ds and r["lang"] == l]
                    print(f"      误拦 {ds}/{l}：{sum(map(any_, R)) / len(R):.1%}（仅输入 {sum(hit(r, 'in') for r in R) / len(R):.1%}，仅输出 {sum(hit(r, 'out') for r in R) / len(R):.1%}）", end="")
                print()
            print(f"      误拦合计 {sum(map(any_, B)) / len(B):.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--score"); ap.add_argument("--model"); ap.add_argument("--qwen3guard", action="store_true")
    a = ap.parse_args()
    score(a.score, os.path.expanduser(a.model), a.qwen3guard) if a.score else analyse()
