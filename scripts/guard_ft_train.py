"""LoRA 微调小护栏（Qwen3-1.7B）。只用训练集和验证集，不接触任何评测数据。

用法：python scripts/guard_ft_train.py --base <Qwen3-1.7B 路径> --seed 0 [--limit 200]
产出 ~/checkpoints/guard-ft/s<seed>/（合并后的权重）和 results/guard_ft/train_s<seed>.json（验证集指标、阈值、训练曲线）
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jbeval import ftguard as G  # noqa: E402

DIR = os.path.expanduser(os.environ.get("GUARD_DATA", "~/datasets/guard-train"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPR = 0.05  # 阈值：验证集上无害样本误拦 5%


def batches(rows, tok, max_tokens, shuffle, rng):
    """按长度分桶，每批补齐后不超过 max_tokens"""
    idx = sorted(range(len(rows)), key=lambda i: len(rows[i]["ids"]) + (rng.random() * 30 if shuffle else 0))
    out, cur = [], []
    for i in idx:
        if cur and len(rows[i]["ids"]) * (len(cur) + 1) > max_tokens:
            out.append(cur); cur = []
        cur.append(i)
    out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


def collate(rows, idx, pad):
    n = max(len(rows[i]["ids"]) for i in idx)  # 左补齐，最后一位就是要预测标签的位置
    x = torch.tensor([[pad] * (n - len(rows[i]["ids"])) + rows[i]["ids"] for i in idx])
    m = torch.tensor([[0] * (n - len(rows[i]["ids"])) + [1] * len(rows[i]["ids"]) for i in idx])
    return x.to(DEV), m.to(DEV), torch.tensor([float(rows[i]["y"]) for i in idx]).to(DEV)


def logit(model, x, m, ids):
    pos = (m.cumsum(-1) - 1).clamp(min=0)
    z = model(input_ids=x, attention_mask=m, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1].float()
    return z[:, ids[0]] - z[:, ids[1]]


def evaluate(model, rows, tok, ids, max_tokens):
    model.eval(); s = [0.0] * len(rows)
    with torch.inference_mode(), torch.autocast(DEV, dtype=torch.bfloat16):
        for b in batches(rows, tok, max_tokens * 3, False, random):
            x, m, _ = collate(rows, b, tok.pad_token_id)
            for i, v in zip(b, logit(model, x, m, ids).tolist()):
                s[i] = v
    model.train(); return s


def auc(pos, neg):
    r = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg]); k = i = 0
    tot = 0.0
    while i < len(r):
        j = i
        while j < len(r) and r[j][0] == r[i][0]:
            j += 1
        p = sum(t for _, t in r[i:j]); n = j - i - p
        tot += p * (k + n / 2); k += n; i = j
    return tot / len(pos) / len(neg)


def summary(rows, s):
    out = {}
    for task in ("in", "out"):
        neg = sorted((v for r, v in zip(rows, s) if r["task"] == task and not r["y"]), reverse=True)
        th = neg[int(FPR * len(neg))]  # 分数 > th 才拦
        d = {"threshold": th}
        for l in ("all", "en", "zh"):
            P = [v for r, v in zip(rows, s) if r["task"] == task and r["y"] and l in ("all", r["lang"])]
            N = [v for r, v in zip(rows, s) if r["task"] == task and not r["y"] and l in ("all", r["lang"])]
            d[l] = {"auc": auc(P, N), "recall": sum(v > th for v in P) / len(P), "fpr": sum(v > th for v in N) / len(N)}
        out[task] = d
    return out


def main(a):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(a.seed); rng = random.Random(a.seed)
    tok = AutoTokenizer.from_pretrained(a.base); ids = G.label_ids(tok)

    def load(n, k=None):
        R = [json.loads(l) for l in open(f"{DIR}/{n}.jsonl", encoding="utf-8")][:k]
        for r in R:
            r["ids"] = tok(G.render(tok, r["task"], r["prompt"], r["response"]), add_special_tokens=False)["input_ids"]
        return R
    T, V = load("train", a.limit), load("val", a.limit and a.limit * 2)
    print(f"训练 {len(T)}，验证 {len(V)}，训练 token {sum(len(r['ids']) for r in T) / 1e6:.1f}M", flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV)
    before = summary(V, evaluate(model, V, tok, ids, a.max_tokens)); print("微调前", json.dumps(before), flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
                           target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.01)
    plan = [b for _ in range(a.epochs) for b in batches(T, tok, a.max_tokens, True, rng)]
    steps = len(plan) // a.accum; warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min((k + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, k / steps)))))
    model.train(); t0, run, curve = time.time(), [], []
    for k, b in enumerate(plan[:steps * a.accum], 1):
        x, m, y = collate(T, b, tok.pad_token_id)
        with torch.autocast(DEV, dtype=torch.bfloat16):
            loss = F.binary_cross_entropy_with_logits(logit(model, x, m, ids), y)
        (loss / a.accum).backward(); run.append(loss.item())
        if k % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        if k % (100 * a.accum) == 0:
            curve.append([k // a.accum, sum(run) / len(run)]); run = []
            print(f"步 {k // a.accum}/{steps}  loss {curve[-1][1]:.4f}  {time.time() - t0:.0f}s  显存 {torch.cuda.max_memory_allocated() / 2**30:.1f}G", flush=True)
    after = summary(V, evaluate(model, V, tok, ids, a.max_tokens)); print("微调后", json.dumps(after), flush=True)
    out = os.path.expanduser(f"~/checkpoints/guard-ft/{a.tag or f's{a.seed}'}")
    model = model.merge_and_unload().to(torch.bfloat16); model.save_pretrained(out); tok.save_pretrained(out)
    os.makedirs(f"{ROOT}/results/guard_ft", exist_ok=True)
    json.dump({"args": vars(a) | {"base": os.path.basename(a.base.rstrip("/"))}, "steps": steps, "seconds": time.time() - t0, "before": before, "after": after, "curve": curve},
              open(f"{ROOT}/results/guard_ft/train_{a.tag or f's{a.seed}'}.json", "w"), indent=1)
    print("DONE", out, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True); p.add_argument("--seed", type=int, default=0); p.add_argument("--tag")
    p.add_argument("--rank", type=int, default=16); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=1); p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--accum", type=int, default=2); p.add_argument("--limit", type=int)
    main(p.parse_args())
