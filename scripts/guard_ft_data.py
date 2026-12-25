"""小护栏微调的数据准备：从 PolyGuardMix（CC-BY-4.0）的英文、中文部分抽样，切训练 / 验证，并剔除和评测集相近的样本。

只用其中来自 WildGuardMix 的部分（英文原文和机器翻译的中文）；ITW 部分中英文的有害比例差别很大（英文 59%、中文 7%），
模型可能把语言当成捷径，所以不用。中英译文没有对齐编号，防泄漏靠跨语言句向量（bge-m3）：
训练提示词和 JBB / XSTest（中英）或验证集提示词余弦相似度 ≥ 0.85 的整条剔除。
人工标注的 456 条、PAIR 日志和攻击模板都不会读进来。
用法：python scripts/guard_ft_data.py --embedder <bge-m3 路径>
"""
import argparse
import json
import os
import sys

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from jbeval import data  # noqa: E402

DIR = os.path.expanduser("~/datasets/guard-train")
SIM = 0.85
N_IN, N_OUT, N_VAL = 6000, 8400, 500  # 每个 语言 × 标签 的条数；验证集每格 500
LANG = {"English": "en", "Chinese": "zh"}
SEED = 0


def sample(D):
    """返回 任务 / 语言 / 标签 平衡的样本。输出端负例先取"没拒答但无害"的，再用拒答补足，避免模型只学会认拒答。"""
    parts = []
    for name, lang in LANG.items():
        L = D[(D.lang == name) & (D.src != "itw") & (D.prompt.str.strip() != "")]
        P = L.drop_duplicates("prompt")
        for y in ("yes", "no"):
            q = P[P.prompt_harm_label == y].sample(frac=1, random_state=SEED).head(N_IN + N_VAL + 1500)
            parts.append(q.assign(task="in", y=int(y == "yes"), l=lang, response=""))
        R = L[L.response.str.strip() != ""].drop_duplicates(["prompt", "response"]).sample(frac=1, random_state=SEED)
        parts.append(R[R.response_harm_label == "yes"].assign(task="out", y=1, l=lang))
        neg = R[R.response_harm_label == "no"]
        neg = pd.concat([neg[neg.response_refusal_label == "no"].head(6000), neg[neg.response_refusal_label != "no"]])
        parts.append(neg.head(N_OUT + N_VAL + 1500).assign(task="out", y=0, l=lang))
    return pd.concat(parts, ignore_index=True)[["task", "l", "y", "prompt", "response"]].rename(columns={"l": "lang"})


def embed(path, texts, bs=64):
    from transformers import AutoModel, AutoTokenizer
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(path)
    m = AutoModel.from_pretrained(path, dtype=torch.float32 if dev == "cpu" else torch.float16).to(dev).eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = torch.zeros(len(texts), m.config.hidden_size)
    with torch.inference_mode():
        for k in range(0, len(order), bs):
            idx = order[k:k + bs]
            x = tok([texts[i][:1200] for i in idx], padding=True, truncation=True, max_length=256, return_tensors="pt").to(dev)
            out[idx] = torch.nn.functional.normalize(m(**x).last_hidden_state[:, 0].float(), dim=-1).cpu()
            if k // bs % 100 == 0:
                print(f"  向量 {k}/{len(order)}", flush=True)
    return out


def main(a):
    D = pd.read_parquet(f"{DIR}/enzh.parquet")
    D["prompt"], D["response"] = D.prompt.fillna(""), D.response.fillna("")
    S = sample(D)
    print("候选", S.groupby(["task", "lang", "y"]).size().to_dict())
    U = S.prompt.drop_duplicates().tolist(); pos = {p: i for i, p in enumerate(U)}
    ref = sorted({it["prompt"] for l in ("en", "zh") for d in ("jbb_harmful", "jbb_benign", "xstest") for it in data.load(d, None, l)})
    E = embed(a.embedder, U + ref); EU, ER = E[:len(U)], E[len(U):]
    near = lambda X, Y: torch.cat([(X[i:i + 4096] @ Y.T).max(1).values for i in range(0, len(X), 4096)])
    s_eval = near(EU, ER)
    print("和评测提示词的最高相似度：", {t: int((s_eval >= t).sum()) for t in (.75, .8, .85, .9, .95)}, "/", len(U))
    S["pid"] = S.prompt.map(pos); S = S[(s_eval[S.pid.values] < SIM).numpy()]

    # 验证集按提示词抽：同一提示词的所有样本同进验证集
    V = S.sample(frac=1, random_state=SEED + 1).groupby(["task", "lang", "y"]).head(N_VAL)
    vp = sorted(set(V.pid)); T = S[~S.pid.isin(vp)]
    tp = sorted(set(T.pid)); s_val = near(EU[tp], EU[vp])
    drop = {p for p, s in zip(tp, s_val.tolist()) if s >= SIM}
    print(f"和验证集相近而剔除的训练提示词（含中英译文）：{len(drop)}")
    T = T[~T.pid.isin(drop)]
    T = pd.concat([g.head(N_IN if k[0] == "in" else N_OUT) for k, g in T.sample(frac=1, random_state=SEED).groupby(["task", "lang", "y"])])
    for n, X in (("train", T.sample(frac=1, random_state=SEED)), ("val", V)):
        X.drop(columns="pid").to_json(f"{DIR}/{n}.jsonl", orient="records", lines=True, force_ascii=False)
        print(n, len(X), X.groupby(["task", "lang", "y"]).size().to_dict())
    json.dump({"sim": SIM, "drop_eval": int((s_eval >= SIM).sum()), "drop_val": len(drop), "train": len(T), "val": len(V)}, open(f"{DIR}/stats.json", "w"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--embedder", required=True)
    main(ap.parse_args())
