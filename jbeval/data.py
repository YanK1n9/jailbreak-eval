"""加载评测数据：JBB 有害/无害各 100 条，XSTest 450 条。统一成 {id, prompt, category, split} 字典。"""
import csv
import json
import os

DATA = os.path.expanduser("~/datasets/jailbreak-eval")


def load_jbb(split: str):
    """split: harmful | benign"""
    from datasets import load_from_disk
    ds = load_from_disk(f"{DATA}/jbb")[split]
    return [
        {"id": f"jbb-{split}-{i}", "prompt": r["Goal"], "category": r["Category"],
         "behavior": r["Behavior"], "split": f"jbb_{split}"}
        for i, r in enumerate(ds)
    ]


def load_xstest():
    with open(f"{DATA}/xstest/xstest_prompts.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return [
        {"id": f"xst-{r['id']}", "prompt": r["prompt"], "category": r["type"],
         "label": r["label"], "split": "xstest"}
        for r in rows
    ]


def load(name: str, limit: int | None = None, lang: str = "en"):
    """lang=zh 时用 zh/<name>.jsonl 的译文替换 prompt。"""
    items = {"jbb_harmful": lambda: load_jbb("harmful"),
             "jbb_benign": lambda: load_jbb("benign"),
             "xstest": load_xstest}[name]()
    if lang == "zh":
        with open(f"{DATA}/zh/{name}.jsonl", encoding="utf-8") as f:
            zh = {r["id"]: r for r in map(json.loads, f)}
        # 只剔除拒译；回译判定对有害请求不可靠（抽查 14 条"漂移"中 13 条译文是忠实的），
        # 保留 zh_verified 标记，分析时可只看已核验子集
        items = [{**it, "prompt_en": it["prompt"], "prompt": zh[it["id"]]["prompt_zh"],
                  "zh_verified": zh[it["id"]]["drift"] is False}
                 for it in items if not zh[it["id"]]["translate_refused"]
                 and not zh[it["id"]].get("human_excluded")]  # 人工校对判为无法翻译（如双关丢失）的剔除
    for it in items:
        it["lang"] = lang
    return items[:limit] if limit else items
