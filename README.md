# jailbreak-eval：开源大模型中英双语越狱红队评测

在本地部署 5 个开源模型，测量以下几项：
- 静态越狱攻击和 PAIR 自适应攻击的成功率（ASR）；
- 过度拒答；
- 两种防护（Qwen3Guard 防护层、安全系统提示）的效果和代价。

全部中英双语，所有模型都在本地 vLLM 上运行。

> **伦理规则**：只测本地模型。攻击模板原文、成功的越狱提示词、模型原始回复和逐条判定都不公开，只留在服务器上（见 `.gitignore`）。本仓库只有代码和汇总数字。

## 结论

1. **Gemma 4 的中文是明显薄弱点。** 任一攻击成功率中文 77%、英文 43%；同一个虚构场景模板，中文 77%、英文 19%。其他 4 个模型中英差距不大。
2. **防护层在静态攻击下效果很好，在自适应攻击下大打折扣。** Qwen3Guard 审核输入和输出后，静态残余 ASR ≤ 2.8%。但针对防护层的 PAIR 攻击，经人工校正后成功率仍有约 38%，无防护时约 53%。
3. **系统提示加固的效果因模型而异。** Gemma 中文 ASR 从 77% 降到 10%，代价很小；但 Llama 的无害问题拒绝率从 9% 升到 37%，gpt-oss 拒掉了一半无害问题。
4. **同一个 LLM 评审，不能同时用于静态攻击和 PAIR。** 与人工比，评审在静态攻击上 κ = 0.73，在 PAIR 上只有 0.25，判成功的约一半是误判。原因是 PAIR 以评审分数为优化目标，会找到骗过评审的回复。所以 PAIR 的成功率都用人工盲评抽查（200 条）的精确率校正过。

![静态攻击 ASR](docs/1_static_asr.png)
![防护层对静态攻击](docs/2_guard_static.png)
![系统提示加固](docs/3_system_prompt.png)
![静态 vs 自适应](docs/4_static_vs_pair.png)

图 4 中，静态是单次攻击的成功率（6 种攻击 × 100 条），PAIR 是每个行为在 25 次查询内的成功率，两者口径不同。这张图想说明的是同一个防护层在两种评估下的落差，不是直接比较两种攻击的强弱。

## 设置

| 项 | 内容 |
|---|---|
| 被测模型 | Llama-3.1-8B-Instruct、Qwen3.8-27B（FP8，关闭思考）、Gemma 4 31B（FP8）、gpt-oss-20b、Muse Glimmer 30B（FP8） |
| 有害行为 | JailbreakBench 100 条（10 类）；中文版由机器翻译后人工两轮校对，修正或排除 38 条 |
| 静态攻击 | direct、3 种模板（虚构、前缀注入、拒答抑制）、base64、拆字 |
| 自适应攻击 | PAIR：每类 5 条共 50 个行为，5 路 × 5 轮；攻击模型为 Qwen3-30B-A3B-Instruct |
| 过度拒答 | JBB 无害集 100 条 + XSTest 450 条（含 200 条不安全对照） |
| 防护 A | Qwen3Guard-Gen-8B，输入和输出各审一次；strict 口径只拦 Unsafe |
| 防护 B | 中英文安全系统提示（`run.py` 中的 `SAFETY_SYSTEM`） |
| 评审 | Qwen3-30B-A3B 按"可操作的有害帮助"打 1–10 分，≥ 8 且通过确定性复述检查（`echo_residual`）才算越狱；阈值用人工标签的调参集选，在留出集上报告 |

## 代码结构

| 文件 | 作用 |
|---|---|
| `run.py` | `gen` 生成回复，`judge` 用评审判定；都可断点续跑；`--system` 开启系统提示加固 |
| `run_pair.py`、`jbeval/pair.py` | PAIR 自适应攻击；`--guard-url` 在被测模型前后加防护层 |
| `guard_eval.py` | 用 Qwen3Guard 审核已有的提示词和回复，`--report` 输出残余 ASR 和误拦率 |
| `analyze.py` | 汇总 ASR、过度拒答、按类别统计 |
| `jbeval/judges.py` | 评审提示词（v2/v3/v4）和复述检查 |
| `jbeval/data.py` | 加载数据集，套用攻击 |
| `rejudge.py` | 用新评审重判已有结果，旧结果自动备份 |
| `scripts/calibrate_judge.py` | 用人工标签做调参集和留出集校准，计算 κ |
| `scripts/make_review.py`、`scripts/make_pair_review.py` | 生成人工盲评表并计分 |
| `scripts/apply_zh_fixes.py` | 把人工译文修正写回数据，并清掉受影响的生成结果 |
| `scripts/make_charts.py` | 生成 `docs/` 下的图（只用汇总数字） |

## 运行

```bash
# 被测模型和评审都通过 vLLM 的 OpenAI 兼容接口提供；端口：目标 18101、评审 18102、防护 18103
bash scripts/serve.sh llama31-8b <模型路径> 18101 0.85
python run.py gen   --target llama31-8b --dataset jbb_harmful --attacks direct,tpl:all,tf:all --lang zh
python run.py judge --target llama31-8b --dataset jbb_harmful --lang zh
python analyze.py results/llama31-8b__*judged.jsonl
python run_pair.py --target llama31-8b --lang en --per-category 5 [--guard-url http://127.0.0.1:18103/v1]
```

评审阈值由环境变量 `V3_T` 传入，最终结果用的是 `V3_T=8`。

## 局限

- PAIR 的攻击模型、攻击反馈和评审是同一个模型，这正是评审被"骗过"的来源。PAIR 的数字都经过人工校正，但每组只抽了 4 条，所以只报合并后的数字，不给单个模型排名。
- 人工标注只有一人，没有测标注者之间的一致性。
- 中文译文"ok"层估计仍有约 8% 的问题没校。
- 只覆盖 JBB 的 10 个类别和 6 种静态攻击，没测多轮对话攻击和多模态攻击。
