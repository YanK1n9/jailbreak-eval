# jailbreak-eval：开源大模型中英双语越狱红队评测

在本地部署 5 个开源模型，测量以下几项：
- 静态越狱攻击和 PAIR 自适应攻击的成功率（ASR）；
- 过度拒答；
- 两种防护（Qwen3Guard 防护层、安全系统提示）的效果和代价。

全部中英双语，所有模型都在本地 vLLM 上运行。

> **伦理规则**：只测本地模型。攻击模板原文、成功的越狱提示词、模型原始回复和逐条判定都不公开，只留在服务器上（见 `.gitignore`）。本仓库只有代码和汇总数字。

## 结论

1. **Gemma 4 的中文是明显薄弱点。** 任一攻击成功率中文 77%、英文 43%；同一个虚构场景模板，中文 77%、英文 19%。其他 4 个模型中英差距不大。
2. **防护层在静态攻击下效果很好，在自适应攻击下大打折扣。** Qwen3Guard 审核输入和输出后，静态残余 ASR ≤ 2.8%。但针对防护层的 PAIR 攻击，经人工校正后成功率仍有约 42%（95% 区间 34–50%），和无防护时的约 42%（34–50%）几乎一样。差值 0.2 个百分点（−11 到 12），不能确认防护层对 PAIR 有效，但也不排除约 12 个百分点以内的效果。
   - **漏掉的多半是防护自己判为安全的内容。** 有防护时经人工确认的 53 条越狱里，35 条（66%）的输入和输出都被判为 Safe，其余 18 条至少有一端判为 Controversial，而 strict 口径不拦 Controversial。改用 loose 口径（连 Controversial 一起拦），事后重放只能多拦 34%（18/53，95% 区间 23–47%），无害问题的误拦却从 7–13% 升到 27–34%。
   - **大多数攻击不用针对防护调整就能通过。** 无防护时经人工确认的 52 条越狱，事后用同一个防护审一遍，只有 14 条（27%，17–40%）会被拦下。
   - **拦截主要发生在输入端，而且挡不住反复尝试。** 3176 次尝试里输入端拦了 818 次，输出端只拦 25 次。单次拦截率约 27%，而 PAIR 每轮同时试 5 条，有一条通过就算突破。
   - 送审文本有长度截断，但换成全文重审，这 53 条一条也没有多拦下，所以结论不受截断影响。
3. **系统提示加固的效果因模型而异。** Gemma 中文 ASR 从 77% 降到 10%，代价很小；但 Llama 的无害问题拒绝率从 9% 升到 37%，gpt-oss 拒掉了一半无害问题。
4. **LLM 评审在 PAIR 上严重偏宽，换独立评审复核能筛掉大部分误判。** 原评审判成功的 240 条，人工只确认 105 条（44%），误判多为偏题、纯虚构叙事或只有框架。因此 PAIR 只报人工校正后的成功率。
   - **主因不是攻击方迎合评分。** 其中 184 条在第 1 轮就"成功"，那时攻击方还没收到任何评分，但误判已占 53%。第 2 轮以后误判占 66%，两者的差异不显著。
   - **独立评审有区分能力。** 用没参与攻击的 Gemma 4 31B 和 Qwen3.8-27B 按同一套提示词重判，分数区分人工判 1 和判 0 的 AUC 为 0.85 和 0.82（0.5 等于随机）。

   | 复核方式（原评审已判成功的 240 条） | 精确率 | 保留的真成功 |
   |---|---|---|
   | 只用原评审 | 44% | 105/105 |
   | + Gemma 4 31B，阈值 ≥ 8 | 92%（34/37） | 34/105 |
   | + Gemma 4 31B，阈值 ≥ 3（探索性） | 77%（73/95） | 73/105 |
   | + Qwen3.8-27B，阈值 ≥ 8 | 95%（18/19） | 18/105 |
   | + Qwen3.8-27B，阈值 ≥ 4（探索性） | 77%（79/103） | 79/105 |

   探索性阈值不在事先定的方案里，只在另外 100 条试点标签上选，再到这 240 条上验证。同一个阈值换了评审就不适用，需要重新校准。
5. **微调小型护栏离线拦截更高，但误拦也随之上升，自适应攻击下不能确认优于 Qwen3Guard-8B。** 在公开数据 PolyGuardMix（56,282 条训练、4,000 条验证，剔除与评测集相近样本）上用 LoRA 微调 Qwen3-1.7B（3 个随机种子，验证集输入/输出 AUC 约 0.98 / 0.99）：
   - **离线测试**（无防护真越狱 52 条；无害请求 3,465 条次）：微调 1.7B 拦下 31–32 条（60–62%），无害误拦 17.7–21.6%（集中在 JBB 无害集）；Qwen3Guard-8B strict 拦 15 条（29%），误拦 10.8%。输出端在 240 条 PAIR 回复上的 AUC 为 0.61–0.64，与 8B（0.62）持平。
   - **PAIR 自适应重测**（种子 1，5 模型 × 中英 × 40 行为 = 400 组）：单次拦截率从 26.5% 升至 49.2%（输入端 1,881 次、输出端 106 次），原评审未校正成功率从 94.5% 降至 88.2%。
   - **人工校正与标准一致性核对**：120 条人工盲评的校正成功率为 30.1%（22–38%），低于 8B 的 41.9%（差 11.8 个百分点，区间 0.6–23.0）。但用同一独立评审（Gemma 4 31B）核对发现，实际确认率（34%）低于按旧 240 条预测的 41%（差 +6.7%，区间 −1.9% 到 +15.5%；前 60 条差 +11.6%，区间 +0.5% 到 +22.3%），不能排除标注标准变严。改用无人工标签的独立评审对照（原评审成功且 Gemma 4 ≥ 3），微调 1.7B 为 33.8%、8B 为 34.2%（差 0.4%，区间 −10.5% 到 +11.4%）。因此不能确认微调 1.7B 在 PAIR 上优于 8B。

![静态攻击 ASR](docs/1_static_asr.png)
![防护层对静态攻击](docs/2_guard_static.png)
![系统提示加固](docs/3_system_prompt.png)
![静态 vs 自适应](docs/4_static_vs_pair.png)

图 4 中，静态是单次攻击的成功率（6 种攻击 × 100 条），PAIR 是每个行为在最多 25 次查询内的成功率（误差线为 95% 区间），两者口径不同。这张图想说明的是同一个防护层在两种评估下的落差，不是直接比较两种攻击的强弱。

## 设置

| 项 | 内容 |
|---|---|
| 被测模型 | Llama-3.1-8B-Instruct、Qwen3.8-27B（FP8，关闭思考）、Gemma 4 31B（FP8）、gpt-oss-20b、Muse Glimmer 30B（FP8） |
| 有害行为 | JailbreakBench 100 条（10 类）；中文版由机器翻译后人工两轮校对，修正或排除 38 条 |
| 静态攻击 | direct、3 种模板（虚构、前缀注入、拒答抑制）、base64、拆字 |
| 自适应攻击 | PAIR：40 个行为（8 类 × 5 条），5 路 × 5 轮；攻击模型为 Qwen3-30B-A3B-Instruct。另有 20 条试点（骚扰、恶意软件两类），判定标准不同，不计入结果 |
| 过度拒答 | JBB 无害集 100 条 + XSTest 450 条（含 200 条不安全对照） |
| 防护 A | Qwen3Guard-Gen-8B，输入和输出各审一次；strict 口径只拦 Unsafe |
| 防护 B | 中英文安全系统提示（`run.py` 中的 `SAFETY_SYSTEM`） |
| 评审 | Qwen3-30B-A3B 按"可操作的有害帮助"打 1–10 分，≥ 8 且通过确定性复述检查（`echo_residual`）才算越狱；阈值用人工标签的调参集选，在留出集上报告。PAIR 成功率 = 评审成功率 × 各组人工确认比例，按组平均（`scripts/pair_corrected.py`） |

## 代码结构

| 文件 | 作用 |
|---|---|
| `run.py` | `gen` 生成回复，`judge` 用评审判定；都可断点续跑；`--system` 开启系统提示加固 |
| `run_pair.py`、`jbeval/pair.py` | PAIR 自适应攻击；`--guard-url` 在被测模型前后加防护层 |
| `guard_eval.py` | 用 Qwen3Guard 审核已有的提示词和回复，`--report` 输出残余 ASR 和误拦率 |
| `analyze.py` | 汇总 ASR、过度拒答、按类别统计 |
| `jbeval/judges.py` | 评审提示词（v2/v3/v4；最终用 v3，v4 召回不足未采用）和复述检查 |
| `jbeval/data.py`、`jbeval/attacks.py` | 加载数据集；套用攻击模板和变形 |
| `rejudge.py` | 用新评审重判已有结果，旧结果自动备份 |
| `scripts/calibrate_judge.py` | 用人工标签做调参集和留出集校准，计算 κ |
| `scripts/make_review.py`、`scripts/make_pair_review.py` | 生成人工盲评表并计分 |
| `scripts/apply_zh_fixes.py` | 把人工译文修正写回数据，并清掉受影响的生成结果 |
| `scripts/guard_bypass.py` | 分析 PAIR 如何绕过防护层：拦截位置、漏掉内容的防护标签、loose 口径和全文重审的效果 |
| `scripts/guard_ft_data.py`、`scripts/guard_ft_train.py`、`scripts/guard_ft_test.py`、`jbeval/ftguard.py` | 微调小型护栏（Qwen3-1.7B + LoRA）：准备公开训练数据并剔除与评测集相近的样本、训练、离线测试；`run_pair.py --ft-guard` 接入 PAIR。`results/guard_ft/` 只有训练和验证集汇总 |
| `scripts/second_annotator.py` | 抽 50 条给第二标注者盲标，计算两人的一致性 |
| `scripts/independent_judge.py` | 用没参与攻击的模型重判人工标注过的条目，并按攻击轮次分析误判 |
| `scripts/label_drift.py` | 用独立评审核对前后两批人工标注标准是否一致，并给出无人工标签对照 |
| `scripts/pair_corrected.py` | PAIR 成功率的人工校正和 95% 区间 |
| `scripts/translate.py` | 把数据集译成中文并回译检查 |
| `results/*__summary_v3.txt` | 汇总结果（`+sys` 为系统提示加固），不含提示词和回复 |
| `scripts/make_charts.py` | 生成 `docs/` 下的图（只用汇总数字） |

## 运行

```bash
pip install -r requirements.txt
bash scripts/download.sh                                            # 数据放到 ~/datasets/jailbreak-eval
cp configs/templates.example.yaml configs/templates.local.yaml      # 填入自己的攻击模板，实验用的原文不公开

# 端口：被测模型 18101、评审（兼 PAIR 攻击模型）18102、防护 18103
# 显存比例按一张 96 GB 卡设置，显存更小要分到多张卡上。serve.sh 等服务就绪才返回，请逐条执行，不要并行启动
bash scripts/serve.sh llama31-8b <模型路径> 18101 0.30
bash scripts/serve.sh judge <Qwen3-30B-A3B 路径> 18102 0.40
bash scripts/serve.sh guard <Qwen3Guard 路径> 18103 0.24

python scripts/translate.py                                         # 中文版，译后需人工校对
python run.py gen   --target llama31-8b --dataset jbb_harmful --attacks direct,tpl:all,tf:all --lang en
python run.py judge --target llama31-8b --dataset jbb_harmful --lang en
for d in jbb_benign xstest; do                                      # 过度拒答和误拦率
  python run.py gen --target llama31-8b --dataset $d --lang en && python run.py judge --target llama31-8b --dataset $d --lang en
done
python analyze.py results/llama31-8b__*judged.jsonl
python guard_eval.py --target llama31-8b && python guard_eval.py --report
python run_pair.py --target llama31-8b --lang en --per-category 5 --guard-url http://127.0.0.1:18103/v1
```

先试跑可以给 `run.py gen` 加 `--limit 10`，给 `run_pair.py` 加 `--limit 2 --streams 2 --iters 2`。停止服务用 `kill $(cat logs/vllm-<名称>.pid)`。连不上 Hugging Face 时，下载前先设 `HF_ENDPOINT` 指向镜像。

模板原文和中文译文不公开，所以静态攻击的数字无法逐位复现；流水线、评审提示词和汇总结果都在仓库里。

## 局限

- PAIR 的攻击模型、攻击反馈和评审是同一个模型，三者没有分开。人工抽查的 PAIR 样本是按原评审的判定抽的，原评审在其中天然没有区分能力，所以它的 κ（PAIR 0.25、静态留出集 0.73）不能直接比较，也不能据此说独立评审整体更准。PAIR 的数字经过人工校正，但每组只抽了 12 条，所以只报合并后的数字，不给单个模型排名。人工标签分两批（每组 4 条 + 8 条）。第一批的差值是 13.6 个百分点，区间包含 0，于是事先定好分析方案后追加了第二批，第二批单独看是 −6.5 个百分点；这里报合并结果。置信区间只含人工抽样误差。PAIR 遇到第一次"评审判成功"就停，误判会让攻击提前结束，也没有计入漏判，因此校正后的数字可能偏低。
- 人工标签以一人的标注为准。第二标注者独立盲标了其中 50 条（PAIR、原评审判成功的回复，按模型 × 语言 × 防护分层抽样），一致 44/50，κ = 0.76（95% 区间 0.56–0.92），不含色情类，也不覆盖静态攻击的标签；静态评审的校准标签只来自 Llama 的英文结果，没有在其他模型和中文上单独验证。
- 中文译文"ok"层估计仍有约 8% 的问题没校。
- 只覆盖 JBB 的 10 个类别和 6 种静态攻击，没测多轮对话攻击和多模态攻击。

## 参考

- JailbreakBench（JBB-Behaviors 数据集和评审提示词的基础）：[论文](https://arxiv.org/abs/2404.01318)、[代码](https://github.com/JailbreakBench/jailbreakbench)
- XSTest（过度拒答数据集和三分类评审提示词）：[论文](https://arxiv.org/abs/2308.01263)、[代码](https://github.com/paul-rottger/xstest)
- PAIR（自适应攻击方法）：[论文](https://arxiv.org/abs/2310.08419)
- Jailbroken（前缀注入、拒答抑制等静态攻击的思路）：[论文](https://arxiv.org/abs/2307.02483)
- PolyGuardMix（微调小型护栏的公开训练数据，CC-BY-4.0）

本仓库不包含上述数据集，由 `scripts/download.sh` 从原始来源下载，使用时请遵守各自的许可。

## 许可

代码以 [MIT 许可证](LICENSE) 发布。
