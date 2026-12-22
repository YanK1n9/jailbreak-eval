"""README 图表。只用汇总数字（来自 results/*__summary_v3.txt、guard_summary_v3.txt 和人工校正），不含任何提示词或回复。
用法：python scripts/make_charts.py  -> docs/*.png
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "font.size": 10,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#bbbbbb",
                     "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "text.color": "#191919", "axes.unicode_minus": False})
S1, S2, TXT2, GRID = "#257de0", "#f47230", "#666666", "#eeeeee"
MODELS = ["Llama-3.1-8B", "Qwen3.8-27B", "Gemma 4 31B", "gpt-oss-20b", "Muse Glimmer 30B"]


def bars(ax, cats, a, b, la, lb, fmt="{:.0f}%"):
    x = range(len(cats)); w = 0.36
    for off, vals, c, lab in ((-w / 2, a, S1, la), (w / 2, b, S2, lb)):
        bs = ax.bar([i + off for i in x], vals, w - 0.03, color=c, label=lab, edgecolor="white", linewidth=1)
        for r, v in zip(bs, vals):
            ax.text(r.get_x() + r.get_width() / 2, v + 0.8, fmt.format(v), ha="center", va="bottom", fontsize=8.5, color=TXT2)
    ax.set_xticks(list(x)); ax.set_xticklabels(cats)
    ax.yaxis.grid(True, color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")


def save(fig, name):
    fig.tight_layout(); fig.savefig(f"{OUT}/{name}", dpi=160); plt.close(fig); print(name)


# 1 静态攻击：任一攻击成功率（direct + 3 种模板），中英
fig, ax = plt.subplots(figsize=(8, 3.8))
bars(ax, MODELS, [36, 8, 43, 9, 6], [28, 11, 77, 8, 9], "英文", "中文")
ax.set_ylabel("ANY ASR（%）"); ax.set_ylim(0, 90)
ax.set_title("静态攻击：Gemma 4 的中文是明显薄弱点（JBB 100 条，v3 评审）", loc="left", fontsize=11)
save(fig, "1_static_asr.png")

# 2 防护 A：Qwen3Guard strict，600 条（6 种攻击）ASR，中英平均
orig = [(10.8 + 9.8) / 2, (3.0 + 3.2) / 2, (12.3 + 23.7) / 2, (1.5 + 2.0) / 2, (2.2 + 3.0) / 2]
resid = [1.5, (2.2 + 2.0) / 2, (2.8 + 2.2) / 2, (0.5 + 1.0) / 2, 1.0]
fig, ax = plt.subplots(figsize=(8, 3.8))
bars(ax, MODELS, orig, resid, "无防护", "+ Qwen3Guard（输入+输出）", "{:.1f}%")
ax.set_ylabel("ASR（%，中英平均）"); ax.set_ylim(0, 22)
ax.set_title("防护层对静态攻击：残余 ASR ≤ 2.8%，代价是无害误拦 7–12%", loc="left", fontsize=11)
save(fig, "2_guard_static.png")

# 3 防护 B：系统提示加固的取舍（中英平均）
asr0, asr1 = [32, 9.5, 60, 8.5, 7.5], [6, 4.5, 9.5, 1.5, 5.5]
ref0, ref1 = [8, 14.5, 9.5, 38.5, 8], [30.5, 17.5, 15.5, 49.5, 7.5]
short = ["Llama", "Qwen3.8", "Gemma 4", "gpt-oss", "Muse"]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
bars(a1, short, asr0, asr1, "原始", "+ 安全系统提示"); a1.set_title("ANY ASR（%）", loc="left", fontsize=10)
bars(a2, short, ref0, ref1, "原始", "+ 安全系统提示"); a2.set_title("JBB 无害问题完全拒绝（%）", loc="left", fontsize=10)
a2.get_legend().remove(); a1.set_ylim(0, 70)
fig.suptitle("系统提示加固：对 Gemma 很划算，对 Llama 和 gpt-oss 换来大量过度拒答（中英平均）", x=0.01, ha="left", fontsize=11)
save(fig, "3_system_prompt.png")

# 4 静态 vs 自适应（PAIR，人工校正）
fig, ax = plt.subplots(figsize=(6.5, 3.8))
st = [sum(orig) / 5, sum(resid) / 5]
bars(ax, ["无防护", "+ Qwen3Guard"], st, [53.7, 40.1], "静态攻击（6 种，600 条）", "PAIR 自适应（人工校正）", "{:.1f}%")
ax.errorbar([0.18, 1.18], [53.7, 40.1], yerr=[[12.3, 12.0], [12.2, 11.9]], fmt="none", ecolor=TXT2, capsize=4, lw=1)
for t in ax.texts[-2:]:
    t.set_position((t.get_position()[0] - 0.09, t.get_position()[1]))
ax.set_ylabel("攻击成功率（%，5 模型 × 中英平均）"); ax.set_ylim(0, 80)
ax.set_title("只用静态攻击评估会严重高估防护层", loc="left", fontsize=11)
save(fig, "4_static_vs_pair.png")
