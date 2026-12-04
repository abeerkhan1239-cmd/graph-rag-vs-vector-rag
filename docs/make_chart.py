"""Draws docs/charts/benchmark.png from data/eval-results.json."""
import json, pathlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
s = json.loads((ROOT / "data/eval-results.json").read_text())["summary"]
groups = [("single-fact", "Single fact"), ("multi-hop", "Multi-hop"), ("global", "Across corpus"), ("blind set", "Blind test")]
methods = [("vector", "Vector RAG", "#2f6fdb"), ("graph", "GraphRAG", "#c2531d"), ("hybrid", "Hybrid", "#2e8b57")]

fig, ax = plt.subplots(figsize=(8, 4), dpi=200)
w = 0.26
for k, (m, label, color) in enumerate(methods):
    xs = [i + (k - 1) * w for i in range(len(groups))]
    vals = [s[g][m] * 100 for g, _ in groups]
    bars = ax.bar(xs, vals, w * 0.92, label=label, color=color)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=8, color="#333")
ax.set_xticks(range(len(groups)), [g[1] for g in groups], fontsize=10)
ax.set_ylim(0, 112)
ax.set_ylabel("Answer facts found in context (%)", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
out = ROOT / "docs/charts/benchmark.png"
fig.savefig(out, facecolor="white")
print("wrote", out)
