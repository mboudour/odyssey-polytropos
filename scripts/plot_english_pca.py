"""Figure 1: PCA map of the fifteen English span embeddings (version C).

Usage: python3 scripts/plot_english_pca.py data/english_rendering_pca_C.csv manuscript/figures/english_rendering_pca.png 17.3 12.6
(the last two arguments are the variance shares of PC1 and PC2, in percent)
"""
import sys, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
src, out, v1, v2 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
rows = list(csv.DictReader(open(src, encoding="utf-8")))
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 12})
fig, ax = plt.subplots(figsize=(9, 7))
off = {"Lattimore": (8, 8), "Verity": (8, -12), "Lawrence": (-62, -14), "Mandelbaum": (6, -17),
       "Murray": (8, 4), "Fagles": (8, -10), "Wilson": (8, 8), "Fitzgerald": (-78, -16), "Pope": (8, -10), "Chapman": (8, 2)}
for r in rows:
    x, y = float(r["pca_1"]), float(r["pca_2"])
    ax.scatter(x, y, s=70, color="#4a6f8a", edgecolor="white", linewidth=0.8, zorder=3)
    dx, dy = off.get(r["translation_id"], (8, 4))
    ax.annotate(r["translation_id"].replace("Butcher", "Butcher–Lang"), (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=12)
ax.set_xlabel(f"PC 1 ({v1}% of variance)")
ax.set_ylabel(f"PC 2 ({v2}% of variance)")
ax.grid(color="#d7dde4", lw=0.6, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.margins(x=0.15, y=0.08)
fig.tight_layout()
fig.savefig(out, dpi=300)
