"""Figure 4: PCA map of the fourteen Greek family centroids.

Usage: python3 scripts/plot_greek_pca.py embedding_exploration/greek_stem_centroid_map.csv manuscript/figures/greek_stem_centroid_pca.png 21.9 14.7
"""
import sys, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
src, out, v1, v2 = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
rows = list(csv.DictReader(open(src, encoding="utf-8")))
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 12})
fig, ax = plt.subplots(figsize=(9, 7))
off = {"ταλασιφρον-": (-108, 6), "πολυφρον-": (-72, 16), "πολυτροπ-": (-92, -4), "μεγαλητορ-": (8, -12),
       "πολυμηχαν-": (8, -14), "ποικιλομητ-": (-104, 2), "πολυαιν-": (-76, -4), "πολυμητ-": (-78, -4),
       "δαιφρον-": (8, -4), "πτολιπορθ-": (8, -4)}
for r in rows:
    x, y, k = float(r["pca_1"]), float(r["pca_2"]), r["stem_key"]
    focus = k == "πολυτροπ-"
    ax.scatter(x, y, s=110 if focus else 70, marker="D" if focus else "o",
               color="#b23a48" if focus else "#4a6f8a", edgecolor="white", linewidth=0.8, zorder=3)
    dx, dy = off.get(k, (8, 4))
    ax.annotate(k, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=12,
                color="#b23a48" if focus else "black", fontweight="bold" if focus else "normal")
ax.set_xlabel(f"PC 1 ({v1}% of variance)")
ax.set_ylabel(f"PC 2 ({v2}% of variance)")
ax.grid(color="#d7dde4", lw=0.6, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.margins(x=0.16, y=0.08)
fig.tight_layout()
fig.savefig(out, dpi=300)
