import sys, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
src, out = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src, encoding="utf-8")))
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 12})
fig, ax = plt.subplots(figsize=(9, 7))
off = {"Verity": (-52, 8), "Fitzgerald": (8, 6), "Cowper": (8, -12), "Butler": (8, -10)}
for r in rows:
    x, y = float(r["pca_1"]), float(r["pca_2"])
    ax.scatter(x, y, s=70, color="#4a6f8a", edgecolor="white", linewidth=0.8, zorder=3)
    dx, dy = off.get(r["translation_id"], (8, 4))
    ax.annotate(r["translation_id"], (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=12)
ax.set_xlabel("PC 1 (18.8% of variance)")
ax.set_ylabel("PC 2 (14.7% of variance)")
ax.grid(color="#d7dde4", lw=0.6, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.margins(x=0.15, y=0.08)
fig.tight_layout()
fig.savefig(out, dpi=300)
