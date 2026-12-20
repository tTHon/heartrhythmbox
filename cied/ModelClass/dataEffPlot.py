import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

rows = [
    ("encoder", 0.25, "s42", 1298, 115, 0.911402, 0.78817,  0.374591, 0.054328),
    ("encoder", 0.25, "s43", 1298, 102, 0.921418, 0.798728, 0.341753, 0.041850),
    ("encoder", 0.25, "s44", 1298, 113, 0.912943, 0.780605, 0.353796, 0.039936),
    ("encoder", 0.50, "s42", 1298,  63, 0.951464, 0.888136, 0.161892, 0.028464),
    ("encoder", 0.50, "s43", 1298,  67, 0.948382, 0.884376, 0.194789, 0.027867),
    ("encoder", 0.50, "s44", 1298,  50, 0.961479, 0.901053, 0.163312, 0.020046),
    ("encoder", 1.00, "s42", 1298,  24, 0.981510, 0.952036, 0.108078, 0.011570),
    ("encoder", 1.00, "s43", 1298,  24, 0.981510, 0.948861, 0.097449, 0.010683),
    ("encoder", 1.00, "s44", 1298,  28, 0.978428, 0.947733, 0.104936, 0.011276),
    ("imagenet", 0.25, "s42", 1298, 192, 0.852080, 0.652954, 0.584990, 0.063043),
    ("imagenet", 0.25, "s43", 1298, 183, 0.859014, 0.675286, 0.533564, 0.055170),
    ("imagenet", 0.25, "s44", 1298, 196, 0.848998, 0.644879, 0.599700, 0.069014),
    ("imagenet", 0.50, "s42", 1298, 113, 0.912943, 0.801609, 0.319573, 0.040292),
    ("imagenet", 0.50, "s43", 1298, 109, 0.916025, 0.786225, 0.305934, 0.039366),
    ("imagenet", 0.50, "s44", 1298, 122, 0.906009, 0.764399, 0.342419, 0.048511),
    ("imagenet", 1.00, "s42", 1298,  47, 0.963790, 0.910518, 0.129649, 0.015894),
    ("imagenet", 1.00, "s43", 1298,  56, 0.956857, 0.902978, 0.142146, 0.022376),
    ("imagenet", 1.00, "s44", 1298,  45, 0.965331, 0.913252, 0.119742, 0.017339),
    ("scratch",  1.00, "s43", 1298, 377, 0.709553, 0.611087, 0.891181, 0.045442),
]
df = pd.DataFrame(rows, columns=["method", "frac", "seed", "n", "err", "acc", "f1", "loss", "ece"])

plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)

# Panel A: Accuracy data-efficiency curve (mean + min-max/SD + individual seed dots)
ax = axes[0]
fracs = [0.25, 0.5, 1.0]
x_pos = np.arange(len(fracs))

styles = {
    "encoder":  {"color": "#1b6ca8", "marker": "o", "label": "CIED Encoder (3 seeds)"},
    "imagenet": {"color": "#d95f02", "marker": "s", "label": "ImageNet (3 seeds)"},
}

for m, st in styles.items():
    sub = df[df["method"] == m]
    means = [sub[sub["frac"] == f]["acc"].mean() * 100 for f in fracs]
    mins  = [sub[sub["frac"] == f]["acc"].min()  * 100 for f in fracs]
    maxs  = [sub[sub["frac"] == f]["acc"].max()  * 100 for f in fracs]
    ax.fill_between(x_pos, mins, maxs, color=st["color"], alpha=0.15)
    ax.plot(x_pos, means, color=st["color"], marker=st["marker"], lw=2.4, markersize=7, label=st["label"])
    # jittered seed dots
    offsets = {"s42": -0.06, "s43": 0.0, "s44": 0.06}
    for seed, off in offsets.items():
        s_vals = [sub[(sub["frac"] == f) & (sub["seed"] == seed)]["acc"].values[0] * 100 for f in fracs]
        ax.scatter(x_pos + off, s_vals, color=st["color"], s=26, alpha=0.75, zorder=4)
    for xi, mu in zip(x_pos, means):
        dy = 0.85 if m == "encoder" else -1.55
        ax.text(xi, mu + dy, f"{mu:.2f}%", ha="center", va="bottom" if dy > 0 else "top",
                fontsize=9, fontweight="bold", color=st["color"])

# Scratch single-seed reference at frac=1.0
sc_acc = df[df["method"] == "scratch"]["acc"].values[0] * 100
ax.scatter([2], [sc_acc], color="#666666", marker="^", s=85, zorder=5, label="Scratch (n=1, s43)")
ax.text(2, sc_acc + 1.3, f"{sc_acc:.2f}%", ha="center", fontsize=8.5, color="#444444")

# Tie-point dashed connectors
enc_05 = df[(df["method"] == "encoder") & (df["frac"] == 0.5)]["acc"].mean() * 100
img_10 = df[(df["method"] == "imagenet") & (df["frac"] == 1.0)]["acc"].mean() * 100
ax.annotate("Δ = -0.82 pp", xy=(1, enc_05), xytext=(1.48, 96.7),
            arrowprops=dict(arrowstyle="->", lw=1.1, ls="--", color="#444444"),
            fontsize=8.5, color="#333333")

ax.set_xticks(x_pos)
ax.set_xticklabels(["25% (0.25)", "50% (0.50)", "100% (1.00)"])
ax.set_xlabel("Training Data Fraction")
ax.set_ylabel("Pooled OOF Accuracy (%)")
ax.set_ylim(69, 100.5)
ax.set_title("A. Data-Efficiency Curve (Mean, Min–Max & Seeds)")
ax.grid(axis="y", linestyle=":", alpha=0.5)
ax.legend(loc="lower right", frameon=True, fontsize=8.2)

# Panel B: Macro F1 vs Log Loss (3-seed mean + error bars)
ax2 = axes[1]
for m, st in styles.items():
    sub = df[df["method"] == m]
    for f in fracs:
        ff = sub[sub["frac"] == f]
        mx, sx = ff["loss"].mean(), ff["loss"].std()
        my, sy = ff["f1"].mean(), ff["f1"].std()
        ax2.errorbar(mx, my, xerr=sx, yerr=sy, fmt=st["marker"], color=st["color"],
                     ecolor=st["color"], elinewidth=1.3, capsize=3, markersize=7.5)
        dx = 0.015 if m == "encoder" else 0.015
        dy = 0.012 if f != 1.0 else -0.025
        ax2.text(mx + dx, my + dy, f"{m[:3].upper()} {int(f*100)}%", fontsize=8.2, color=st["color"])
    # connect trajectory
    pts = [(sub[sub["frac"] == f]["loss"].mean(), sub[sub["frac"] == f]["f1"].mean()) for f in fracs]
    ax2.plot([p[0] for p in pts], [p[1] for p in pts], color=st["color"], ls="--", lw=1.4, alpha=0.7)

sc = df[df["method"] == "scratch"].iloc[0]
ax2.scatter([sc["loss"]], [sc["f1"]], color="#666666", marker="^", s=85)
ax2.text(sc["loss"] - 0.03, sc["f1"] + 0.02, "SCR 100% (n=1)", fontsize=8.2, color="#444444", ha="right")

ax2.set_xlabel("Pooled OOF Log Loss (lower is better)")
ax2.set_ylabel("Macro F1 (higher is better)")
ax2.set_xlim(0.05, 0.96)
ax2.set_ylim(0.57, 0.99)
ax2.set_title("B. Calibration & Macro F1 Trajectory (Mean ± SD)")
ax2.grid(True, linestyle=":", alpha=0.5)

plt.tight_layout()
plt.savefig("modelclass_3seed_dataeff.png", dpi=180, bbox_inches="tight")
print("Saved modelclass_3seed_dataeff.png")