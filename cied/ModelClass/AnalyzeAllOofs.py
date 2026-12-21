"""
Module for analyzing and comparing out-of-fold (OOF) predictions from multiple models.
This module reads OOF CSV files, computes various metrics (accuracy, F1 score, log loss, Brier score, ECE), performs paired McNemar tests for models with the same seed, and generates a summary CSV and a data-efficiency plot comparing different training fractions and methods.
run exportOof.py first to generate the OOF CSV files. 
"""
import re
from itertools import combinations
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm
from sklearn.metrics import accuracy_score, f1_score, log_loss

OOF_NAME_RE = re.compile(
    r"^(?P<method>[a-zA-Z0-9-]+)_frac(?P<frac>[0-9.]+)_s(?P<seed>\d+)$"
)

def parse_oof_stem(stem: str) -> tuple[str, float, str]:
    clean = stem.removeprefix("oof_")
    m = OOF_NAME_RE.match(clean)
    if not m:
        raise ValueError(f"ชื่อไฟล์ไม่ตรงรูปแบบ oof_<method>_frac<frac>_s<seed>: {stem}")
    return m.group("method"), float(m.group("frac")), f"s{m.group('seed')}"

def compute_ece(y_true_idx: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true_idx).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf <= bins[i + 1]) if i == 0 else (conf > bins[i]) & (conf <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / len(conf)) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)

def wilson_ci_pct(n_correct: int, n_total: int, alpha: float = 0.05) -> tuple[float, float]:
    z = norm.ppf(1.0 - alpha / 2.0)
    p = n_correct / n_total
    denom = 1.0 + (z ** 2) / n_total
    center = (p + (z ** 2) / (2.0 * n_total)) / denom
    half = z * np.sqrt((p * (1.0 - p) + (z ** 2) / (4.0 * n_total)) / n_total) / denom
    return float((center - half) * 100.0), float((center + half) * 100.0)

def _ddof1_std(series: pd.Series, scale: float = 1.0) -> float:
    return float(series.std(ddof=1) * scale) if len(series) > 1 else np.nan

def run_comparison(oof_dir: Path, stems: list[str] | None = None):
    oof_dir = Path(oof_dir)
    if stems is None:
        files = sorted(
            p for p in oof_dir.glob("*.csv")
            if not p.stem.startswith("compare_")
        )
    else:
        files = [oof_dir / (s if s.endswith(".csv") else f"{s}.csv") for s in stems]

    if not files:
        raise FileNotFoundError(f"ไม่พบไฟล์ CSV ในโฟลเดอร์: {oof_dir.resolve()}")

    models: dict[str, pd.DataFrame] = {}
    meta: list[dict] = []
    for p in files:
        method, frac, seed = parse_oof_stem(p.stem)
        df = pd.read_csv(p).sort_values(["fold", "ID"]).reset_index(drop=True)
        models[p.stem] = df
        meta.append({"model": p.stem, "method": method, "frac": frac, "seed": seed})

    names = list(models.keys())
    base = models[names[0]]
    for name, df in models.items():
        assert (df["ID"] == base["ID"]).all(), f"ID mismatch in {name}"
        assert (df["fold"] == base["fold"]).all(), f"fold mismatch in {name}"
        assert (df["true"] == base["true"]).all(), f"true mismatch in {name}"

    classes = sorted(base["true"].unique())
    prob_cols = [f"p_{c}" for c in classes]
    class_to_idx = {c: i for i, c in enumerate(classes)}
    y_true = base["true"].to_numpy()
    y_idx = base["true"].map(class_to_idx).to_numpy()

    rows = []
    for m in meta:
        name = m["model"]
        df = models[name]
        probs = df[prob_cols].to_numpy()
        probs = probs / probs.sum(axis=1, keepdims=True)
        y_pred = df["pred"].to_numpy()

        n_samples = len(df)
        n_correct = int((y_true == y_pred).sum())
        ci_lo, ci_hi = wilson_ci_pct(n_correct, n_samples)

        fold_accs, fold_f1s = [], []
        for _, g in df.groupby("fold"):
            fold_accs.append(accuracy_score(g["true"], g["pred"]))
            fold_f1s.append(f1_score(g["true"], g["pred"], average="macro", zero_division=0))

        one_hot = np.eye(len(classes))[y_idx]
        rows.append({
            **m,
            "n_samples": n_samples,
            "n_errors": int(n_samples - n_correct),
            "pooled_acc": accuracy_score(y_true, y_pred),
            "acc_ci95_lo": ci_lo,
            "acc_ci95_hi": ci_hi,
            "fold_acc_mean": float(np.mean(fold_accs)),
            "fold_acc_sd": float(np.std(fold_accs, ddof=1)) if len(fold_accs) > 1 else 0.0,
            "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
            "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
            "log_loss": log_loss(y_true, probs, labels=classes),
            "brier": float(np.mean(np.sum((probs - one_hot) ** 2, axis=1))),
            "ece": compute_ece(y_idx, probs),
        })

    summary_df = pd.DataFrame(rows).sort_values(["method", "frac", "seed"]).reset_index(drop=True)
    summary_df.to_csv(oof_dir / "compare_summary.csv", index=False)

    # Paired McNemar เฉพาะคู่ที่ seed เดียวกัน + Holm-Bonferroni
    mc_rows = []
    meta_by_name = {m["model"]: m for m in meta}
    for a, b in combinations(names, 2):
        if meta_by_name[a]["seed"] != meta_by_name[b]["seed"]:
            continue
        ca = (models[a]["true"] == models[a]["pred"]).to_numpy()
        cb = (models[b]["true"] == models[b]["pred"]).to_numpy()
        a_only = int((ca & ~cb).sum())
        b_only = int((~ca & cb).sum())
        n_disc = a_only + b_only
        p_raw = binomtest(a_only, n=n_disc, p=0.5).pvalue if n_disc > 0 else 1.0
        mc_rows.append({
            "seed": meta_by_name[a]["seed"],
            "model_a": a,
            "model_b": b,
            "a_right_b_wrong": a_only,
            "b_right_a_wrong": b_only,
            "net_gain_a_minus_b": a_only - b_only,
            "p_raw": p_raw,
        })

    mc_df = pd.DataFrame(mc_rows).sort_values("p_raw").reset_index(drop=True)
    m_cnt = len(mc_df)
    adj, running = np.empty(m_cnt), 0.0
    for rank, p in enumerate(mc_df["p_raw"].to_numpy()):
        running = max(running, min(1.0, (m_cnt - rank) * p))
        adj[rank] = running
    mc_df["p_holm"] = adj
    mc_df.to_csv(oof_dir / "compare_mcnemar_same_seed_holm.csv", index=False)

    # Aggregate across seeds for data-efficiency plot
    agg = (
        summary_df.groupby(["method", "frac"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            acc_mean=("pooled_acc", lambda s: float(s.mean() * 100)),
            acc_sd=("pooled_acc", lambda s: _ddof1_std(s, 100.0)),
            acc_ci_lo_mean=("acc_ci95_lo", "mean"),
            acc_ci_hi_mean=("acc_ci95_hi", "mean"),
            f1_mean=("macro_f1", "mean"),
            f1_sd=("macro_f1", lambda s: _ddof1_std(s, 1.0)),
            ll_mean=("log_loss", "mean"),
            ll_sd=("log_loss", lambda s: _ddof1_std(s, 1.0)),
        )
    )

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    style = {
        "encoder": {"color": "#2563eb", "marker": "o", "label": "Encoder (pretrained)"},
        "imagenet": {"color": "#d97706", "marker": "s", "label": "ImageNet"},
    }
    cfg = [
        ("acc_mean", "acc_sd", "Pooled Accuracy (%) + Wilson 95% CI", (81, 101.5), True),
        ("f1_mean", "f1_sd", "Macro F1", (0.60, 1.00), False),
        ("ll_mean", "ll_sd", "Log Loss (lower = better)", (0.0, 0.66), False),
    ]
    for ax, (m_col, sd_col, title, ylim, is_pct) in zip(axes, cfg):
        for method in ["encoder", "imagenet"]:
            sub = agg[agg["method"] == method].sort_values("frac")
            st = style[method]
            x = sub["frac"].to_numpy() * 100
            y = sub[m_col].to_numpy()

            ax.plot(x, y, marker=st["marker"], lw=2.2, ms=7, color=st["color"], label=st["label"])
            if is_pct:
                yerr_lo = np.maximum(0.0, y - sub["acc_ci_lo_mean"].to_numpy())
                yerr_hi = np.maximum(0.0, sub["acc_ci_hi_mean"].to_numpy() - y)
                ax.errorbar(
                    x, y, yerr=np.vstack([yerr_lo, yerr_hi]),
                    fmt="none", ecolor=st["color"], elinewidth=1.6, capsize=4
                )
            else:
                multi = sub["n_seeds"].to_numpy() > 1
                if multi.any():
                    yerr = sub[sd_col].fillna(0.0).to_numpy()
                    ax.errorbar(x[multi], y[multi], yerr=yerr[multi], fmt="none", ecolor=st["color"], capsize=4)

            for xi, yi, ns in zip(x, y, sub["n_seeds"]):
                txt = f"{yi:.2f}%" if is_pct else f"{yi:.3f}"
                if ns == 1:
                    txt += " (s42)"
                ax.text(
                    xi, yi + (ylim[1] - ylim[0]) * 0.035, txt,
                    ha="center", va="bottom", fontsize=8, color=st["color"], fontweight="bold"
                )
        ax.set_title(title)
        ax.set_xlabel("Training Data Fraction (%)")
        ax.set_xticks(sorted(agg["frac"].unique() * 100))
        ax.set_ylim(*ylim)
        ax.grid(True, linestyle="--", alpha=0.4)
        if is_pct:
            ax.legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(oof_dir / "data_efficiency_encoder_vs_imagenet.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return summary_df, mc_df

if __name__ == "__main__":
    oof_dir = Path(r"C:\CIEDID_data\ModelClass\models\epoch_25_lrslice(1e-5, 1e-3)\all oof")

    csv_files = sorted(
        p for p in oof_dir.glob("*.csv")
        if not p.stem.startswith("compare_")
    )
    print(f"Found {len(csv_files)} CSV files:", [p.name for p in csv_files])

    summary_df, mc_df = run_comparison(oof_dir)

    print("\n=== SUMMARY ===")
    print(summary_df[["model", "pooled_acc", "acc_ci95_lo", "acc_ci95_hi", "macro_f1", "log_loss"]].to_string(index=False))

    print("\n=== MCNEMAR (SAME SEED, HOLM) ===")
    print(mc_df.to_string(index=False))

    print("\nSaved files to:", oof_dir.resolve())