"""
This script pools the OOF predictions from all folds of a manufacturer CV run into a single CSV file.
It also checks for problems such as missing folds, duplicated IDs, or missing probability columns.
Fixed for the manufacturer CV runs, it renames the probability column for Vitatron(absent) to p_Vitatron.
Run poolOOFManuf.py first to generate the pooled CSVs, then run oofManufCombine.py to get summary metrics and plots for all runs.

Fixed for the manufacturer CV runs, it renames the probability column for Vitatron(absent) to p_Vitatron.
"""
import argparse
import pathlib
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    recall_score,
)

FILENAME_RE = re.compile(
    r"^oof_(?P<method>[a-zA-Z0-9_-]+?)(?:_frac(?P<frac>[0-9.]+))?(?:_s(?P<seed>\d+))?\.csv$"
)


def parse_oof_filename(path: pathlib.Path):
    m = FILENAME_RE.match(path.name)
    if not m:
        return None
    method = m.group("method")
    frac = float(m.group("frac")) if m.group("frac") is not None else 1.0
    seed = int(m.group("seed")) if m.group("seed") is not None else None
    return method, frac, seed


def wilson_ci95(k: int, n: int):
    if n == 0:
        return (np.nan, np.nan)
    z = 1.959963984540054
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denom
    return (max(0.0, center - half) * 100, min(1.0, center + half) * 100)


def compute_ece(probs: np.ndarray, y_true_idx: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true_idx).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (conf > bins[i]) & (conf <= bins[i + 1]) if i > 0 else (conf >= bins[i]) & (conf <= bins[i + 1])
        if mask.any():
            ece += (mask.sum() / len(conf)) * abs(acc[mask].mean() - conf[mask].mean())
    return float(ece)


def evaluate_oof(df: pd.DataFrame):
    #prob_cols = [c for c in df.columns if c.startswith("p_")]
    prob_cols = [c for c in df.columns if c.startswith("p_") and c not in ("p_pred", "p_true")]
    true_labels = df["true"].replace({"Vitatron(absent)": "Vitatron"})
    pred_labels = df["pred"].replace({"Vitatron(absent)": "Vitatron"})
    classes = sorted(true_labels.unique().tolist())
    # Align probability columns with class order when available
    col_map = {
        ("Vitatron" if c[2:] == "Vitatron(absent)" else c[2:]): c
        for c in prob_cols
    }
    ordered_classes = sorted(set(classes) | set(col_map.keys()))
    class_to_idx = {c: i for i, c in enumerate(ordered_classes)}

    y_true = true_labels.map(class_to_idx).to_numpy()
    y_pred = pred_labels.map(class_to_idx).to_numpy()

    n = len(df)
    n_err = int((y_true != y_pred).sum())  
    acc = accuracy_score(y_true, y_pred)
    ci_lo, ci_hi = wilson_ci95(n - n_err, n)
    bal_acc = recall_score(
        y_true, y_pred, labels=np.unique(y_true), average="macro", zero_division=0
    )
    #labels = list(range(len(ordered_classes)))
    present = sorted(np.unique(y_true).tolist())
    present_names = [ordered_classes[i] for i in present]

    bal_acc = recall_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)
    #macro_f1 = f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    #weighted_f1 = f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)

    # [2] recall รายยี่ห้อ (+ จำนวนจริงใน true เพื่อให้เห็นว่า class หายากมีกี่ราย)
    per_class_recall = recall_score(y_true, y_pred, labels=present, average=None, zero_division=0)
    per_class_n = [int((y_true == i).sum()) for i in present]

    metrics = {
        "n_samples": n,
        "n_errors": n_err,
        "pooled_acc": acc,
        "acc_ci95_lo": ci_lo,
        "acc_ci95_hi": ci_hi,
        "balanced_acc": bal_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
    }
    for name, r, k in zip(present_names, per_class_recall, per_class_n):
        metrics[f"recall_{name}"] = float(r)
        metrics[f"n_true_{name}"] = k
    metrics.update({
        "log_loss": np.nan, "brier": np.nan, "ece": np.nan,
        "fold_acc_mean": np.nan, "fold_acc_sd": np.nan,
    })

    if len(prob_cols) == len(ordered_classes) and all(c in col_map for c in ordered_classes):
        probs = df[[col_map[c] for c in ordered_classes]].to_numpy(dtype=float)
        probs = np.clip(probs, 1e-12, 1.0)
        probs /= probs.sum(axis=1, keepdims=True)
        metrics["log_loss"] = float(log_loss(y_true, probs, labels=list(range(len(ordered_classes)))))
        one_hot = np.eye(len(ordered_classes))[y_true]
        metrics["brier"] = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
        metrics["ece"] = compute_ece(probs, y_true)

    if "fold" in df.columns:
        correct = pd.Series(y_true == y_pred, index=df.index)
        fold_accs = correct.groupby(df["fold"]).mean()
        metrics["fold_acc_mean"] = float(fold_accs.mean())
        metrics["fold_acc_sd"] = float(fold_accs.std(ddof=1)) if len(fold_accs) > 1 else 0.0

    return metrics


def plot_summary(summary_df: pd.DataFrame, per_run_df: pd.DataFrame, out_path: pathlib.Path):
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=180)
    ax_acc, ax_f1 = axes

    palette = {
        "encoder": "#1b6ca8",
        "encoder_new_head": "#1b6ca8",
        "imagenet": "#d95f02",
        "imagenet_new_head": "#d95f02",
        "pretrained_full": "#2b8a3e",
        "pretrained": "#2b8a3e",
        "scratch": "#666666",
    }

    trainable = per_run_df[per_run_df["method"] != "zeroshot"].copy()
    fracs = sorted(trainable["frac"].unique().tolist())
    x_map = {f: i for i, f in enumerate(fracs)}

    for method, grp in trainable.groupby("method"):
        color = palette.get(method, "#444444")
        means, mins, maxs, xs = [], [], [], []
        for f in fracs:
            sub = grp[grp["frac"] == f]
            if sub.empty:
                continue
            xs.append(x_map[f])
            vals = sub["pooled_acc"].to_numpy() * 100
            means.append(vals.mean())
            mins.append(vals.min())
            maxs.append(vals.max())
            # Plot individual seed dots so n=1 vs n>=2 is visually transparent
            jitter = np.linspace(-0.08, 0.08, len(vals)) if len(vals) > 1 else [0.0]
            ax_acc.scatter(np.full_like(vals, x_map[f]) + jitter, vals, color=color, s=28, alpha=0.8, zorder=4)

        if xs:
            ax_acc.plot(xs, means, marker="o", lw=2.2, color=color, label=f"{method} (mean)")
            if any(grp.groupby("frac")["seed"].count().max() >= 2 for _ in [0]):
                ax_acc.fill_between(xs, mins, maxs, color=color, alpha=0.14)

    zs = per_run_df[per_run_df["method"] == "zeroshot"]
    if not zs.empty:
        zs_val = float(zs["pooled_acc"].mean()) * 100
        ax_acc.axhline(zs_val, color="#888888", ls="--", lw=1.4, label=f"zeroshot ref ({zs_val:.2f}%)")

    ax_acc.set_xticks(range(len(fracs)))
    ax_acc.set_xticklabels([f"{int(f * 100)}%" for f in fracs])
    ax_acc.set_xlabel("Training Data Fraction")
    ax_acc.set_ylabel("Pooled OOF Accuracy (%)")
    ax_acc.set_title("A. Manufacturer Data-Efficiency (Seeds & Min–Max)")
    ax_acc.grid(axis="y", ls=":", alpha=0.5)
    ax_acc.legend(loc="lower right", fontsize=8)

    # Panel B: Macro F1 by method & fraction (single-seed markers clearly labeled)
    plot_rows = summary_df[summary_df["method"] != "zeroshot"].copy()
    plot_rows["tag"] = plot_rows.apply(
        lambda r: f"{r['method']} f={r['frac']:g} (n={int(r['n_seeds'])})", axis=1
    )
    plot_rows = plot_rows.sort_values("macro_f1_mean", ascending=True)
    colors = [palette.get(m, "#555555") for m in plot_rows["method"]]
    y_pos = np.arange(len(plot_rows))

    ax_f1.barh(y_pos, plot_rows["macro_f1_mean"] * 100, color=colors, alpha=0.88)
    ax_f1.set_yticks(y_pos)
    ax_f1.set_yticklabels(plot_rows["tag"], fontsize=8)
    ax_f1.set_xlabel("Pooled OOF Macro F1 (%)")
    ax_f1.set_title("B. Macro F1 Across Runs (n = seeds)")
    ax_f1.grid(axis="x", ls=":", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--oof_dir",
        default="C:/CIEDID_data/Manuf/models/allOOfs",
        help="Folder containing oof_*.csv files",
    )
    parser.add_argument(
        "--out_dir",
        default="C:/CIEDID_data/Manuf/models/allOOfs/manuf_oof_summary_out",
        help="Folder to save summary CSVs and plots",
    )
    args = parser.parse_args()

    oof_dir = pathlib.Path(args.oof_dir)
    if not oof_dir.is_dir():
        parser.error(f"--oof_dir does not exist or is not a directory: {oof_dir}")
    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for p in sorted(oof_dir.glob("oof_*.csv")):
        parsed = parse_oof_filename(p)
        if not parsed:
            continue
        method, frac, seed = parsed
        df = pd.read_csv(p)
        missing_columns = {"true", "pred"} - set(df.columns)
        if missing_columns:
            print(f"SKIP  {p.name}: missing required OOF column(s) {sorted(missing_columns)}")
            continue
        m = evaluate_oof(df)
        records.append({
            "file": p.name,
            "method": method,
            "frac": frac,
            "seed": seed if seed is not None else "N/A",
            **m,
        })

    if not records:
        raise RuntimeError(f"No matching oof_*.csv files found in {oof_dir}")

    per_run = pd.DataFrame(records).sort_values(["method", "frac", "seed"])
    per_run.to_csv(out_dir / "manuf_oof_per_run.csv", index=False)

    summary = (
        per_run.groupby(["method", "frac"], dropna=False)
        .agg(
            n_seeds=("file", "count"),
            seeds=("seed", lambda s: ",".join(str(x) for x in s)),
            acc_mean=("pooled_acc", "mean"),
            acc_sd=("pooled_acc", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_sd=("macro_f1", "std"),
            log_loss_mean=("log_loss", "mean"),
            ece_mean=("ece", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(out_dir / "manuf_oof_summary.csv", index=False)
    plot_summary(summary, per_run, out_dir / "manuf_dataeff_summary.png")
    print(summary.to_string(index=False))
    print(f"\nSaved outputs to {out_dir}")


if __name__ == "__main__":
    main()