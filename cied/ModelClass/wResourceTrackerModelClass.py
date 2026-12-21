"""
finetune_modelclass.py
========================
Stage IV: CIED specific-model classification, fine-tuned ResNet-50 on the
same 256x256 generator crops used for Stage III (crop_image/{ID}_crop.png).
...
[ADDED: Resource measurement via ResourceTracker -> resource_metrics.json & resource_summary.csv]
"""

import argparse
import csv
import json
import pathlib
import platform
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from fastai.vision.all import *
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import confusion_matrix, classification_report, balanced_accuracy_score

# ── Windows/Linux path-class fix (same as other scripts in the pipeline) ──
if platform.system() == 'Windows':
    pathlib.PosixPath = pathlib.WindowsPath
else:
    pathlib.WindowsPath = pathlib.PosixPath

# ── PyTorch 2.6+ fix ────────────────────────────────────────────────────
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

warnings.filterwarnings("ignore")


def parse_lr_arg(value):
    value = value.strip()
    if value.startswith("slice(") and value.endswith(")"):
        inner = value[len("slice("):-1]
        parts = [p.strip() for p in inner.split(",") if p.strip()]
        return slice(float(parts[0]), float(parts[1]))
    return float(value)


# ==============================
# 0. RESOURCE MEASUREMENT HELPERS
# ==============================
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def estimate_flops_optional(model, img_size, device):
    """Best-effort FLOPs/MACs using fvcore or thop if installed; returns None otherwise."""
    model.eval()
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    try:
        from fvcore.nn import FlopCountAnalysis
        flops = float(FlopCountAnalysis(model, dummy).total())
        return {"backend": "fvcore", "flops": flops, "gflops": flops / 1e9}
    except Exception:
        pass
    try:
        from thop import profile
        macs, _ = profile(model, inputs=(dummy,), verbose=False)
        return {"backend": "thop", "macs": float(macs), "gmacs": float(macs) / 1e9}
    except Exception:
        return None


class PhaseTimer:
    """Context manager measuring wall-clock seconds and CUDA peak allocated/reserved MB."""
    def __init__(self, device):
        self.device = device
        self.is_cuda = (device.type == "cuda")
        self.elapsed_sec = 0.0
        self.peak_alloc_mb = None
        self.peak_reserved_mb = None

    def __enter__(self):
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        self.elapsed_sec = time.perf_counter() - self._t0
        if self.is_cuda:
            self.peak_alloc_mb = torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
            self.peak_reserved_mb = torch.cuda.max_memory_reserved(self.device) / (1024 ** 2)


def benchmark_inference(learner, dls, device, img_size, warmup=5, batch_size_bench=1):
    """Measure single-image & batch inference latency, throughput, and peak CUDA memory."""
    model = learner.model
    model.eval()
    is_cuda = (device.type == "cuda")

    # Pull real normalized tensors from valid_dl if available, else synthetic
    try:
        batch_x, _ = next(iter(dls.valid))
        batch_x = batch_x.to(device)
    except Exception:
        batch_x = torch.randn(max(batch_size_bench, dls.bs), 3, img_size, img_size, device=device)

    single_x = batch_x[:1]
    multi_x = batch_x[:min(batch_size_bench, batch_x.shape[0])]

    def _run_bench(inp, n_runs):
        times_ms = []
        if is_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            for i in range(n_runs + warmup):
                if is_cuda:
                    start_ev = torch.cuda.Event(enable_timing=True)
                    end_ev = torch.cuda.Event(enable_timing=True)
                    start_ev.record()
                    _ = model(inp)
                    end_ev.record()
                    torch.cuda.synchronize(device)
                    dt_ms = start_ev.elapsed_time(end_ev)
                else:
                    t0 = time.perf_counter()
                    _ = model(inp)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                if i >= warmup:
                    times_ms.append(dt_ms)
        arr = np.array(times_ms, dtype=float)
        peak_mb = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)) if is_cuda else None
        return {
            "n_runs": n_runs,
            "mean_ms": float(arr.mean()),
            "median_ms": float(np.median(arr)),
            "p95_ms": float(np.percentile(arr, 95)),
            "peak_alloc_mb": peak_mb,
        }

    single_stats = _run_bench(single_x, n_runs=50)
    batch_stats = _run_bench(multi_x, n_runs=30)
    bs_actual = int(multi_x.shape[0])
    throughput_img_per_sec = (bs_actual * 1000.0 / batch_stats["mean_ms"]) if batch_stats["mean_ms"] > 0 else None

    return {
        "single_image_bs1": single_stats,
        "batch_stats": {**batch_stats, "batch_size": bs_actual, "throughput_img_per_sec": throughput_img_per_sec},
    }


# ==============================
# 1. LABEL / GROUPING / PATH HELPERS
# ==============================
def get_x(r): return r["image_path"]
def get_y(r): return r["ModelClass_grouped"]


def build_grouping_map(pool_df, min_count):
    counts = pool_df["ModelClass"].value_counts()
    keep = set(counts[counts >= min_count].index)
    mapping = {c: (c if c in keep else "Other") for c in counts.index}
    n_grouped_classes = len(counts) - len(keep)
    n_grouped_images = int(counts[~counts.index.isin(keep)].sum())
    print(f"🗂️  Class grouping (min_count={min_count}): "
          f"{len(keep)} kept as-is, {n_grouped_classes} classes "
          f"({n_grouped_images} images) grouped into 'Other'")
    return mapping


def build_dataframe(args):
    cols = ["ID", "ModelClass", "FinalTest"] + ([args.patient_col] if args.patient_col else [])
    df = pd.read_csv(args.labels_csv, usecols=cols)
    df["ID"] = df["ID"].astype(str)
    df["image_path"] = df["ID"].apply(lambda i: str((args.crop_dir / f"{i}_crop.png").resolve()))

    missing_img = ~df["image_path"].apply(lambda p: pathlib.Path(p).exists())
    if missing_img.sum():
        print(f"⚠️  {missing_img.sum()} rows missing image in {args.crop_dir} — dropped.")
    df = df.loc[~missing_img].reset_index(drop=True)

    missing_label = df["ModelClass"].isna()
    if missing_label.sum():
        print(f"⚠️  {missing_label.sum()} rows have no ModelClass label — dropped.")
        df = df.loc[~missing_label].reset_index(drop=True)

    test_df = df[df["FinalTest"] == 1].reset_index(drop=True)
    pool_df = df[df["FinalTest"] == 0].reset_index(drop=True)
    print(f"📂 Train/CV pool: {len(pool_df)}   Held-out pipeline test set (excluded): {len(test_df)}")

    mapping = build_grouping_map(pool_df, args.min_class_count)
    pool_df["ModelClass_grouped"] = pool_df["ModelClass"].map(mapping)
    test_df["ModelClass_grouped"] = test_df["ModelClass"].map(lambda c: mapping.get(c, "Other"))

    test_df.to_csv(args.output_dir / "held_out_pipeline_test_set.csv", index=False)

    class_names = sorted(pool_df["ModelClass_grouped"].unique().tolist())
    print(f"Classes after grouping ({len(class_names)}): {class_names}")
    print("Pool distribution (grouped):")
    print(pool_df["ModelClass_grouped"].value_counts())

    if args.fold == -1:
        train_idx, valid_idx = train_test_split(
            pool_df.index, test_size=args.valid_split,
            stratify=pool_df["ModelClass_grouped"], random_state=42
        )
        pool_df["is_valid"] = False
        pool_df.loc[valid_idx, "is_valid"] = True
        print(f"📂 Single split: train={len(train_idx)}  val={len(valid_idx)}")
    else:
        if args.fold >= args.n_splits:
            raise ValueError(f"--fold {args.fold} out of range for --n_splits {args.n_splits}")
        skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=42)
        splits = list(skf.split(pool_df, pool_df["ModelClass_grouped"]))
        train_idx, valid_idx = splits[args.fold]
        pool_df["is_valid"] = False
        pool_df.loc[pool_df.index[valid_idx], "is_valid"] = True
        print(f"📂 CV fold {args.fold+1}/{args.n_splits}: train={len(train_idx)}  val={len(valid_idx)}")

    if args.train_frac < 1.0:
        tr = pool_df[~pool_df["is_valid"]]
        keep_idx = []
        for _, g in tr.groupby("ModelClass_grouped"):
            order = np.random.RandomState(args.seed).permutation(len(g))
            k = max(1, int(np.ceil(args.train_frac * len(g))))
            keep_idx.extend(g.index[order[:k]].tolist())
        n_before = len(tr)
        pool_df = pool_df.loc[sorted(keep_idx) + pool_df.index[pool_df["is_valid"]].tolist()]
        pool_df = pool_df.sort_index().reset_index(drop=True)
        print(f"[subsample] train_frac={args.train_frac}: train {n_before} -> {int((~pool_df['is_valid']).sum())} "
              f"(val unchanged: {int(pool_df['is_valid'].sum())})")

    return pool_df, class_names, mapping


def compute_class_weights(df, class_names):
    train_counts = df.loc[~df["is_valid"], "ModelClass_grouped"].value_counts()
    counts = np.array([train_counts.get(c, 0) for c in class_names], dtype=float)
    counts = np.clip(counts, 1, None)
    weights = counts.sum() / (len(class_names) * counts)
    print("Class weights (inverse frequency, from train split):")
    for c, w in zip(class_names, weights):
        print(f"  {c}: {w:.3f}")
    return torch.tensor(weights, dtype=torch.float32)


# ==============================
# 2. ENCODER-ONLY TRANSFER
# ==============================
def load_pretrained_encoder(learner, path):
    device = next(learner.model.parameters()).device
    old = load_learner(path, cpu=True)
    old_body_state = old.model[0].state_dict()
    new_body_state = learner.model[0].state_dict()

    loaded = skipped = 0
    for k, v in old_body_state.items():
        if k in new_body_state and new_body_state[k].shape == v.shape:
            new_body_state[k] = v.to(device)
            loaded += 1
        else:
            skipped += 1
    learner.model[0].load_state_dict(new_body_state)
    print(f"✅ Encoder (backbone) transferred: {loaded} layers loaded, {skipped} skipped")
    return learner


# ==============================
# 3. FINAL-EPOCH CAPTURE + OOF EXPORT
# ==============================
class SaveFinalEpoch(Callback):
    def __init__(self, path):
        self.path = path

    def after_epoch(self):
        if self.epoch == self.n_epoch - 1:
            torch.save(self.learn.model.state_dict(), self.path)


def write_oof(learner, df, class_names, path, fold, patient_col=None):
    probs, targs = learner.get_preds()
    val_df = df[df["is_valid"]].reset_index(drop=True)
    assert len(val_df) == len(probs), "validation ordering mismatch"
    out = pd.DataFrame({
        "ID": val_df["ID"],
        "fold": fold,
        "true": [class_names[i] for i in targs.numpy()],
        "pred": [class_names[i] for i in probs.argmax(1).numpy()],
    })
    assert (out["true"].values == val_df["ModelClass_grouped"].values).all(), \
        "dataloader order != dataframe order"
    if patient_col:
        out.insert(2, "patient", val_df[patient_col].values)
    for j, c in enumerate(class_names):
        out[f"p_{c}"] = probs[:, j].numpy()
    out.to_csv(path, index=False)
    return out, probs, targs


# ==============================
# 4. MAIN
# ==============================
def finetune(args):
    set_seed(args.seed, reproducible=True)
    tag = f"{args.init}_frac{args.train_frac:g}_seed{args.seed}"
    out = pathlib.Path(args.output_dir) / tag / (f"fold_{args.fold}" if args.fold >= 0 else "single_split")
    out.mkdir(parents=True, exist_ok=True)
    args.output_dir = pathlib.Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"📁 Output dir: {out}")

    df, class_names, grouping_map = build_dataframe(args)
    n_train = int((~df["is_valid"]).sum())
    n_val = int(df["is_valid"].sum())
    weights_tensor = compute_class_weights(df, class_names)

    csv_path = out / "training_history.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["# TRAINING CONFIG", datetime.now().strftime("%Y-%m-%d %H:%M")])
        for k, v in {
            "img_size": args.img_size, "batch_size": args.batch_size,
            "epochs_head": args.epochs_head, "epochs_full": args.epochs_full,
            "backbone": "resnet50", "grad_accum": args.grad_accum,
            "lr_head": args.lr_head, "lr_full": args.lr_full,
            "pretrained_path": args.pretrained_path,
            "min_class_count": args.min_class_count,
            "seed": args.seed,
            "init": args.init, "train_frac": args.train_frac, "lr_scratch": args.lr_scratch,
            "patient_col": args.patient_col,
            "n_train": n_train, "n_val": n_val,
            "classes": class_names,
        }.items():
            writer.writerow([f"# {k}", v])
        writer.writerow([])
    pd.Series(grouping_map, name="grouped_into").to_csv(out / "class_grouping_map.csv")

    dblock = DataBlock(
        blocks=(ImageBlock, CategoryBlock(vocab=class_names)),
        get_x=get_x, get_y=get_y,
        splitter=ColSplitter(col='is_valid'),
        item_tfms=Resize(args.img_size, method='pad', pad_mode='zeros'),
        batch_tfms=[
            *aug_transforms(
                do_flip=True, flip_vert=False, max_rotate=15,
                min_zoom=0.9, max_zoom=1.1, max_lighting=0.15,
                max_warp=0.0, p_affine=0.75, p_lighting=0.5,
            ),
            Normalize.from_stats(*imagenet_stats),
        ],
    )
    dls = dblock.dataloaders(df, bs=args.batch_size, num_workers=0, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    weights_tensor = weights_tensor.to(device)
    loss_func = CrossEntropyLossFlat(weight=weights_tensor)

    learner = cnn_learner(
        dls, resnet50, loss_func=loss_func, pretrained=(args.init == "imagenet"),
        metrics=[accuracy, BalancedAccuracy(), F1Score(average='macro')],
        cbs=[CSVLogger(fname=str(out / "training_history.csv"), append=True)],
    ).to_fp16()

    if args.init == "busch_enc":
        assert args.pretrained_path, "--init busch_enc needs --pretrained_path"
        print("\n[load] domain-matched pretrained ENCODER only (head stays fresh)")
        learner = load_pretrained_encoder(learner, args.pretrained_path)
    else:
        print(f"\n[load] init={args.init}: Busch encoder NOT loaded")

    total_params, trainable_params_init = count_parameters(learner.model)
    flops_info = estimate_flops_optional(learner.model, args.img_size, device)

    phase_timers = {}
    total_t0 = time.perf_counter()

    if args.init == "scratch":
        total_ep = args.epochs_head + args.epochs_full
        print(f"\n--- Scratch: full training, {total_ep} epochs, lr_max={args.lr_scratch} ---")
        learner.unfreeze()
        learner.path = out
        learner.model_dir = ""
        final_path = out / "final_epoch_weights.pth"
        with PhaseTimer(device) as pt_scratch:
            learner.fit_one_cycle(
                total_ep, lr_max=args.lr_scratch,
                cbs=[GradientAccumulation(n_acc=args.grad_accum),
                     SaveFinalEpoch(final_path),
                     SaveModelCallback(monitor='balanced_accuracy_score', fname='best_modelclass', with_opt=False)]
            )
        phase_timers["scratch_full"] = {
            "epochs": total_ep,
            "elapsed_sec": pt_scratch.elapsed_sec,
            "peak_alloc_mb": pt_scratch.peak_alloc_mb,
            "peak_reserved_mb": pt_scratch.peak_reserved_mb,
        }
    else:
        print("\n--- Phase 1: Training head (backbone frozen) ---")
        learner.freeze()
        with PhaseTimer(device) as pt_head:
            learner.fit_one_cycle(args.epochs_head, args.lr_head,
                                   cbs=GradientAccumulation(n_acc=args.grad_accum))
        phase_timers["phase1_head"] = {
            "epochs": args.epochs_head,
            "elapsed_sec": pt_head.elapsed_sec,
            "peak_alloc_mb": pt_head.peak_alloc_mb,
            "peak_reserved_mb": pt_head.peak_reserved_mb,
        }

        print("\n--- Phase 2: Full fine-tuning ---")
        learner.unfreeze()
        learner.path = out
        learner.model_dir = ""
        final_path = out / "final_epoch_weights.pth"
        with PhaseTimer(device) as pt_full:
            learner.fit_one_cycle(
                args.epochs_full, lr_max=args.lr_full,
                cbs=[GradientAccumulation(n_acc=args.grad_accum),
                     SaveFinalEpoch(final_path),
                     SaveModelCallback(monitor='balanced_accuracy_score', fname='best_modelclass', with_opt=False)]
            )
        phase_timers["phase2_full"] = {
            "epochs": args.epochs_full,
            "elapsed_sec": pt_full.elapsed_sec,
            "peak_alloc_mb": pt_full.peak_alloc_mb,
            "peak_reserved_mb": pt_full.peak_reserved_mb,
        }

    total_train_sec = time.perf_counter() - total_t0

    # OOF exports
    torch.save(learner.model.state_dict(), out / "best_ckpt_weights.pth")
    best_oof, _, _ = write_oof(learner, df, class_names, out / "oof_best_ckpt.csv",
                               args.fold, args.patient_col)
    learner.model.load_state_dict(torch.load(final_path, map_location=device))
    final_oof, preds, targs = write_oof(learner, df, class_names, out / "oof_final_epoch.csv",
                                        args.fold, args.patient_col)
    acc_final = float((final_oof["true"] == final_oof["pred"]).mean())
    acc_best = float((best_oof["true"] == best_oof["pred"]).mean())
    bal_acc_final = float(balanced_accuracy_score(final_oof["true"], final_oof["pred"]))

    print(f"\n🔎 Fold {args.fold}: accuracy FINAL epoch = {acc_final:.4f} | "
          f"BEST checkpoint = {acc_best:.4f} (selection-bias gap = {acc_best - acc_final:+.4f})")

    pred_labels = preds.argmax(dim=1).numpy()
    targ_labels = targs.numpy()
    print(classification_report(targ_labels, pred_labels, labels=list(range(len(class_names))),
                                 target_names=class_names, digits=3, zero_division=0))
    cm = confusion_matrix(targ_labels, pred_labels, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(class_names)), max(5, 0.5 * len(class_names))))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(class_names))); ax.set_xticklabels(class_names, rotation=90, ha='right', fontsize=7)
    ax.set_yticks(range(len(class_names))); ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    weights_path = out / "modelclass_classifier_weights.pth"
    torch.save(learner.model.state_dict(), weights_path)
    with open(out / "class_names.txt", "w") as f:
        f.write("\n".join(class_names))

    # Inference benchmark + artifact sizes
    inf_stats = benchmark_inference(learner, dls, device, args.img_size, warmup=5, batch_size_bench=args.batch_size)
    weights_size_mb = weights_path.stat().st_size / (1024 ** 2)
    peak_train_alloc_mb = max(
        (v["peak_alloc_mb"] for v in phase_timers.values() if v["peak_alloc_mb"] is not None),
        default=None,
    )

    resource_report = {
        "timestamp": datetime.now().isoformat(),
        "run_tag": tag,
        "fold": args.fold,
        "seed": args.seed,
        "init": args.init,
        "train_frac": args.train_frac,
        "n_train": n_train,
        "n_val": n_val,
        "n_classes": len(class_names),
        "img_size": args.img_size,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "platform": platform.platform(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "total_params": total_params,
        "trainable_params_init": trainable_params_init,
        "flops_estimate": flops_info,
        "weights_file_mb": round(weights_size_mb, 3),
        "training": {
            "total_wall_sec": round(total_train_sec, 3),
            "peak_alloc_mb": round(peak_train_alloc_mb, 2) if peak_train_alloc_mb is not None else None,
            "phases": phase_timers,
        },
        "inference": inf_stats,
        "metrics_oof_final": {
            "accuracy": acc_final,
            "balanced_accuracy": bal_acc_final,
            "best_ckpt_accuracy": acc_best,
            "selection_bias_gap": acc_best - acc_final,
        },
    }

    with open(out / "resource_metrics.json", "w") as f:
        json.dump(resource_report, f, indent=2)

    summary_row = {
        "run_tag": tag,
        "fold": args.fold,
        "init": args.init,
        "train_frac": args.train_frac,
        "n_train": n_train,
        "total_params": total_params,
        "weights_file_mb": round(weights_size_mb, 3),
        "train_wall_sec": round(total_train_sec, 2),
        "train_peak_alloc_mb": round(peak_train_alloc_mb, 1) if peak_train_alloc_mb is not None else None,
        "inf_bs1_mean_ms": round(inf_stats["single_image_bs1"]["mean_ms"], 3),
        "inf_bs1_p95_ms": round(inf_stats["single_image_bs1"]["p95_ms"], 3),
        "inf_throughput_img_s": round(inf_stats["batch_stats"]["throughput_img_per_sec"], 2)
        if inf_stats["batch_stats"]["throughput_img_per_sec"] is not None else None,
        "acc_final": round(acc_final, 4),
        "bal_acc_final": round(bal_acc_final, 4),
    }
    pd.DataFrame([summary_row]).to_csv(out / "resource_summary.csv", index=False)
    print(f"📈 Resource report saved → {out / 'resource_metrics.json'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels_csv", default="C:/CIEDID_data/main_workbook.csv")
    parser.add_argument("--crop_dir", default="C:/CIEDID_data/Images_crop")
    parser.add_argument("--output_dir", default="C:/CIEDID_data/ModelClass/models/resoucesIncluded")
    parser.add_argument("--pretrained_path", default="C:/CIEDID_data/pkl/classification_model.pkl")
    parser.add_argument("--min_class_count", type=int, default=1)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--valid_split", type=float, default=0.2)
    parser.add_argument("--epochs_head", type=int, default=8)
    parser.add_argument("--epochs_full", type=int, default=25)
    parser.add_argument("--lr_head", type=float, default=3e-3)
    parser.add_argument("--lr_full", type=parse_lr_arg, default="slice(1e-5, 1e-3)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patient_col", default=None)
    parser.add_argument("--fold", type=int, default=3)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--init", choices=["busch_enc", "imagenet", "scratch"], default="imagenet")
    parser.add_argument("--train_frac", type=float, default=1.0)
    parser.add_argument("--lr_scratch", type=float, default=1e-3)

    args = parser.parse_args()
    if not 0 < args.train_frac <= 1:
        parser.error("--train_frac must be in (0, 1]")
    args.labels_csv = pathlib.Path(args.labels_csv)
    args.crop_dir = pathlib.Path(args.crop_dir)
    args.output_dir = pathlib.Path(args.output_dir)
    if not args.pretrained_path:
        args.pretrained_path = None

    finetune(args)