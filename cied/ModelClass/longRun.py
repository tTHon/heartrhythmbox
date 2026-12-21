"""
finetune_modelclass.py
========================
Stage IV: CIED specific-model classification, fine-tuned ResNet-50 on the
same 256x256 generator crops used for Stage III (crop_image/{ID}_crop.png).
...
longRun.py is the main entry point for running the Stage IV model training and evaluation pipeline. It supports both single-run and batch-run modes, allowing for flexible experimentation with different configurations.
"""

import argparse
import csv
import gc
import pathlib
import platform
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

    # [DATA-EFF] subsample TRAIN rows only (valid untouched)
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
    del old
    print(f"✅ Encoder transferred: {loaded} loaded, {skipped} skipped")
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
    args.labels_csv = pathlib.Path(args.labels_csv)
    args.crop_dir = pathlib.Path(args.crop_dir)
    args.output_dir = pathlib.Path(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.pretrained_path:
        args.pretrained_path = None

    set_seed(args.seed, reproducible=True)
    tag = f"{args.init}_frac{args.train_frac:g}_seed{args.seed}"
    out = args.output_dir / tag / (f"fold_{args.fold}" if args.fold >= 0 else "single_split")
    oof_final_path = out / "oof_final_epoch.csv"

    if args.skip_existing and oof_final_path.exists():
        print(f"⏭️  Skip existing: {oof_final_path}")
        existing = pd.read_csv(oof_final_path)
        acc_final = float((existing["true"] == existing["pred"]).mean())
        return {
            "init": args.init, "train_frac": args.train_frac, "seed": args.seed,
            "fold": args.fold, "n_val": len(existing),
            "n_errors": int((existing["true"] != existing["pred"]).sum()),
            "acc_final": acc_final, "acc_best": np.nan, "status": "skipped",
        }

    out.mkdir(parents=True, exist_ok=True)
    print(f"\n📁 Output dir: {out}")

    df, class_names, grouping_map = build_dataframe(args)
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
            "pretrained_path": str(args.pretrained_path),
            "min_class_count": args.min_class_count,
            "seed": args.seed,
            "init": args.init, "train_frac": args.train_frac, "lr_scratch": args.lr_scratch,
            "patient_col": args.patient_col,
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
    weights_tensor = weights_tensor.to(device)
    loss_func = CrossEntropyLossFlat(weight=weights_tensor)

    learner = cnn_learner(
        dls, resnet50, loss_func=loss_func, pretrained=(args.init == "imagenet"),
        metrics=[accuracy, BalancedAccuracy(), F1Score(average='macro')],
        cbs=[CSVLogger(fname=str(out / "training_history.csv"), append=True)],
    ).to_fp16()

    if args.init == "busch_enc":
        assert args.pretrained_path, "--init busch_enc needs --pretrained_path"
        learner = load_pretrained_encoder(learner, args.pretrained_path)

    final_path = out / "final_epoch_weights.pth"
    if args.init == "scratch":
        total_ep = args.epochs_head + args.epochs_full
        learner.unfreeze()
        learner.path = out
        learner.model_dir = ""
        learner.fit_one_cycle(
            total_ep, lr_max=args.lr_scratch,
            cbs=[GradientAccumulation(n_acc=args.grad_accum),
                 SaveFinalEpoch(final_path),
                 SaveModelCallback(monitor='balanced_accuracy_score', fname='best_modelclass', with_opt=False)]
        )
    else:
        learner.freeze()
        learner.fit_one_cycle(args.epochs_head, args.lr_head,
                               cbs=GradientAccumulation(n_acc=args.grad_accum))
        learner.unfreeze()
        learner.path = out
        learner.model_dir = ""
        learner.fit_one_cycle(
            args.epochs_full, lr_max=args.lr_full,
            cbs=[GradientAccumulation(n_acc=args.grad_accum),
                 SaveFinalEpoch(final_path),
                 SaveModelCallback(monitor='balanced_accuracy_score', fname='best_modelclass', with_opt=False)]
        )

    torch.save(learner.model.state_dict(), out / "best_ckpt_weights.pth")
    best_oof, _, _ = write_oof(learner, df, class_names, out / "oof_best_ckpt.csv",
                               args.fold, args.patient_col)

    learner.model.load_state_dict(torch.load(final_path, map_location=device))
    final_oof, preds, targs = write_oof(learner, df, class_names, oof_final_path,
                                        args.fold, args.patient_col)

    acc_final = float((final_oof["true"] == final_oof["pred"]).mean())
    acc_best = float((best_oof["true"] == best_oof["pred"]).mean())
    n_errors = int((final_oof["true"] != final_oof["pred"]).sum())
    print(f"🔎 Fold {args.fold} [{tag}]: FINAL={acc_final:.4f} | BEST={acc_best:.4f} | errors={n_errors}")

    cm = confusion_matrix(targs.numpy(), preds.argmax(dim=1).numpy(), labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(max(6, 0.5 * len(class_names)), max(5, 0.5 * len(class_names))))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xticks(range(len(class_names))); ax.set_xticklabels(class_names, rotation=90, ha='right', fontsize=7)
    ax.set_yticks(range(len(class_names))); ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True')
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    torch.save(learner.model.state_dict(), out / "modelclass_classifier_weights.pth")
    with open(out / "class_names.txt", "w") as f:
        f.write("\n".join(class_names))

    rec = {
        "init": args.init, "train_frac": args.train_frac, "seed": args.seed,
        "fold": args.fold, "n_val": len(final_oof), "n_errors": n_errors,
        "acc_final": acc_final, "acc_best": acc_best, "status": "ok",
    }

    del learner, dls, loss_func, weights_tensor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def run_batch(base_args):
    inits = ["busch_enc", "imagenet"]
    fracs = [0.25, 0.5, 1.0]
    seeds = [44]
    folds = list(range(base_args.n_splits))

    total = len(inits) * len(fracs) * len(seeds) * len(folds)
    print(f"🚀 Batch start: {total} runs (inits={inits}, fracs={fracs}, seeds={seeds}, folds={folds})")

    records = []
    idx = 0
    for seed in seeds:
        for frac in fracs:
            for init in inits:
                for fold in folds:
                    idx += 1
                    print(f"\n[{idx}/{total}] init={init} frac={frac} seed={seed} fold={fold}")
                    run_args = argparse.Namespace(**vars(base_args))
                    run_args.init = init
                    run_args.train_frac = frac
                    run_args.seed = seed
                    run_args.fold = fold
                    rec = finetune(run_args)
                    records.append(rec)

    summary_path = pathlib.Path(base_args.output_dir) / "batch_seed44_summary.csv"
    pd.DataFrame(records).to_csv(summary_path, index=False)
    print(f"\n✅ Batch complete. Summary saved → {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels_csv", default="C:/CIEDID_data/main_workbook.csv")
    parser.add_argument("--crop_dir", default="C:/CIEDID_data/Images_crop")
    parser.add_argument("--output_dir", default="C:/CIEDID_data/ModelClass/models/epoch_25_lrslice(1e-5, 1e-3)")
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
    parser.add_argument("--seed", type=int, default=44)
    parser.add_argument("--patient_col", default=None)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--init", choices=["busch_enc", "imagenet", "scratch"], default="busch_enc")
    parser.add_argument("--train_frac", type=float, default=1.0)
    parser.add_argument("--lr_scratch", type=float, default=1e-3)
    parser.add_argument("--single", action="store_true", help="Run only a single CLI configuration instead of batch.")
    parser.add_argument("--no_skip_existing", action="store_true", help="Re-run even if oof_final_epoch.csv exists.")

    args = parser.parse_args()
    args.skip_existing = not args.no_skip_existing

    if args.single:
        if not 0 < args.train_frac <= 1:
            parser.error("--train_frac must be in (0, 1]")
        finetune(args)
    else:
        run_batch(args)