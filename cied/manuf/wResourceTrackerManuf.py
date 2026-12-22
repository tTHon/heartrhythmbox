"""
finetune_manuf_v5.py
=====================
Finetune classification_manuf.pkl on our CIED chest radiograph dataset.
...
[RES-TRACK] Added ResourceTracker (per-phase wall time, CUDA peak VRAM, params/FLOPs,
checkpoint size, inference latency/throughput -> resource_metrics.json & resource_summary.csv).
"""

import argparse
import copy
import json
import random
from datetime import datetime
import time
import platform
import pathlib
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from fastai.vision.all import load_learner, create_cnn_model, resnet50   # [ABLATION] create_cnn_model, resnet50
from PIL import Image
import pickle
import numpy as np
from tqdm import tqdm

# Windows/Linux path-class fix (pretrained .pkl may be pickled on another OS)
if platform.system() == 'Windows':
    pathlib.PosixPath = pathlib.WindowsPath
else:
    pathlib.WindowsPath = pathlib.PosixPath

# PyTorch 2.6+ fix: torch.load weights_only=False for fastai Learner pickles
_original_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault('weights_only', False)
    return _original_torch_load(*args, **kwargs)
torch.load = _patched_torch_load
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import confusion_matrix

# ────────────────────────────────────────────────
# VOCAB — must match the pretrained model exactly
# ────────────────────────────────────────────────
ORIG_VOCAB = {
    "Biotronik":         0,
    "Boston Scientific": 1,
    "Medtronic":         2,
    "ST. Jude Medical":  3,
    "Vitatron":          4,   # absent in our data → weight=0
}
NUM_ORIG = len(ORIG_VOCAB)   # 5 — head size never changes

CIED_TO_ORIG_NAME = {
    "Biotronik": "Biotronik",
    "BSX":       "Boston Scientific",
    "Medtronic": "Medtronic",
    "Abbott":    "ST. Jude Medical",
}
OUR_CLASSES    = list(CIED_TO_ORIG_NAME.keys())
ABSENT_CLASSES = ["Vitatron"]

ENCODER_PREFIX = "0"

IMG_SIZE     = 224
BATCH_SIZE   = 16
NUM_WORKERS  = 2

P1_EPOCHS    = 36 #production and ablation schedule = 10
P1_LR        = 1e-3
P2_EPOCHS    = 54 #production schedule = 15; ablation schedule = 20
P2_LR        = 1e-4 #production schedule = 1e-5; ablation schedule = 1e-4
WEIGHT_DECAY = 1e-4

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ────────────────────────────────────────────────
# [RES-TRACK] RESOURCE TRACKER
# ────────────────────────────────────────────────
class PhaseTimer:
    """Context manager measuring wall-clock seconds and CUDA peak VRAM (MB)."""
    def __init__(self, device_str: str):
        self.device = torch.device(device_str)
        self.is_cuda = (self.device.type == "cuda")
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


class ResourceTracker:
    """Tracks per-phase timing/VRAM, trainable params, optional FLOPs, and inference latency."""
    def __init__(self, run_tag, fold, seed, init_arm, train_frac, img_size, batch_size, device_str):
        self.device_str = device_str
        self.device = torch.device(device_str)
        self.phases = {}
        self._run_t0 = time.perf_counter()
        self.meta = {
            "timestamp": datetime.now().isoformat(),
            "run_tag": run_tag,
            "fold": fold,
            "seed": seed,
            "init": init_arm,
            "train_frac": train_frac,
            "img_size": img_size,
            "batch_size": batch_size,
            "platform": platform.platform(),
            "device": device_str,
            "gpu_name": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
        }
        self.model_info = {}
        self.inference_info = {}

    def record_model(self, model: nn.Module, img_size: int):
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        flops_info = None
        dummy = torch.randn(1, 3, img_size, img_size, device=self.device)
        model.eval()
        try:
            from fvcore.nn import FlopCountAnalysis
            flops = float(FlopCountAnalysis(model, dummy).total())
            flops_info = {"backend": "fvcore", "flops": flops, "gflops": flops / 1e9}
        except Exception:
            try:
                from thop import profile
                macs, _ = profile(model, inputs=(dummy,), verbose=False)
                flops_info = {"backend": "thop", "macs": float(macs), "gmacs": float(macs) / 1e9}
            except Exception:
                flops_info = None
        self.model_info = {
            "total_params": int(total),
            "trainable_params_init": int(trainable),
            "flops_estimate": flops_info,
        }

    def phase(self, name: str, epochs: int, model: nn.Module = None):
        tracker = self

        class _PhaseScope:
            def __init__(self):
                self.timer = PhaseTimer(tracker.device_str)
                self.trainable_params = (
                    sum(p.numel() for p in model.parameters() if p.requires_grad)
                    if model is not None else None
                )

            def __enter__(self):
                self.timer.__enter__()
                return self.timer

            def __exit__(self, exc_type, exc, tb):
                self.timer.__exit__(exc_type, exc, tb)
                tracker.phases[name] = {
                    "epochs": int(epochs),
                    "trainable_params": int(self.trainable_params) if self.trainable_params is not None else None,
                    "elapsed_sec": round(self.timer.elapsed_sec, 3),
                    "sec_per_epoch": round(self.timer.elapsed_sec / max(1, int(epochs)), 3),
                    "peak_alloc_mb": round(self.timer.peak_alloc_mb, 2) if self.timer.peak_alloc_mb is not None else None,
                    "peak_reserved_mb": round(self.timer.peak_reserved_mb, 2) if self.timer.peak_reserved_mb is not None else None,
                }

        return _PhaseScope()

    def benchmark_inference(self, model: nn.Module, loader: DataLoader, img_size: int, batch_size_bench: int = 1, warmup: int = 5):
        model.eval()
        is_cuda = (self.device.type == "cuda")
        try:
            batch_x, _ = next(iter(loader))
            batch_x = batch_x.to(self.device)
        except Exception:
            batch_x = torch.randn(max(batch_size_bench, 1), 3, img_size, img_size, device=self.device)

        single_x = batch_x[:1]
        multi_x = batch_x[:min(batch_size_bench, batch_x.shape[0])]

        def _run_bench(inp, n_runs):
            times_ms = []
            if is_cuda:
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
            with torch.no_grad():
                for i in range(n_runs + warmup):
                    if is_cuda:
                        start_ev = torch.cuda.Event(enable_timing=True)
                        end_ev = torch.cuda.Event(enable_timing=True)
                        start_ev.record()
                        _ = model(inp)
                        end_ev.record()
                        torch.cuda.synchronize(self.device)
                        dt_ms = start_ev.elapsed_time(end_ev)
                    else:
                        t0 = time.perf_counter()
                        _ = model(inp)
                        dt_ms = (time.perf_counter() - t0) * 1000.0
                    if i >= warmup:
                        times_ms.append(dt_ms)
            arr = np.array(times_ms, dtype=float)
            peak_mb = (torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)) if is_cuda else None
            return {
                "n_runs": int(n_runs),
                "mean_ms": round(float(arr.mean()), 3),
                "median_ms": round(float(np.median(arr)), 3),
                "p95_ms": round(float(np.percentile(arr, 95)), 3),
                "peak_alloc_mb": round(float(peak_mb), 2) if peak_mb is not None else None,
            }

        single_stats = _run_bench(single_x, n_runs=50)
        batch_stats = _run_bench(multi_x, n_runs=30)
        bs_actual = int(multi_x.shape[0])
        throughput = (bs_actual * 1000.0 / batch_stats["mean_ms"]) if batch_stats["mean_ms"] > 0 else None

        self.inference_info = {
            "single_image_bs1": single_stats,
            "batch_stats": {
                **batch_stats,
                "batch_size": bs_actual,
                "throughput_img_per_sec": round(float(throughput), 2) if throughput is not None else None,
            },
        }
        return self.inference_info

    def save(self, out_dir: Path, model_path: Path, n_train: int, n_val: int):
        total_wall_sec = time.perf_counter() - self._run_t0
        model_mb = model_path.stat().st_size / (1024 ** 2) if model_path.exists() else None
        peak_alloc = max((v["peak_alloc_mb"] for v in self.phases.values() if v["peak_alloc_mb"] is not None), default=None)
        peak_reserved = max((v["peak_reserved_mb"] for v in self.phases.values() if v["peak_reserved_mb"] is not None), default=None)

        report = {
            **self.meta,
            "n_train": int(n_train),
            "n_val": int(n_val),
            "model": {**self.model_info, "model_file_mb": round(model_mb, 3) if model_mb is not None else None},
            "training": {
                "total_wall_sec": round(total_wall_sec, 3),
                "phase_sum_sec": round(sum(v["elapsed_sec"] for v in self.phases.values()), 3),
                "peak_alloc_mb": peak_alloc,
                "peak_reserved_mb": peak_reserved,
                "phases": self.phases,
            },
            "inference": self.inference_info,
        }
        with open(out_dir / "resource_metrics.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        inf_s1 = self.inference_info.get("single_image_bs1", {})
        inf_bs = self.inference_info.get("batch_stats", {})
        row = {
            "run_tag": self.meta["run_tag"],
            "fold": self.meta["fold"],
            "seed": self.meta["seed"],
            "init": self.meta["init"],
            "train_frac": self.meta["train_frac"],
            "n_train": n_train,
            "n_val": n_val,
            "total_params": self.model_info.get("total_params"),
            "model_file_mb": report["model"]["model_file_mb"],
            "train_wall_sec": report["training"]["total_wall_sec"],
            "phase_sum_sec": report["training"]["phase_sum_sec"],
            "train_peak_alloc_mb": peak_alloc,
            "train_peak_reserved_mb": peak_reserved,
            "inf_bs1_mean_ms": inf_s1.get("mean_ms"),
            "inf_bs1_p95_ms": inf_s1.get("p95_ms"),
            "inf_throughput_img_s": inf_bs.get("throughput_img_per_sec"),
        }
        pd.DataFrame([row]).to_csv(out_dir / "resource_summary.csv", index=False)

        hist_path = out_dir / "training_history.csv"
        if hist_path.exists():
            with open(hist_path, "a", encoding="utf-8") as f:
                f.write(f"\n# RESOURCE SUMMARY: {json.dumps(row, ensure_ascii=False)}\n")

# ────────────────────────────────────────────────
# AUGMENTATION  (CXR-specific) — unchanged
# ────────────────────────────────────────────────
TRAIN_TF = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.RandomCrop(IMG_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

VAL_TF = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((IMG_SIZE + 32, IMG_SIZE + 32)),
    transforms.CenterCrop(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ────────────────────────────────────────────────
# MODEL LOADING  (head preserved, unchanged)
# ────────────────────────────────────────────────
def load_pkl(path: str):
    return load_learner(path, cpu=(DEVICE == "cpu"))


def extract_pytorch_model(obj) -> nn.Module:
    if isinstance(obj, nn.Module):
        return obj
    if hasattr(obj, "model"):
        return obj.model
    raise ValueError(f"ไม่รู้จัก object type: {type(obj)}")


def verify_head(model: nn.Module):
    head = model[1]
    last_linear = None
    for layer in head:
        if isinstance(layer, nn.Linear):
            last_linear = layer
    assert last_linear is not None, "ไม่พบ Linear layer ใน head"
    assert last_linear.out_features == NUM_ORIG, (
        f"output size ไม่ match: {last_linear.out_features} != {NUM_ORIG}\n"
        f"ถ้า vocab เปลี่ยน ให้แก้ ORIG_VOCAB ด้านบน"
    )
    print(f"  head verified: output={last_linear.out_features} class  "
          f"(in_features={last_linear.in_features})")


def set_grad(model: nn.Module, phase: int):
    if phase == 1:
        frozen = trainable = 0
        for name, param in model.named_parameters():
            if name.startswith(ENCODER_PREFIX + "."):
                param.requires_grad = False
                frozen += 1
            else:
                param.requires_grad = True
                trainable += 1
        print(f"  Phase 1 | frozen={frozen}  trainable={trainable} params")
    else:
        for param in model.parameters():
            param.requires_grad = True
        print(f"  Phase 2 | unfreeze ทั้งหมด")


def build_model(args) -> nn.Module:
    if args.init == "pretrained_full":
        model = extract_pytorch_model(load_pkl(args.model))
        verify_head(model)
        return model

    if args.init == "scratch":
        model = create_cnn_model(resnet50, NUM_ORIG, pretrained=False)
        print("  RANDOM-init ResNet-50 body; head is FRESH")
        verify_head(model)
        return model

    model = create_cnn_model(resnet50, NUM_ORIG, pretrained=True)
    if args.init == "encoder_newhead":
        old = extract_pytorch_model(load_pkl(args.model))
        try:
            model[0].load_state_dict(old[0].state_dict(), strict=True)
        except RuntimeError as e:
            raise RuntimeError(
                "Body of the pretrained model does not match fastai resnet50 body "
                "(strict load failed). Check the architecture before running this condition.\n"
                + str(e)) from e
        print(f"  body transferred from pretrained model ({len(old[0].state_dict())} tensors); head is FRESH")
    else:
        print("  ImageNet ResNet-50 body; head is FRESH")
    verify_head(model)
    return model


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ────────────────────────────────────────────────
# DATASET
# ────────────────────────────────────────────────
class CIEDManufDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        img = Image.open(row["image_path"]).convert("RGB")
        img = self.transform(img)
        orig_name = CIED_TO_ORIG_NAME[row["Manuf"]]
        label = ORIG_VOCAB[orig_name]
        return img, label


def _print_rows(title: str, sub: pd.DataFrame, cols, max_rows: int = 50):
    print(f"  {title}: {len(sub)}")
    for _, r in sub.head(max_rows).iterrows():
        print("     " + "  ".join(f"{c}={r[c]}" for c in cols))
    if len(sub) > max_rows:
        print(f"     ... +{len(sub) - max_rows} more (see CSV)")


def load_pool(args):
    df = pd.read_csv(args.labels_csv, usecols=["ID", "Manuf", "FinalTest"])
    n_csv_rows = len(df)
    df["ID"] = df["ID"].astype(str)
    df["image_path"] = df["ID"].apply(lambda i: str((args.crop_dir / f"{i}_crop.png").resolve()))
    print(f"\n── Row accounting ──────────────────────────────")
    print(f"  CSV rows read: {n_csv_rows}")

    missing_mask = ~df["image_path"].apply(lambda p: Path(p).exists())
    n_missing = int(missing_mask.sum())
    if n_missing:
        miss_df = df.loc[missing_mask, ["ID", "Manuf", "FinalTest", "image_path"]] \
                    .rename(columns={"image_path": "expected_path"})
        _print_rows("⚠️  Missing crop images (dropped)", miss_df,
                    ["ID", "Manuf", "FinalTest", "expected_path"])
        print(f"     by FinalTest: {miss_df['FinalTest'].value_counts(dropna=False).to_dict()}")
        miss_csv = args.output_dir / "missing_crop_images.csv"
        miss_df.to_csv(miss_csv, index=False)
        print(f"     saved → {miss_csv}")
        df = df.loc[~missing_mask].reset_index(drop=True)

    csv_ids = set(pd.read_csv(args.labels_csv, usecols=["ID"])["ID"].astype(str))
    crop_ids = {p.stem[:-5] for p in args.crop_dir.glob("*_crop.png")}
    orphans = sorted(crop_ids - csv_ids)
    if orphans:
        print(f"  ⚠️  Orphan crops (in {args.crop_dir.name}, not in CSV): {len(orphans)}")
        print("     " + ", ".join(orphans[:50]) + (" ..." if len(orphans) > 50 else ""))

    bad_ft_mask = ~df["FinalTest"].isin([0, 1])
    n_bad_ft = int(bad_ft_mask.sum())
    if n_bad_ft:
        bad_df = df.loc[bad_ft_mask, ["ID", "Manuf", "FinalTest", "image_path"]]
        _print_rows("⚠️  FinalTest not 0/1 (dropped)", bad_df, ["ID", "Manuf", "FinalTest"])
        bad_csv = args.output_dir / "bad_finaltest_rows.csv"
        bad_df.to_csv(bad_csv, index=False)
        print(f"     saved → {bad_csv}")
        df = df.loc[~bad_ft_mask].reset_index(drop=True)

    unknown_mask = ~df["Manuf"].isin(CIED_TO_ORIG_NAME.keys())
    n_unknown = int(unknown_mask.sum())
    if n_unknown:
        unk_df = df.loc[unknown_mask, ["ID", "Manuf", "FinalTest"]]
        _print_rows("⚠️  Manuf not in CIED_TO_ORIG_NAME (dropped)", unk_df,
                    ["ID", "Manuf", "FinalTest"])
        df = df.loc[~unknown_mask].reset_index(drop=True)

    test_df = df[df["FinalTest"] == 1].reset_index(drop=True)
    pool_df = df[df["FinalTest"] == 0].reset_index(drop=True)
    test_df.to_csv(args.output_dir / "held_out_pipeline_test_set.csv", index=False)

    print(f"  = missing {n_missing} + bad FinalTest {n_bad_ft} + unknown Manuf {n_unknown} "
          f"+ pool {len(pool_df)} + test {len(test_df)} "
          f"= {n_missing + n_bad_ft + n_unknown + len(pool_df) + len(test_df)} "
          f"(CSV rows {n_csv_rows})")
    print(f"────────────────────────────────────────────────")
    print(f"📂 Train/val pool: {len(pool_df)}   Held-out pipeline test set (excluded): {len(test_df)}")
    return pool_df, test_df


def split_pool(pool_df, args, fold: int):
    if fold == -1:
        train_df, val_df = train_test_split(
            pool_df, test_size=args.valid_split,
            stratify=pool_df["Manuf"], random_state=42
        )
        print(f"📂 Single split: train={len(train_df)}  val={len(val_df)}")
    else:
        if fold >= args.n_splits:
            raise ValueError(f"--fold {fold} out of range for --n_splits {args.n_splits}")
        skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=42)
        splits = list(skf.split(pool_df, pool_df["Manuf"]))
        train_idx, val_idx = splits[fold]
        train_df = pool_df.iloc[train_idx]
        val_df = pool_df.iloc[val_idx]
        print(f"📂 CV fold {fold+1}/{args.n_splits}: train={len(train_df)}  val={len(val_df)}")
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def build_loaders(train_df, val_df):
    print(f"\n  train: {len(train_df)} ภาพ  |  val: {len(val_df)} ภาพ")
    print(f"  train Manuf distribution:\n{train_df['Manuf'].value_counts()}")
    print(f"  val Manuf distribution:\n{val_df['Manuf'].value_counts()}")

    train_ds = CIEDManufDataset(train_df, TRAIN_TF)
    val_ds   = CIEDManufDataset(val_df, VAL_TF)

    remapped_targets = [ORIG_VOCAB[CIED_TO_ORIG_NAME[m]] for m in train_df["Manuf"]]
    class_counts = np.bincount(remapped_targets, minlength=NUM_ORIG).astype(float)
    class_weights = torch.zeros(NUM_ORIG)
    for cied_name, orig_name in CIED_TO_ORIG_NAME.items():
        idx = ORIG_VOCAB[orig_name]
        class_weights[idx] = 1.0 / class_counts[idx] if class_counts[idx] > 0 else 0.0

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)

    class_counts_named = {k: int(class_counts[ORIG_VOCAB[v]]) for k, v in CIED_TO_ORIG_NAME.items()}
    return train_loader, val_loader, class_weights, class_counts_named


# ────────────────────────────────────────────────
# TRAIN / EVAL
# ────────────────────────────────────────────────
def run_epoch(model, loader, criterion, optimizer, is_train: bool):
    model.train() if is_train else model.eval()
    total_loss = correct = total = 0
    all_preds, all_labels, all_probs = [], [], []

    desc = "Train" if is_train else "Valid"
    pbar = tqdm(loader, desc=f"  {desc:>5}", leave=False)

    with torch.set_grad_enabled(is_train):
        for imgs, labels in pbar:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            outputs = model(imgs)
            loss    = criterion(outputs, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            preds   = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total   += imgs.size(0)
            all_preds.append(preds.cpu())
            all_labels.append(labels.cpu())
            all_probs.append(torch.softmax(outputs.detach().float(), dim=1).cpu())

    return (total_loss / total, correct / total,
            torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy(),
            torch.cat(all_probs).numpy())


PRESENT_IDX   = [ORIG_VOCAB[CIED_TO_ORIG_NAME[c]] for c in OUR_CLASSES]
IDX_TO_CIED   = {ORIG_VOCAB[CIED_TO_ORIG_NAME[c]]: c for c in OUR_CLASSES}
IDX_TO_CIED[ORIG_VOCAB["Vitatron"]] = "Vitatron(absent)"


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def per_class_metrics(y_true, y_pred):
    all_idx = list(range(NUM_ORIG))
    cm = confusion_matrix(y_true, y_pred, labels=all_idx)
    total = cm.sum()
    rows = []
    for c in PRESENT_IDX:
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = total - tp - fn - fp
        n_pos = tp + fn
        sens = tp / n_pos if n_pos else float("nan")
        spec = tn / (tn + fp) if (tn + fp) else float("nan")
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        f1   = 2 * prec * sens / (prec + sens) if (prec + sens) and n_pos else 0.0
        lo, hi = wilson_ci(int(tp), int(n_pos))
        rows.append({
            "class": IDX_TO_CIED[c], "support": int(n_pos),
            "precision": prec, "sensitivity": sens,
            "sens_CI95_low": lo, "sens_CI95_high": hi,
            "specificity": spec, "F1": f1,
        })
    report = pd.DataFrame(rows)
    macro_f1 = float(report["F1"].mean())
    names = [IDX_TO_CIED[i] for i in all_idx]
    cm_df = pd.DataFrame(cm, index=[f"true_{n}" for n in names],
                         columns=[f"pred_{n}" for n in names])
    return report, cm_df, macro_f1


def print_report(report, cm_df, macro_f1, title):
    print(f"\n  ── {title} ──")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 140):
        print(report.to_string(index=False))
        print(f"\n  macro-F1 (4 present classes): {macro_f1:.3f}")
        print("\n  confusion matrix (rows=true, cols=pred):")
        print(cm_df.to_string())


def export_predictions(val_df, y_true, y_pred, probs, out_dir: Path, tag: str):
    assert len(val_df) == len(y_true), "val_df / predictions length mismatch"
    expected = np.array([ORIG_VOCAB[CIED_TO_ORIG_NAME[m]] for m in val_df["Manuf"]])
    assert (expected == y_true).all(), "val order mismatch — loader must not shuffle"

    out = val_df[["ID", "Manuf", "image_path"]].reset_index(drop=True).copy()
    out["true"] = [IDX_TO_CIED[i] for i in y_true]
    out["pred"] = [IDX_TO_CIED[i] for i in y_pred]
    out["correct"] = (y_true == y_pred)
    for i in range(NUM_ORIG):
        out[f"p_{IDX_TO_CIED[i]}"] = probs[:, i]
    out["p_pred"] = probs[np.arange(len(y_pred)), y_pred]
    out["p_true"] = probs[np.arange(len(y_true)), y_true]

    out.to_csv(out_dir / f"val_predictions_{tag}.csv", index=False)
    wrong = out[~out["correct"]].sort_values("p_pred", ascending=False)
    wrong.to_csv(out_dir / f"misclassified_val_{tag}.csv", index=False)


def train_phase(model, train_loader, val_loader, criterion,
                lr: float, epochs: int, phase_name: str,
                out_dir: Path, tag: str, val_df: pd.DataFrame,
                history: list = None, tracker: ResourceTracker = None):
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_key   = (-1.0, float("-inf"))
    best_f1    = 0.0
    best_state = None
    best_ep    = 0

    phase_ctx = tracker.phase(tag, epochs, model=model) if tracker is not None else PhaseTimer(DEVICE)
    with phase_ctx:
        for ep in range(1, epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc, _, _, _ = run_epoch(model, train_loader, criterion, optimizer, True)
            vl_loss, vl_acc, vp, vt, _ = run_epoch(model, val_loader, criterion, optimizer, False)
            scheduler.step()
            _, _, f1 = per_class_metrics(vt, vp)
            epoch_time_sec = time.time() - t0

            key = (round(f1, 6), -vl_loss)
            is_best = key > best_key
            if history is not None:
                history.append({"phase": tag, "epoch": ep, "lr_start": lr,
                                "train_loss": tr_loss, "train_acc": tr_acc,
                                "val_loss": vl_loss, "val_acc": vl_acc,
                                "macro_f1": f1, "new_best": bool(is_best),
                                "epoch_time_sec": epoch_time_sec})
            if is_best:
                best_key, best_f1, best_ep = key, f1, ep
                best_state = copy.deepcopy(model.state_dict())

    if history is not None:
        for h in history:
            if h["phase"] == tag:
                h["selected"] = (h["epoch"] == best_ep)
    _, _, fp_, ft_, fprob_ = run_epoch(model, val_loader, criterion, optimizer, False)
    export_predictions(val_df, ft_, fp_, fprob_, out_dir, f"{tag}_finalepoch")
    torch.save(model.state_dict(), out_dir / f"final_epoch_weights_{tag}.pth")
    model.load_state_dict(best_state)

    _, _, vp, vt, vprob = run_epoch(model, val_loader, criterion, optimizer, False)
    report, cm_df, macro_f1 = per_class_metrics(vt, vp)
    print_report(report, cm_df, macro_f1, f"{phase_name} — selected checkpoint (val set)")
    report.to_csv(out_dir / f"per_class_report_{tag}.csv", index=False)
    cm_df.to_csv(out_dir / f"confusion_matrix_{tag}.csv")
    export_predictions(val_df, vt, vp, vprob, out_dir, tag)
    return model


def save_model(model: nn.Module, out_path: str):
    payload = {
        "model_state_dict": model.state_dict(),
        "orig_vocab":        ORIG_VOCAB,
        "cied_to_orig_name": CIED_TO_ORIG_NAME,
        "our_classes":       OUR_CLASSES,
        "num_orig":          NUM_ORIG,
        "img_size":          IMG_SIZE,
    }
    with open(out_path, "wb") as f:
        pickle.dump(payload, f)
    print(f"\n✅ บันทึกโมเดลที่ {out_path}")


def save_learning_curves(history_df: pd.DataFrame, out_path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = history_df.reset_index(drop=True)
    x = np.arange(1, len(h) + 1)
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    ax1.plot(x, h["train_loss"], "--", color="tab:blue", label="Train loss")
    ax1.plot(x, h["val_loss"], "-", color="tab:blue", label="Val loss")
    ax1.set_xlabel("Epoch (Phase 1 + Phase 2)")
    ax1.set_ylabel("Loss", color="tab:blue")
    ax2 = ax1.twinx()
    ax2.plot(x, h["macro_f1"], "-", color="tab:green", label="Val macro-F1")
    ax2.plot(x, h["val_acc"], ":", color="tab:gray", label="Val acc")
    sel = h.index[h.get("selected", pd.Series(False, index=h.index)).fillna(False).astype(bool)]
    for i in sel:
        ax2.scatter(i + 1, h.loc[i, "macro_f1"], marker="*", s=180, color="red", zorder=5)
    ph = h["phase"].tolist()
    for i in range(1, len(ph)):
        if ph[i] != ph[i - 1]:
            ax1.axvline(i + 0.5, color="black", alpha=0.4, linestyle="-.")
    ax2.set_ylabel("Score (0-1)")
    ax2.set_ylim(0, 1.05)
    l1, n1 = ax1.get_legend_handles_labels()
    l2, n2 = ax2.get_legend_handles_labels()
    ax2.legend(l1 + l2, n1 + n2, loc="lower right", fontsize=8)
    plt.title(f"{title}  (★ = selected checkpoint per phase)")
    ax1.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def fold_dir_for(args, fold: int) -> Path:
    d = args.output_dir / (f"fold_{fold}" if fold >= 0 else "single_split")
    d.mkdir(parents=True, exist_ok=True)
    return d


ZS_TF = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def subsample_train(train_df: pd.DataFrame, frac: float, seed: int, col: str) -> pd.DataFrame:
    if frac >= 1.0:
        return train_df
    parts = []
    for _, g in train_df.groupby(col):
        order = np.random.RandomState(seed).permutation(len(g))
        k = max(1, int(np.ceil(frac * len(g))))
        parts.append(g.iloc[order[:k]])
    sub = pd.concat(parts).sort_index().reset_index(drop=True)
    print(f"[subsample] train_frac={frac}: {len(train_df)} -> {len(sub)} images")
    return sub


def run_zero_shot(args, pool_df, fold: int):
    out_dir = fold_dir_for(args, fold)
    set_seed(args.seed)
    model = extract_pytorch_model(load_pkl(args.model))
    verify_head(model)
    model = model.to(DEVICE)
    _, val_df = split_pool(pool_df, args, fold)
    loader = DataLoader(CIEDManufDataset(val_df, ZS_TF), batch_size=BATCH_SIZE, shuffle=False,
                        num_workers=NUM_WORKERS, pin_memory=True)
    _, acc, vp, vt, vprob = run_epoch(model, loader, nn.CrossEntropyLoss(), None, False)
    report, cm_df, macro_f1 = per_class_metrics(vt, vp)
    print_report(report, cm_df, macro_f1, "ZERO-SHOT pretrained model (val fold)")
    report.to_csv(out_dir / "per_class_report_zeroshot.csv", index=False)
    cm_df.to_csv(out_dir / "confusion_matrix_zeroshot.csv")
    export_predictions(val_df, vt, vp, vprob, out_dir, "zeroshot")
    print(f"  zero-shot accuracy {acc:.4f}   macro-F1 {macro_f1:.3f}")


def run_fold(args, pool_df, fold: int):
    if args.zero_shot:
        return run_zero_shot(args, pool_df, fold)
    out_dir = fold_dir_for(args, fold)
    set_seed(args.seed)
    t_start = time.time()

    p1_ep = max(1, int(args.epochs * args.p1_frac))
    p2_ep = max(1, args.epochs - p1_ep)
    label = f"fold {fold}" if fold >= 0 else "single split"

    model    = build_model(args)
    base_obj = None
    model    = model.to(DEVICE)

    train_df, val_df = split_pool(pool_df, args, fold)
    train_df = subsample_train(train_df, args.train_frac, args.seed, "Manuf")
    train_loader, val_loader, class_weights, class_counts = build_loaders(train_df, val_df)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(DEVICE))

    run_tag = f"{args.init}_frac{args.train_frac:g}_seed{args.seed}"
    tracker = ResourceTracker(                                             # [RES-TRACK]
        run_tag=run_tag, fold=fold, seed=args.seed, init_arm=args.init,
        train_frac=args.train_frac, img_size=IMG_SIZE,
        batch_size=BATCH_SIZE, device_str=DEVICE,
    )
    tracker.record_model(model, IMG_SIZE)

    config = {
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "script": "finetuneManufCV_dataeff.py", "fold": fold, "n_splits": args.n_splits,
        "seed": args.seed, "init": args.init, "split_random_state": 42,
        "train_frac": args.train_frac, "lr_scratch": args.lr_scratch, "zero_shot": args.zero_shot,
        "n_train": len(train_df), "n_val": len(val_df),
        "train_class_counts": class_counts,
        "val_class_counts": val_df["Manuf"].value_counts().to_dict(),
        "img_size": IMG_SIZE, "batch_size": BATCH_SIZE,
        "phase1": {"epochs": p1_ep, "lr": P1_LR}, "phase2": {"epochs": p2_ep, "lr": P2_LR},
        "weight_decay": WEIGHT_DECAY, "optimizer": "AdamW", "scheduler": "CosineAnnealingLR",
        "selection": "val macro-F1 over 4 present classes; tie-break lower val loss",
        "orig_vocab": ORIG_VOCAB, "cied_to_orig_name": CIED_TO_ORIG_NAME,
        "device": DEVICE, "torch": torch.__version__,
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    history = []
    if args.init == "scratch":
        stages = [("phase2", 2, args.lr_scratch, p1_ep + p2_ep, "Scratch (full training)")]
    else:
        stages = [("phase1", 1, P1_LR, p1_ep, "Phase 1 (head only)"),
                  ("phase2", 2, P2_LR, p2_ep, "Phase 2 (full finetune)")]
    for i, (stage_tag, grad_phase, stage_lr, stage_ep, stage_name) in enumerate(stages):
        print(f"\n[{3 + i}/5] {stage_name}")
        set_grad(model, phase=grad_phase)
        model = train_phase(model, train_loader, val_loader, criterion,
                            lr=stage_lr, epochs=stage_ep, phase_name=stage_name,
                            out_dir=out_dir, tag=stage_tag, val_df=val_df,
                            history=history, tracker=tracker)

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(out_dir / "training_history.csv", index=False)
    save_learning_curves(hist_df, out_dir / "learning_curves.png", title=label)

    print(f"\n[5/5] บันทึกโมเดล")
    model_path = out_dir / "manuf_finetuned.pkl" if fold >= 0 else Path(args.out)
    save_model(model, str(model_path))

    tracker.benchmark_inference(model, val_loader, IMG_SIZE, batch_size_bench=BATCH_SIZE)
    tracker.save(out_dir=out_dir, model_path=model_path, n_train=len(train_df), n_val=len(val_df))
    print(f"  fold time: {(time.time()-t_start)/60:.1f} min")

    del model, base_obj, train_loader, val_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def pool_cv_predictions(output_dir: Path, n_splits: int, phase: str = "phase2") -> pd.DataFrame:
    frames = []
    for f in range(n_splits):
        p = Path(output_dir) / f"fold_{f}" / f"val_predictions_{phase}.csv"
        if not p.exists():
            raise FileNotFoundError(f"{p} not found — run fold {f} first")
        d = pd.read_csv(p)
        d.insert(0, "fold", f)
        frames.append(d)
    pooled = pd.concat(frames, ignore_index=True)
    dup = pooled["ID"].duplicated().sum()
    if dup:
        print(f"⚠️  {dup} IDs appear in more than one fold's validation set — check the splits.")
    return pooled


def summarize_cv(output_dir: Path, n_splits: int, phase: str = "phase2"):
    name_to_idx = {v: k for k, v in IDX_TO_CIED.items()}
    pooled = pool_cv_predictions(output_dir, n_splits, phase)

    rows = []
    for f, d in pooled.groupby("fold"):
        yt = d["true"].map(name_to_idx).to_numpy()
        yp = d["pred"].map(name_to_idx).to_numpy()
        rep_f, _, f1 = per_class_metrics(yt, yp)
        row = {"fold": f, "n_val": len(d), "n_errors": int((yt != yp).sum()),
               "accuracy": float((yt == yp).mean()), "macro_F1": f1}
        for _, r in rep_f.iterrows():
            row[f"sens_{r['class']}"] = r["sensitivity"]
        rows.append(row)
    cv = pd.DataFrame(rows)
    num = cv.drop(columns=["fold"])
    mean_row = {"fold": "mean"}; sd_row = {"fold": "SD"}
    for c in num.columns:
        mean_row[c] = num[c].mean(); sd_row[c] = num[c].std(ddof=1)
    cv_out = pd.concat([cv, pd.DataFrame([mean_row, sd_row])], ignore_index=True)
    cv_out.to_csv(Path(output_dir) / "cv_summary.csv", index=False)

    yt = pooled["true"].map(name_to_idx).to_numpy()
    yp = pooled["pred"].map(name_to_idx).to_numpy()
    rep_p, cm_p, f1_p = per_class_metrics(yt, yp)
    rep_p.to_csv(Path(output_dir) / "pooled_per_class_report.csv", index=False)
    cm_p.to_csv(Path(output_dir) / "pooled_confusion_matrix.csv")


def main():
    global BATCH_SIZE
    parser = argparse.ArgumentParser(
        description="Finetune manufacturer classifier (5-class head preserved, Vitatron masked)"
    )
    parser.add_argument("--model",      default="C:/CIEDID_data/pkl/classification_manuf.pkl")
    parser.add_argument("--labels_csv", default="C:/CIEDID_data/main_workbook.csv")
    parser.add_argument("--crop_dir",   default="C:/CIEDID_data/Images_crop")
    parser.add_argument("--output_dir", default="C:/CIEDID_data/Manuf/models/scratch")
    parser.add_argument("--epochs",  type=int, default=P1_EPOCHS + P2_EPOCHS)
    parser.add_argument("--p1_frac", type=float,
                        default=P1_EPOCHS / (P1_EPOCHS + P2_EPOCHS))
    parser.add_argument("--out",     default="C:/CIEDID_data/Manuf/manuf_finetuned.pkl")
    parser.add_argument("--batch",   type=int, default=BATCH_SIZE)
    parser.add_argument("--valid_split", type=float, default=1.0)
    parser.add_argument("--fold", type=int, default=3)
    parser.add_argument("--summarize", action="store_true", default=False)
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--init", choices=["pretrained_full", "encoder_newhead", "imagenet_newhead", "scratch"],
                        default="scratch", help="initialization method for the model")
    parser.add_argument("--summary_phase", default="phase2_finalepoch")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_frac", type=float, default=1.0, help="fraction of training data to use (0 < train_frac <= 1)")
    parser.add_argument("--lr_scratch", type=float, default=3e-4, help="learning rate for scratch training (phase 2 only)")
    parser.add_argument("--zero_shot", action="store_true")
    args = parser.parse_args()
    if not 0 < args.train_frac <= 1:
        parser.error("--train_frac must be in (0, 1]")

    args.labels_csv = Path(args.labels_csv)
    args.crop_dir   = Path(args.crop_dir)
    run_tag = "zeroshot" if args.zero_shot else f"{args.init}_frac{args.train_frac:g}_seed{args.seed}"
    args.output_dir = Path(args.output_dir) / run_tag
    args.output_dir.mkdir(parents=True, exist_ok=True)
    BATCH_SIZE = args.batch

    if args.summarize:
        summarize_cv(args.output_dir, args.n_splits, phase=args.summary_phase)
        return

    pool_df, test_df = load_pool(args)
    run_fold(args, pool_df, args.fold)


if __name__ == "__main__":
    main()