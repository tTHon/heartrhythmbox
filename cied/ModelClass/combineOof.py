from pathlib import Path
import pandas as pd

run_dir = Path("C:/CIEDID_data/ModelClass/models/epoch_25_lrslice(1e-5, 1e-3)/scratch_frac1_seed43")
fname = "oof_final_epoch.csv"

dfs = []
for f in range(5):
    p = run_dir / f"fold_{f}" / fname
    if not p.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์: {p}")
    df = pd.read_csv(p)
    if "fold" not in df.columns:
        df.insert(1, "fold", f)
    dfs.append(df)

pooled = pd.concat(dfs, ignore_index=True)
assert not pooled["ID"].duplicated().any(), "พบ ID ซ้ำข้าม fold!"

out_csv = run_dir / "oof_predictions.csv"
pooled.to_csv(out_csv, index=False)
print(f"รวมสำเร็จ: {len(pooled)} แถว (unique IDs: {pooled['ID'].nunique()}) -> {out_csv}")