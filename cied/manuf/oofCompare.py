"""

Compare out-of-fold (OOF) predictions from two different models.

"""

import pandas as pd
import numpy as np
from scipy.stats import chi2, binomtest
from pathlib import Path

file_a = Path("C:/CIEDID_data/Manuf/models/allOOFs/oof_encoder_s42.csv")
file_b = Path("C:/CIEDID_data/Manuf/models/allOOFs/oof_imagenet_s42.csv")
a_df = pd.read_csv(file_a)
b_df = pd.read_csv(file_b)

# Check alignment
assert (a_df["ID"].values == b_df["ID"].values).all(), "ID mismatch"
assert (a_df["true"].values == b_df["true"].values).all(), "true mismatch"

n = len(a_df)
a_right = (a_df["pred"].values == a_df["true"].values)
b_right = (b_df["pred"].values == b_df["true"].values)

acc_a = a_right.mean() * 100
acc_b = b_right.mean() * 100

a_right_b_wrong = int(np.sum(a_right & (~b_right)))
b_right_a_wrong = int(np.sum((~a_right) & b_right))
both_right = int(np.sum(a_right & b_right))
both_wrong = int(np.sum((~a_right) & (~b_right)))

# McNemar exact (binomial two-sided)
p_exact = binomtest(a_right_b_wrong, n=a_right_b_wrong + b_right_a_wrong, p=0.5).pvalue

# McNemar chi2 with continuity correction (Edwards)
discordant = a_right_b_wrong + b_right_a_wrong
chi2_cc = (abs(a_right_b_wrong - b_right_a_wrong) - 1)**2 / discordant
p_chi2_cc = chi2.sf(chi2_cc, df=1)

# McNemar chi2 without continuity correction
chi2_raw = (a_right_b_wrong - b_right_a_wrong)**2 / discordant
p_chi2_raw = chi2.sf(chi2_raw, df=1)

# Log-loss (from probability columns)
prob_cols = ["p_Biotronik", "p_BSX", "p_Medtronic", "p_Abbott", "p_Vitatron"]
classes = ["Biotronik", "BSX", "Medtronic", "Abbott", "Vitatron"]
cls_to_idx = {c: i for i, c in enumerate(classes)}
y_idx = a_df["true"].map(cls_to_idx).values
eps = 1e-15

ll_a = -np.mean(np.log(np.clip(a_df[prob_cols].values[np.arange(n), y_idx], eps, 1.0)))
ll_b = -np.mean(np.log(np.clip(b_df[prob_cols].values[np.arange(n), y_idx], eps, 1.0)))

result_path = file_a.parent / "oof_compare_result.csv"
pd.DataFrame([{
    "file_A": str(file_a),
    "file_B": str(file_b),
    "n": n,
    "correct_A": int(a_right.sum()),
    "errors_A": int((~a_right).sum()),
    "accuracy_A_percent": acc_a,
    "log_loss_A": ll_a,
    "correct_B": int(b_right.sum()),
    "errors_B": int((~b_right).sum()),
    "accuracy_B_percent": acc_b,
    "log_loss_B": ll_b,
    "both_right": both_right,
    "A_only": a_right_b_wrong,
    "B_only": b_right_a_wrong,
    "both_wrong": both_wrong,
    "mcnemar_exact_p": p_exact,
    "mcnemar_chi2_cc": chi2_cc,
    "mcnemar_chi2_cc_p": p_chi2_cc,
    "mcnemar_chi2_raw": chi2_raw,
    "mcnemar_chi2_raw_p": p_chi2_raw,
}]).to_csv(result_path, index=False)

print(f"n = {n}")
print(f"A ({file_a.name}): acc={acc_a:.2f}% ({a_right.sum()}/{n} right, {(~a_right).sum()} errors), log_loss={ll_a:.4f}")
print(f"B ({file_b.name}): acc={acc_b:.2f}% ({b_right.sum()}/{n} right, {(~b_right).sum()} errors), log_loss={ll_b:.4f}")
print(f"Delta ({file_a.name} - {file_b.name}): {acc_a - acc_b:+.2f} pp, net_gain={a_right_b_wrong - b_right_a_wrong:+d}")
print(f"Contingency: both_right={both_right}, {file_a.name} only={a_right_b_wrong}, "
      f"{file_b.name} only={b_right_a_wrong}, both_wrong={both_wrong}")
print(f"McNemar ({file_a.name} vs {file_b.name}): exact p={p_exact:.6g}, "
      f"chi2_cc={chi2_cc:.3f} (p={p_chi2_cc:.6g}), "
      f"chi2_raw={chi2_raw:.3f} (p={p_chi2_raw:.6g})")
print(f"Saved results to {result_path}")