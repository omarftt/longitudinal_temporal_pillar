"""Tabular-only baseline (no imaging, no temporal): logistic regression on the 17-D clinical /
treatment vector. Sets the pCR floor that any imaging model must beat.

Features = build_tabular_full (HR, HER2, age, menopause, MP, 12 treatment-drug binaries). Fit on
train, report on the untouched test, over seeds -> mean +/- std for the 8 metrics. Writes per-seed
npz so scripts/aggregate.py works on it too.

  python scripts/clinical_baseline.py --metadata-csv data/metadata_enriched.csv \
      --splits-dir data/splits --output-dir results/clinical
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.metrics import METRIC_KEYS, compute_metrics
from src.data import build_tabular_full, load_ids


def build_xy(meta_by_pid, ids):
    X = np.stack([build_tabular_full(meta_by_pid[str(p)]) for p in ids])
    y = np.array([float(meta_by_pid[str(p)]["pCR"]) for p in ids], dtype=np.float32)
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metadata-csv", required=True, help="enriched metadata CSV")
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--seed0", type=int, default=42)
    ap.add_argument("--output-dir", default="results/clinical")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    meta = pd.read_csv(args.metadata_csv)
    meta_by_pid = {str(r["pid"]): r for _, r in meta.iterrows()}
    tr = load_ids(os.path.join(args.splits_dir, "train_ids.txt"))
    te = load_ids(os.path.join(args.splits_dir, "test_ids.txt"))
    Xtr, ytr = build_xy(meta_by_pid, tr)
    Xte, yte = build_xy(meta_by_pid, te)
    print(f"train={len(ytr)} test={len(yte)} | pCR={ytr.mean():.3f}/{yte.mean():.3f} "
          f"| clinical_dim={Xtr.shape[1]}")

    seeds = list(range(args.seed0, args.seed0 + args.n_seeds))
    per = {k: [] for k in METRIC_KEYS}
    seed_preds = {}
    for seed in seeds:
        clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xte)[:, 1]
        seed_preds[seed] = p
        for k, v in compute_metrics(yte, p).items():
            per[k].append(v)

    print(f"\n{'clinical | LR':24s}" + "".join(k.upper().rjust(14) for k in METRIC_KEYS))
    cells = "".join(f"{np.nanmean(per[k]):.3f}±{np.nanstd(per[k]):.3f}".rjust(14) for k in METRIC_KEYS)
    print(f"{'clinical | LR':24s}{cells}")

    for seed, prob in seed_preds.items():
        np.savez(os.path.join(args.output_dir, f"preds_seed{seed}.npz"),
                 **{"clinical | LR::test_y": yte, "clinical | LR::test_prob": prob})
    print(f"\nsaved per-seed predictions to {args.output_dir}/preds_seed*.npz")
    print("this is the imaging-free floor: any encoder cell must beat it to justify the imaging.")


if __name__ == "__main__":
    main()
