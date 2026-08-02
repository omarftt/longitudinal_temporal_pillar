"""Inputs for the experiments: per-(patient, timepoint) foundation embeddings and the enriched
clinical/treatment CSV, assembled into train/val/test splits for `run_experiments.py`. Embeddings
are read (and L2-normalized) from a directory or a `.zip`; the clinical vector and the per-timepoint
availability mask are built from the metadata.
"""
import io
import os
import re
import zipfile

import numpy as np
import pandas as pd
import torch

from src.tabular import DRUGS, DRUG_COLS, arm_binaries

_AGE_MEAN = 48.75              # cohort mean (years), used to impute

# HR, HER2, age, menopause, MP, 12 drugs
TABULAR_DIM = 5 + len(DRUGS)


def _binary(row, col, default=0.0):
    v = row.get(col, np.nan)
    return default if pd.isna(v) else float(v)


def build_tabular_full(row):
    """Segmentation-free clinical/treatment vector from the enriched CSV (17-D): HR, HER2, age/100,
    menopause, MP (MammaPrint), and 12 treatment-drug indicators. Drug indicators use the `drug_*`
    columns when present, otherwise `Arm` is parsed on the fly."""
    base = [
        _binary(row, "HR"),
        _binary(row, "HER2"),
        _binary(row, "age", default=_AGE_MEAN) / 100.0,
        _binary(row, "menopause", default=0.5),
        _binary(row, "MP", default=0.0),                  # MammaPrint
    ]
    if DRUG_COLS[0] in row.index:                         # use the drug_* columns when present
        drug_oh = [0.0 if pd.isna(row[c]) else float(row[c]) for c in DRUG_COLS]
    else:                                                 # otherwise derive them from the Arm string
        b = arm_binaries(row.get("Arm"))
        drug_oh = [float(b[d]) for d in DRUGS]
    return np.asarray(base + drug_oh, dtype=np.float32)


def load_ids(path):
    """String patient ids, one per line."""
    with open(path) as f:
        return [x.strip() for x in f if x.strip()]


def _l2norm(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _vec_from_tensor(e):
    if hasattr(e, "dim") and e.dim() > 1:
        e = e.squeeze()
    v = e.float().numpy().astype(np.float32).reshape(-1)
    v = np.nan_to_num(v, nan=0.0, posinf=0.0, neginf=0.0)   # replace non-finite values with zero
    return _l2norm(v)


# zip member name -> capture  .../<pid>/<pid>_T<t>.pt   (any prefix / nesting allowed)
_PT_RE = re.compile(r"([^/]+)/\1_T(\d)\.pt$")


class EmbStore:
    """Reads {pid}/{pid}_T{t}.pt from a directory OR a .zip (in-memory, no unzip)."""

    def __init__(self, path):
        if str(path).lower().endswith(".zip"):
            self.mode = "zip"
            self.zf = zipfile.ZipFile(path)
            self.index = {}
            for name in self.zf.namelist():
                m = _PT_RE.search(name)
                if m:
                    self.index[(m.group(1), int(m.group(2)))] = name
            if not self.index:
                raise FileNotFoundError(f"No .pt embeddings found in zip {path}")
        else:
            self.mode = "dir"
            self.root = path

    def exists(self, pid, t):
        if self.mode == "zip":
            return (str(pid), int(t)) in self.index
        return os.path.exists(os.path.join(self.root, str(pid), f"{pid}_T{t}.pt"))

    def load(self, pid, t):
        if self.mode == "zip":
            with self.zf.open(self.index[(str(pid), int(t))]) as f:
                e = torch.load(io.BytesIO(f.read()), weights_only=True)
        else:
            e = torch.load(os.path.join(self.root, str(pid), f"{pid}_T{t}.pt"),
                           weights_only=True)
        return _vec_from_tensor(e)

    def infer_dim(self, pids):
        for pid in pids:
            for t in range(4):
                if self.exists(pid, t):
                    return self.load(pid, t).shape[0]
        raise FileNotFoundError("No .pt embeddings found for the given pids")


def load_split(store, pids, meta_by_pid, cdim):
    """Load one split: the per-timepoint embedding array `embs` [n, 4, dim], the availability mask
    `masks` [n, 4] (a timepoint is present iff its embedding file exists), the clinical vectors,
    labels, and elapsed days from T0 (which feed the elapsed-time positional encoding)."""
    dim = store.infer_dim(pids)
    n = len(pids)
    embs = np.zeros((n, 4, dim), dtype=np.float32)
    masks = np.zeros((n, 4), dtype=np.float32)
    clinical = np.zeros((n, cdim), dtype=np.float32)
    labels = np.zeros(n, dtype=np.float32)
    days = np.zeros((n, 4), dtype=np.float32)

    for i, pid in enumerate(pids):
        row = meta_by_pid[str(pid)]
        clinical[i] = build_tabular_full(row)
        labels[i] = float(row["pCR"])
        for t in range(4):
            dt = row.get(f"days_T{t}", np.nan)
            days[i, t] = float(t * 40) if pd.isna(dt) else float(dt)   # nominal 40-day spacing if missing
            if store.exists(pid, t):
                masks[i, t] = 1.0
                embs[i, t] = store.load(pid, t)
        if masks[i].sum() == 0:                         # keep one token when no timepoint is present
            masks[i, 0] = 1.0

    return {"pids": list(pids), "embs": embs, "dim": dim, "masks": masks,
            "clinical": clinical, "labels": labels, "days": days}


def load_all_splits(emb_dir, meta_csv, train_ids, val_ids, test_ids, pid_col="pid"):
    """Load the train/val/test splits from one embedding store (directory or .zip) and the enriched
    metadata CSV (which supplies the 17-D clinical vector and the elapsed-days columns)."""
    meta = pd.read_csv(meta_csv)
    meta_by_pid = {str(r[pid_col]): r for _, r in meta.iterrows()}
    store = EmbStore(emb_dir)
    cdim = len(build_tabular_full(next(iter(meta_by_pid.values()))))   # 17
    return {
        "train": load_split(store, train_ids, meta_by_pid, cdim),
        "val": load_split(store, val_ids, meta_by_pid, cdim),
        "test": load_split(store, test_ids, meta_by_pid, cdim),
    }
