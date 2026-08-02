"""Train the fusion model and write per-seed test predictions.

Takes one encoder's per-timepoint embeddings (the 2D ViT baseline or the frozen 3D Pillar-0) and
trains four cells:

  @T0            : T0Head on the baseline embedding
  @T0+tab        : T0Head on the baseline embedding + clinical
  +temporal      : TDN on the embedding sequence
  +tab+temporal  : TDN on the embedding sequence + clinical (with the clinical prior)

The clinical vector is the enriched-CSV tabular; the +tab+temporal cell's residual prior is a logistic
regression on the clinical features. Metrics (AUROC/Sens/Spec/Prec/NPV/BACC/PRAUC) are saved per seed;
aggregate them across seeds with `aggregate.py`.

Example:
  python scripts/run_experiments.py --global-dir data/emb_global \
      --metadata-csv data/metadata_enriched.csv --splits-dir data/splits --seed 42
"""
import argparse
import copy
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tdn import TDN, T0Head
from src.metrics import compute_metrics
from src.data import load_all_splits, load_ids

MODELS = {"tdn": TDN, "head": T0Head}
CELLS = [("@T0", "head", False), ("@T0+tab", "head", True),
         ("+temporal", "tdn", False), ("+tab+temporal", "tdn", True)]


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_prior(data, seed):
    """Fit the logistic-regression clinical prior on the training split; the TDN adds a foundation-
    imaging residual on top (logit = prior + alpha * TDN)."""
    def feats(split):
        return split["clinical"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs", random_state=seed)
        clf.fit(feats(data["train"]), data["train"]["labels"])
    out = {}
    for s in ("train", "val", "test"):
        lg = clf.decision_function(feats(data[s])).astype(np.float32)
        out[s] = np.clip(np.nan_to_num(lg, nan=0.0, posinf=30.0, neginf=-30.0), -30, 30)
    return out


def _loader(split, prior, batch_size, shuffle):
    n = len(split["labels"])
    prior_arr = prior if prior is not None else np.zeros(n, dtype=np.float32)
    ds = TensorDataset(
        torch.tensor(split["embs"]),
        torch.tensor(split["masks"]),
        torch.tensor(split["clinical"]),
        torch.tensor(split["labels"]),
        torch.tensor(prior_arr),
        torch.tensor(split["days"]),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_eval(ds_cfg, data, priors, seed, device):
    set_seed(seed)
    bs = ds_cfg["batch_size"]
    train_loader = _loader(data["train"], priors["train"] if priors else None, bs, True)
    val_loader = _loader(data["val"], priors["val"] if priors else None,
                         len(data["val"]["labels"]), False)
    test_loader = _loader(data["test"], priors["test"] if priors else None,
                          len(data["test"]["labels"]), False)

    n_pos = float((data["train"]["labels"] == 1).sum())
    n_neg = float((data["train"]["labels"] == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)

    is_tdn = ds_cfg.get("model_type") == "tdn"
    model = MODELS[ds_cfg.get("model_type", "head")]({"downstream": ds_cfg}).to(device)
    optimizer = Adam(model.parameters(), lr=ds_cfg["lr"], weight_decay=ds_cfg["weight_decay"])
    scheduler = CosineAnnealingLR(optimizer, T_max=ds_cfg["epochs"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def call(emb, mask, clin, pl, dys):
        if is_tdn:
            return model(emb, mask, clin, days=dys, prior_logit=pl)
        return model(emb, mask, clin, prior_logit=pl)

    def forward_all(loader):
        model.eval()
        with torch.no_grad():
            emb, mask, clin, lab, pl, dys = next(iter(loader))
            logits = call(emb.to(device), mask.to(device), clin.to(device),
                          pl.to(device), dys.to(device))
            return lab.numpy(), torch.sigmoid(logits).cpu().numpy()

    best_val, best_state, patience = -1.0, None, 0
    for _ in range(ds_cfg["epochs"]):
        model.train()
        epoch_loss = 0.0
        for emb, mask, clin, lab, pl, dys in train_loader:
            emb, mask, clin = emb.to(device), mask.to(device), clin.to(device)
            lab, pl, dys = lab.to(device), pl.to(device), dys.to(device)
            optimizer.zero_grad()
            logits = call(emb, mask, clin, pl, dys)
            loss = loss_fn(logits, lab)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            gc = ds_cfg.get("grad_clip", 0)
            if gc and gc > 0:
                nn.utils.clip_grad_norm_(model.parameters(), gc)
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()

        val_y, val_p = forward_all(val_loader)
        finite = bool(np.isfinite(val_p).all())
        try:
            val_auroc = roc_auc_score(val_y, val_p) if finite else -1.0
        except ValueError:
            val_auroc = 0.5
        if finite and val_auroc > best_val:
            best_val = val_auroc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if patience >= ds_cfg["patience"]:
            break
        floor = ds_cfg.get("train_loss_floor", 0)
        if floor and (epoch_loss / max(1, len(train_loader))) < floor:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    else:
        print("  WARN: validation never produced finite AUROC (training diverged every epoch)")
    val_y, val_p = forward_all(val_loader)
    test_y, test_p = forward_all(test_loader)
    return {"val_y": val_y, "val_prob": val_p, "test_y": test_y, "test_prob": test_p}


def run_cell(cfg, data, model_type, use_tabular, seed, device):
    """Build ds_cfg for one cell, optionally drop the clinical vector, fit the prior (the
    +tab+temporal cell only), then train and evaluate."""
    dim = int(data["train"]["dim"])
    if use_tabular:
        splits = {s: data[s] for s in ("train", "val", "test")}
        clin_dim = int(data["train"]["clinical"].shape[-1])
    else:
        splits = {s: {**data[s], "clinical": np.zeros((len(data[s]["labels"]), 0), np.float32)}
                  for s in ("train", "val", "test")}
        clin_dim = 0

    ds_cfg = copy.deepcopy(cfg["downstream"])
    ds_cfg["model_type"] = model_type
    ds_cfg["input_dim"] = dim
    ds_cfg["clinical_dim"] = clin_dim
    if model_type == "head" or not use_tabular:
        ds_cfg["use_prior"] = False                 # the clinical prior is the +tab+temporal cell only

    # early prediction: keep only the first k timepoints (copy so shared `data` is not mutated)
    k = int(ds_cfg.get("max_tp", 0))
    if 0 < k < 4:
        trunc = {}
        for s in splits:
            a = splits[s]
            emb = a["embs"].copy(); emb[:, k:] = 0
            msk = a["masks"].copy(); msk[:, k:] = 0
            dys = a["days"].copy(); dys[:, k:] = 0
            trunc[s] = {**a, "embs": emb, "masks": msk, "days": dys}
        splits = trunc

    priors = fit_prior(splits, seed) if ds_cfg.get("use_prior", False) else None
    return train_eval(ds_cfg, splits, priors, seed, device)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--global-dir", "--encoder-dir", dest="global_dir", required=True,
                   help="encoder embeddings: dir OR .zip with {pid}/{pid}_T{t}.pt "
                        "(emb_global for 3D Pillar-0, emb_vit2d for the 2D baseline)")
    p.add_argument("--metadata-csv", required=True, help="enriched metadata CSV")
    p.add_argument("--splits-dir", default="data/splits")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", default="results/experiments")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a downstream config key (repeatable), e.g. "
                        "--set max_tp=2 --set sig_dim=64")
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    for ov in args.overrides:                      # CLI overrides of downstream config keys
        if "=" not in ov:
            raise SystemExit(f"--set expects KEY=VALUE, got {ov!r}")
        k, v = ov.split("=", 1)
        cfg["downstream"][k] = yaml.safe_load(v)   # parses bool / int / float / str
    if args.overrides:
        print("overrides:", " ".join(args.overrides))

    ids = (load_ids(os.path.join(args.splits_dir, "train_ids.txt")),
           load_ids(os.path.join(args.splits_dir, "val_ids.txt")),
           load_ids(os.path.join(args.splits_dir, "test_ids.txt")))
    print(f"Splits: train={len(ids[0])} val={len(ids[1])} test={len(ids[2])} | seed={args.seed}")

    data = load_all_splits(args.global_dir, args.metadata_csv, *ids)
    print(f"  embedding_dim={data['train']['dim']} tabular_dim={data['train']['clinical'].shape[-1]}")

    results = {}
    print(f"\n{'config':22s} {'val':>6} {'test':>6} {'bacc':>6} {'prauc':>6}")
    for cell, mt, use_tab in CELLS:
        preds = run_cell(cfg, data, mt, use_tab, args.seed, device)
        for split in ("val", "test"):
            p = preds[f"{split}_prob"]
            if not np.isfinite(p).all():
                preds[f"{split}_prob"] = np.nan_to_num(p, nan=0.5, posinf=1.0, neginf=0.0)
        m = compute_metrics(preds["test_y"], preds["test_prob"])
        try:
            vauc = roc_auc_score(preds["val_y"], preds["val_prob"])
        except ValueError:
            vauc = float("nan")
        name = f"global | {cell}"
        results[name] = preds
        print(f"{name:22s} {vauc:6.3f} {m['auroc']:6.3f} {m['bacc']:6.3f} {m['prauc']:6.3f}")

    np.savez(os.path.join(args.output_dir, f"preds_seed{args.seed}.npz"),
             **{f"{n}::{k}": v for n, preds in results.items() for k, v in preds.items()})
    print(f"\nPredictions saved to {args.output_dir}/preds_seed{args.seed}.npz")


if __name__ == "__main__":
    main()
