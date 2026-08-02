# Longitudinal 3D Foundation Modeling for Neoadjuvant Breast Cancer Response Prediction from Serial DCE-MRI

Official code for the paper *"Longitudinal 3D Foundation Modeling for Neoadjuvant Breast Cancer
Response Prediction from Serial DCE-MRI"* (AMAI 2026, MICCAI workshop).

We pair a **frozen Pillar-0** 3D medical-imaging foundation encoder with a trainable **Temporal
Dynamics Network (TDN)** to predict pathologic complete response (pCR) from serial DCE-MRI acquired at
four clinical timepoints (pre-treatment → pre-surgery). On the combined I-SPY2 / ACRIN-6698 cohort
(982 patients, predefined 784 / 99 / 99 split), the full longitudinal multimodal model reaches a test
AUROC of **73.6%**.

![method](assets/method.png)

## Overview

- **Encoders (frozen).** Each timepoint's 3D DCE-MRI volume is encoded independently into a 1152-D
  embedding by Pillar-0 (`src/pillar.py`). A 2D ViT-MAE baseline (`src/vit2d.py`) produces 768-D
  embeddings from tumor-centered slices.
- **Temporal Dynamics Network** (`src/tdn.py`). Projects each timepoint's embedding into a compact
  disease signature, adds an elapsed-time positional encoding, and reads the sequence with a
  Transformer over `[query, T0, T1, T2, T3, clinical]` (a key-padding mask excludes missing visits).
  The query output is a residual logit fused with a fixed logistic-regression clinical prior.
- **Only the TDN and its prediction head are trained; the encoders remain frozen.**

## Installation

```bash
git clone <this-repo> && cd longitudinal_temporal_pillar
pip install -e .              # Python 3.10 / 3.11, CUDA GPU recommended for extraction
```

Pillar-0 weights are gated: request access to `YalaLab/Pillar0-BreastMRI` on Hugging Face and run
`hf auth login` before running `extract_pillar.py`.

## Data

The tabular metadata (`data/metadata_enriched.csv`) and the predefined train/val/test split
(`data/splits/`) are committed, so only the imaging and the Pillar-0 weights need to be downloaded —
see [`data/README.md`](data/README.md) for links and the expected folder layout.

## Usage

Run the stages in order (each script has `--help` for all options).

**1 — Metadata and splits (optional; already committed)**

`data/metadata_enriched.csv` and `data/splits/` ship with the repo, so you can go straight to step 2.
To rebuild them from source instead:

```bash
# add real elapsed-days (days_T0..T3) from the TCIA image manifests
python scripts/add_elapsed_days.py --csv data/BreastDCEDL_ISPY2_metadata_longitudinal.csv \
    --manifests data/ISPY2-719-Image-manifest.xlsx data/ACRIN-6698-Image-manifest.xlsx \
    --out data/BreastDCEDL_ISPY2_metadata_longitudinal.csv

# build the segmentation-free enriched tabular (17-D clinical/treatment + phase + days columns)
python scripts/build_metadata.py --csv data/BreastDCEDL_ISPY2_metadata_longitudinal.csv \
    --ispy2-xlsx data/ISPY2-metadata.xlsx --out data/metadata_enriched.csv

python scripts/make_splits.py --csv data/metadata_enriched.csv --out data/splits
```

**2 — Extract frozen embeddings**

```bash
python scripts/extract_pillar.py --nifti data/BreastDCEDL_ISPY2 \
    --metadata-csv data/metadata_enriched.csv --splits-dir data/splits --out data/emb_global      # 3D
python scripts/extract_vit2d.py  --zip data/BreastDCEDL_ISPY2.zip \
    --csv data/metadata_enriched.csv --splits-dir data/splits --out-emb data/emb_vit2d            # 2D
```

**3 — Train and evaluate**

```bash
python scripts/run_experiments.py --global-dir data/emb_global \
    --metadata-csv data/metadata_enriched.csv --splits-dir data/splits --output-dir results/exp_3d
python scripts/run_experiments.py --global-dir data/emb_vit2d \
    --metadata-csv data/metadata_enriched.csv --splits-dir data/splits --output-dir results/exp_2d
python scripts/clinical_baseline.py --metadata-csv data/metadata_enriched.csv \
    --splits-dir data/splits --output-dir results/clinical
```

Reported numbers are the mean ± std over multiple random seeds; rerun `run_experiments.py` with
different `--seed` values into the same `--output-dir`.

**4 — Aggregate**

```bash
python scripts/aggregate.py --dir results/exp_3d
python scripts/aggregate.py --dir results/exp_2d
python scripts/aggregate.py --dir results/clinical
```

## Method notes

- **Clinical vector (17-D):** four binary indicators (HR, HER2, MammaPrint, menopausal), age/100, and
  twelve treatment-drug indicators (`src/data.py:build_tabular_full`, `src/tabular.py`).
- **Elapsed-time positional encoding** uses real days since T0 (`days_T*`, from
  `add_elapsed_days.py`): each timepoint token is offset by `[clip(days/180), log1p(days)/6,
  normalized-index]`.
- **Metrics** are the mean ± std over multiple random seeds on the untouched test split.

## Citation

```bibtex
@inproceedings{titocruz2026longitudinal,
  title     = {Longitudinal 3D Foundation Modeling for Neoadjuvant Breast Cancer Response Prediction from Serial DCE-MRI},
  author    = {Tito Cruz, Fidel Omar and Ghafouri, Neda and Wang, Zengyan and Khosravi, Pegah and Tian, Yu and Chen, Chen},
  booktitle = {Applications of Medical AI (AMAI) Workshop, MICCAI},
  year      = {2026},
}
```

## License

Released under the MIT License — see [`LICENSE`](LICENSE).
