# Transformer-Based Blood Glucose Prediction

Benchmarking transformer and modern time-series architectures for continuous glucose monitoring (CGM) forecasting.

This repository accompanies research from the UVA Center for Diabetes Technology evaluating how well recent deep-learning time-series models predict future blood-glucose values from CGM data, and comparing them against classical and linear baselines.

## Overview

Continuous glucose monitors produce dense, noisy, non-stationary time series. Accurate short-horizon forecasting (30–60 min) is clinically valuable for closed-loop insulin delivery and hypoglycemia prevention. This repo provides a unified training/evaluation pipeline for several architectures on the same CGM preprocessing and splits, so results are directly comparable.

### Models included

| Family | Model |
|---|---|
| Transformers | Transformer, Informer, iTransformer, PatchTST, Crossformer, TimeXer |
| Mixer / linear | TimeMixer, DLinear |
| State-space | Mamba |
| Classical baseline | ARIMA |

## Repository structure

```
data_provider/   Dataset loaders and windowing
exp/             Training / evaluation experiment loops
layers/          Reusable attention, embedding, and decomposition blocks
models/          Model implementations
utils/           Metrics, early stopping, helpers
run.py           CLI entry point (train / test)
runtest.py       Batch evaluation driver
```

## Installation

Tested with Python 3.10 and CUDA 11.8.

```bash
# PyTorch (match your CUDA version — see https://pytorch.org)
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu118

# Remaining dependencies
pip install -r requirements.txt
```

## Usage

Train and evaluate a model from the command line:

```bash
python run.py \
    --model PatchTST \
    --root_path ./data \
    --data_path your_cgm_dataset.csv \
    --n_features 1 \
    --seq_len 96 \
    --pred_len 12 \
    --train_epochs 10 \
    --batch_size 32
```

Key arguments:

- `--model` — one of `Transformer`, `Informer`, `iTransformer`, `PatchTST`, `Crossformer`, `TimeXer`, `TimeMixer`, `DLinear`, `Mamba`
- `--seq_len` / `--pred_len` — input and forecast horizon (in CGM samples; typically 5 min each)
- `--features` — `S` (univariate glucose), `M` (multivariate), `MS` (multivariate → univariate)
- `--itrs` — number of seeded repetitions for reporting mean ± std

Results, checkpoints, and configs are written under `results/<dataset>/<setting>/`.

Run only evaluation on a trained checkpoint by passing `--test`.

## Data

The clinical CGM datasets used in the publication are not redistributed here due to IRB/privacy restrictions. The pipeline expects a CSV with a timestamp column and one or more numeric columns (glucose plus optional covariates). A small synthetic demo dataset will be added for reproducibility testing.

## Results

Publication RMSE comparison table and example forecast plots will be added here.

## Citation

If you use this code, please cite the associated publication (citation metadata in `CITATION.cff`, coming soon).

## License

See `LICENSE`.

## Acknowledgements

Model implementations adapt reference code from [Time-Series-Library](https://github.com/thuml/Time-Series-Library) and the respective papers for each architecture.
