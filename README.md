# dropout-table

dropout-table measures how a multi-modal Earth observation model changes when one or more sensors are missing. The comparison is a full-modality baseline against every non-empty subset of the remaining modalities, with the score and the delta. A paired bootstrap interval sits on the delta.

Fusion scores are usually published with optical, SAR, DEM, and thermal all present. A missing pass, a failed SAR acquisition, or a DEM that never arrived is a different model. The table says which sensors the score depends on.

## Install

Python 3.11 or newer.

```bash
pip install dropout-table
```

CSV, NPZ, and the built-in linear discriminant need only NumPy. Parquet and scikit-learn estimators need the extra:

```bash
pip install "dropout-table[tabular]"
```

The project lives at [github.com/Priahi/dropout-table](https://github.com/Priahi/dropout-table).

## Smoke fixture

The built-in fixture is a deterministic draw from class-conditional Gaussians. Four classes. Optical encodes one class bit and SAR encodes the other, both with overlap. DEM is a weak shift. Thermal is unit noise with no class mean. It is not imagery, not an archive, and not a result you can cite as Earth observation performance.

```bash
dropout-table dropout --smoke --metric accuracy
```

```python
from dropout_table import evaluate_modality_dropouts, make_smoke_fixture, to_markdown

report = evaluate_modality_dropouts(
    make_smoke_fixture(n_samples=360, seed=0),
    metrics=["accuracy"],
)
print(to_markdown(report))
```

Default seeds are `0,1,2`, the test fraction is `0.3`, and the interval uses `1000` paired resamples. The table below is that command.

Smoke fixture: synthetic Gaussian features, not Earth observation measurements and not a published result. Modality dropout for lda on smoke-fixture (classification, protocol=mask, n=360, test n=108, seeds=0,1,2). Positive delta means the subset scored worse than the full set. Intervals are 95% paired percentile bootstrap CIs of the mean across seeds (1000 resamples).

| Subset | Dropped | Metric | Baseline | Score | Delta | 95% CI | n_test |
|---|---|---|---:|---:|---:|---|---:|
| full | none | accuracy | 0.840 | 0.840 | 0.000 | [0.000, 0.000] | 108 |
| optical+sar+dem | thermal | accuracy | 0.840 | 0.849 | -0.009 | [-0.028, 0.006] | 108 |
| optical+sar+thermal | dem | accuracy | 0.840 | 0.855 | -0.015 | [-0.037, 0.003] | 108 |
| optical+dem+thermal | sar | accuracy | 0.840 | 0.444 | 0.395 | [0.340, 0.451] | 108 |
| sar+dem+thermal | optical | accuracy | 0.840 | 0.497 | 0.343 | [0.287, 0.398] | 108 |
| optical+sar | dem+thermal | accuracy | 0.840 | 0.840 | -0.000 | [-0.025, 0.025] | 108 |
| optical+dem | sar+thermal | accuracy | 0.840 | 0.485 | 0.355 | [0.296, 0.414] | 108 |
| optical+thermal | sar+dem | accuracy | 0.840 | 0.488 | 0.352 | [0.293, 0.407] | 108 |
| sar+dem | optical+thermal | accuracy | 0.840 | 0.506 | 0.333 | [0.275, 0.392] | 108 |
| sar+thermal | optical+dem | accuracy | 0.840 | 0.441 | 0.398 | [0.340, 0.454] | 108 |
| dem+thermal | optical+sar | accuracy | 0.840 | 0.256 | 0.583 | [0.525, 0.642] | 108 |
| optical | sar+dem+thermal | accuracy | 0.840 | 0.491 | 0.349 | [0.287, 0.410] | 108 |
| sar | optical+dem+thermal | accuracy | 0.840 | 0.420 | 0.420 | [0.361, 0.478] | 108 |
| dem | optical+sar+thermal | accuracy | 0.840 | 0.259 | 0.580 | [0.522, 0.636] | 108 |
| thermal | optical+sar+dem | accuracy | 0.840 | 0.222 | 0.617 | [0.562, 0.676] | 108 |

Full-set accuracy is 0.840, not a perfect score. Dropping SAR costs 0.395 accuracy. Dropping optical costs 0.343. Both intervals sit above zero. Dropping DEM or thermal does not hurt: those groups carry little class signal here, and masking them can raise accuracy by a small amount (a negative delta).

## Your data

CSV and Parquet columns are either named `modality__feature` or passed in an explicit group map. NPZ stores one array per modality plus `y`, `label`, or `target`.

Column layout, not a measurement:

```text
sample_id,label,optical__ndvi,optical__red,sar__vv,sar__vh,dem__elevation,dem__slope,thermal__lst
p0,forest,0.62,0.11,-8.4,-14.2,240.0,4.1,291.5
```

```bash
dropout-table dropout \
  --data plots.csv \
  --target label \
  --task classification \
  --model sklearn.linear_model:LogisticRegression \
  --seeds 0,1,2,3,4 \
  --format all \
  --output-dir tables
```

`--format all` writes `dropout-table.md`, `dropout-table.json`, and `dropout-table.csv`. `--subsets loo` keeps the full set and each single-sensor drop. The default `--subsets all` enumerates every non-empty subset, which is 15 rows per metric for four modalities.

```python
from sklearn.linear_model import LogisticRegression

from dropout_table import SklearnEstimator, evaluate_modality_dropouts, load_feature_table, to_json

features = load_feature_table(
    "plots.csv",
    target="label",
    groups={
        "optical": ["optical__ndvi", "optical__red"],
        "sar": ["sar__vv", "sar__vh"],
        "dem": ["dem__elevation", "dem__slope"],
        "thermal": ["thermal__lst"],
    },
)
report = evaluate_modality_dropouts(
    features,
    SklearnEstimator(LogisticRegression(max_iter=500), name="logreg"),
    seeds=(0, 1, 2, 3, 4),
    metrics=["accuracy", "macro_f1"],
)
text = to_json(report)
```

A callable `predict(features) -> labels` is a frozen predictor. It only supports `protocol="mask"` and `standardize=False`, because the function is already trained.

An in-memory table is a `FeatureTable`: one `(n, d)` array per modality, a target vector, and feature names.

## How a row is computed

Each seed draws a stratified train/test split (random split for regression). Features are standardized with the training mean and standard deviation unless you pass `standardize=False`.

`protocol="mask"` (the default) fits one model on every modality. At test time, dropped columns are set to the training mean, which is 0 after standardization. This is the "sensor failed at inference" question.

`protocol="retrain"` fits a fresh model on the columns that subset keeps. This is the "train without that sensor" question.

`Baseline` is the mean full-set score across seeds. `Score` is the mean subset score. `Delta` is `baseline - score` when higher is better (accuracy, macro-F1) and `score - baseline` when lower is better (Brier, MAE, RMSE, ECE). The interval resamples each seed's test rows, recomputes that seed's delta, and takes the percentile interval of the average across seeds.

Classification defaults to accuracy. Regression defaults to MAE. Pass `--metric accuracy,macro_f1` or `metrics=["mae", "rmse"]` for more. Brier and ECE need `predict_proba`.

Integer targets with at most 20 distinct values are read as classification. Pass `--task regression` when a count or index is continuous.

## Array perturbations

`dropout-table run` still scores `CHW` and `TCHW` samples under sensor, band, cloud, date-gap, and noise masks. The zero-noise `landcover` task is an identifiability construction: the nearest-centroid model is perfect on clean inputs by design, and that score does not measure sensor value. Use the smoke fixture above for that check.

```bash
dropout-table run \
  --model synthetic-fusion \
  --task landcover \
  --perturb drop-sensor,cloud,date-gap
```

```python
from dropout_table import evaluate, make_synthetic_dataset, make_synthetic_model

dataset = make_synthetic_dataset("landcover", n_samples=64, noise_std=0.0, seed=0)
table = evaluate(make_synthetic_model("landcover"), dataset, "drop-sensor", seed=0)
```

A local factory `package.module:build` can supply a `predict(sample) -> Prediction` model. Checkpoints are never downloaded.

## Limitations

- The smoke fixture is synthetic. Do not cite it as Earth observation performance.
- The mask fill is the training mean (or literal 0 when standardization is off). It is a missingness convention, not a sensor model.
- The bootstrap covers resampling of the test split. It does not cover a new site, label mistakes, or spatial autocorrelation.
- Subset count is `2^M - 1`. Wide modality sets get large tables. Use `--subsets loo` when you only want single-sensor drops.
- Parquet and scikit-learn require the `tabular` extra.
- The library holds the table in memory. It does not stream a data lake.
- No model weights are downloaded.

## Development

```bash
pip install -e ".[dev]"
ruff check .
mypy
pytest
```

## License

Apache-2.0. See `LICENSE`.
