# Changelog

## 0.1.0 - 2026-12-17

First public release.

- Load multi-modal feature tables from CSV, Parquet, and NPZ. Columns can be grouped as optical, SAR, DEM, thermal, or any other named modality.
- Score a full-modality baseline against every non-empty dropped-modality subset, with the score delta.
- Fit a scikit-learn estimator, a custom `fit`/`predict` object, or the built-in linear discriminant. Use a test-time mask or refit each subset.
- Repeat the train/test split across seeds and attach a paired percentile bootstrap interval.
- Write Markdown, JSON, and CSV tables.
- Ship a noisy smoke fixture where dropping optical or SAR lowers accuracy. The fixture is synthetic and is not Earth observation evidence.
- Keep the array harness for sensor, band, cloud, date-gap, and noise perturbations on `CHW` and `TCHW` inputs.
- Publish to PyPI with Trusted Publishing when a `v*` tag is pushed.
