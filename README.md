# SC-HBRB

## Project overview

SC-HBRB is a semantically structured, compact hierarchical belief rule framework for multi-source classification. This repository contains the core model applied to preprocessed feature frames. Dataset preparation, experimental splits and benchmark runs are maintained separately.

## Core method

Within each fixed view, single-attribute candidates use observed discrete values or training-set tertiles. A greedy selector combines newly covered samples, the increase in maximum single-rule support for each class, rule quality and structural conflict. Upper rules are generated from the selected lower models’ beliefs. Hard activation and quality-weighted normalized aggregation yield class beliefs, with a uniform fallback when no usable mass is available. An optional pooled split conformal calibrator uses the NumPy higher quantile and adds the argmax class to empty sets.

## Repository structure

- `sc_hbrb/config.py` lists the ordered feature views.
- `sc_hbrb/rule_generation.py`, `rule_statistics.py` and `submodular_selector.py` construct and select rules.
- `sc_hbrb/model.py`, `inference.py` and `conformal.py` provide model construction, prediction and calibration.
- `examples/minimal_usage.py` shows the three input frames.

## Installation

Use Python 3.13 and run the following from the repository root.

```sh
python -m pip install -r requirements.txt
```

## Input format

Supply pandas DataFrames with the numeric feature columns listed in `config.py`. The stress profile uses five views and the integer target `stress_level` (0, 1, 2). The retrospective OULAD profile uses four views and `target` (0, 1). Provide labeled training and independent labeled calibration frames. Prediction requires the feature columns. Preserve the feature encoding used to prepare the training data.

## Basic usage

```python
from sc_hbrb import ConformalCalibrator, fit_model

model = fit_model(train, profile="stress")
cal_beliefs, _ = model.predict_beliefs(calibration)
calibrator = ConformalCalibrator(alpha=0.10).fit(
    cal_beliefs, calibration["stress_level"].to_numpy()
)
labels, beliefs, view_beliefs = model.predict(features)
prediction_sets = calibrator.predict_sets(beliefs)
```

## License

No open-source license has been granted for this copy.
