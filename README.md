# PredictX — Contextual Failure Prediction for Industrial Machines

Predicts machine failures from IoT sensor telemetry, enriched with external operating context (ambient temperature, humidity, factory load). Built as a full, tested ML pipeline: ingestion → feature engineering → context fusion → leak-free imbalanced training → threshold tuning → SHAP explainability → drift monitoring.

![Python](https://img.shields.io/badge/Python-3.11-blue) ![LightGBM](https://img.shields.io/badge/LightGBM-4.3-green) ![SHAP](https://img.shields.io/badge/explainability-SHAP-orange) ![pytest](https://img.shields.io/badge/tests-pytest-informational)

## Why it's interesting

- **Imbalanced data done right** — machine failures are ~3% of samples. SMOTE runs *inside* each cross-validation fold (`imblearn.Pipeline`), so synthetic samples never leak into validation. There is a dedicated test for this (`tests/test_smote_leakage.py`).
- **Context fusion** — sensor data alone misses the environment. Engineered features such as *Ambient Gap*, *Load Stress*, *Heat Stress*, *Mechanical Stress* and *Wear Efficiency* combine internal and external signals.
- **Decision threshold tuning** — picks the threshold that maximises F1 on the precision–recall curve instead of using a default of 0.5.
- **Robustness check** — evaluates the model under injected sensor noise.
- **Explainability** — SHAP TreeExplainer summary and beeswarm plots plus a top-10 feature report.
- **Production concerns** — Kolmogorov–Smirnov drift detection on incoming data, Optuna hyperparameter tuning, structured logging and custom exceptions.

## Pipeline

```
AI4I 2020 sensor data ──► ingest ──► features (rolling mean / std / variance)
                                          │
              simulated external context ─┴─► context fusion
                                                   │
                     SMOTE + LightGBM (Stratified K-Fold) ──► threshold tuning
                                                   │
                         SHAP explainability · KS drift detection · inference CLI
```

## Results

Ablation (Random Forest baseline, macro F1):

| Model | Features | Score |
|---|---|---|
| A | Internal sensors only | 0.652 |
| B | Internal + external context | 0.662 |

The context features add a measurable lift over sensors alone.

## Quick start

```bash
pip install -r requirements.txt
make pipeline                                  # ingest → train → evaluate → explain
make tune                                      # Optuna search (50 trials), then retrain
make predict INPUT=path/to/sensors.csv         # batch inference
make drift NEW=path/to/new_sensors.csv         # drift report
make test                                      # run the test suite
```

## Project structure

```
src/        ingest · features · context · train · tune · evaluate · explain · predict · drift · report
tests/      unit tests for every pipeline stage, including SMOTE leakage
custom_logging/, exception/   structured logging and error handling
notebooks/  exploration
```

## Dataset

[AI4I 2020 Predictive Maintenance Dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) (UCI), downloaded with `ucimlrepo`.

---
Built during the Infotact Data Science / ML internship. See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for the weekly contribution log.
