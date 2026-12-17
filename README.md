# Electricity Demand Forecasting System

An hourly electricity-demand forecasting project using PJM's PJME dataset. The repository is organized as a reproducible data and machine-learning pipeline, with notebooks for exploration and model analysis.

> **Project status:** the data preparation, calendar feature engineering, baseline Random Forest/XGBoost training, evaluation notebooks, and a Docker training workflow are starter implementations. Weather integration, PyTorch LSTM training, SHAP analysis, MLflow tracking, FastAPI serving, Evidently monitoring, automated retraining, and a Streamlit dashboard are planned extensions and should not be described as completed until implemented and tested.

## 1. Dataset

Download the PJME hourly electricity consumption CSV and place it at:

```text
data/raw/PJME_hourly.csv
```

The expected raw columns are `Datetime` and `PJME_MW`. The raw dataset is deliberately excluded from Git to keep the repository lightweight and avoid redistributing data without checking its licence and source terms.

The initial pipeline uses **PJME only**. The source GitHub notebook combined multiple utility datasets; its pooled multi-company metrics are not comparable to results from this PJME-only experiment.

## 2. Project structure

```text
.
├── .github/
│   └── workflows/
│       ├── ci.yml
│       └── docker-publish.yml
├── artifacts/
│   ├── figures/
│   ├── metrics/
│   ├── models/
│   └── reports/
├── data/
│   ├── external/
│   ├── processed/
│   └── raw/
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_analysis.ipynb
│   └── 03_model_comparison.ipynb
├── src/
│   ├── data/
│   ├── features/
│   └── models/
├── tests/
├── .dockerignore
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

## 3. Local setup (Windows PowerShell)

Create and activate a virtual environment:

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place `PJME_hourly.csv` in `data/raw/`.

## 4. Run the data pipeline

Run commands from the repository root:

```powershell
python src/data/validate.py
python src/data/preprocess.py
python src/features/build_features.py
python src/models/train.py
```

Outputs:

- `data/processed/PJME_processed.csv`
- `data/processed/PJME_features.csv`
- `artifacts/reports/data_validation_report.json`
- `artifacts/models/random_forest.joblib`
- `artifacts/models/xgboost.joblib`
- `artifacts/metrics/baseline_model_comparison.csv`

The training script uses a chronological holdout split and reports MAE, RMSE, MAPE and R². Run it locally to obtain actual project metrics; do not copy the original multi-company notebook's scores as PJME results.

### Hyperparameter tuning

```powershell
python src/models/tune.py --trials 20
```

The tuning script uses a chronological validation split. For a final unbiased evaluation, reserve a separate later test period and do not use it to choose hyperparameters.

## 5. Notebooks

Run Jupyter from the project root:

```powershell
jupyter notebook
```

Recommended order:

1. `01_data_exploration.ipynb` — raw-data schema, timestamp quality, demand distributions and temporal patterns.
2. `02_feature_analysis.ipynb` — calendar/holiday features, lag and rolling features, correlation and feature plots. Creates `data/processed/PJME_modeling_features.csv`.
3. `03_model_comparison.ipynb` — chronological holdout comparison of Random Forest and XGBoost. Saves metrics, fitted models and diagnostic figures.

The feature-analysis notebook's lag features are row-based. Missing or duplicated timestamps can make row-based lags differ from true elapsed-hour lags. Investigate timestamp anomalies before relying on them.

## 6. Artifacts directory

Generated files are stored separately from source code:

| Directory | Contents |
|---|---|
| `artifacts/metrics/` | CSV/JSON evaluation and tuning metrics |
| `artifacts/models/` | Serialized trained models |
| `artifacts/figures/` | Saved EDA, comparison and diagnostic plots |
| `artifacts/reports/` | Data validation and monitoring reports |

`.gitkeep` files preserve empty folders in Git. Generated outputs are ignored by default. If a particular model or report is important to share, deliberately add it or publish it as a GitHub Release artifact; avoid committing large generated files indiscriminately.

## 7. Docker

Docker runs the validation → preprocessing → calendar feature engineering → baseline training pipeline.

Build and run with Docker Compose:

```powershell
docker compose build
docker compose up --abort-on-container-exit
```

The raw dataset is mounted read-only from `data/raw`; processed data and artifacts are mounted back to the host folders. Docker is not a prediction API server in this version.

## 8. CI/CD with GitHub Actions

- `ci.yml` runs on pushes and pull requests to `main`: installs the lightweight test dependencies, compiles Python files, and runs pytest.
- `docker-publish.yml` builds and publishes the Docker image to GitHub Container Registry (GHCR) when you push a version tag such as `v0.1.0`.

To publish an image:

```powershell
git add .
git commit -m "Add forecasting notebooks and pipeline configuration"
git push
git tag v0.1.0
git push origin v0.1.0
```

The repository's Actions workflow needs package write permission, which is declared in the workflow. Check the Actions tab after pushing the tag.

## 9. Data-quality policy

The raw PJME timestamps previously showed duplicate timestamps and irregular hourly intervals during validation. This project does not automatically delete duplicate rows, average them, or fill missing demand with zero. These decisions require investigation of the timestamp convention (including possible daylight-saving-time effects) and should be documented before production modelling.

## 10. Roadmap

- [x] PJME data loading and basic validation
- [x] Calendar and holiday feature engineering
- [x] Random Forest and XGBoost baseline comparison
- [x] EDA and feature-analysis notebooks
- [x] Dockerized batch training workflow
- [x] GitHub Actions CI and tagged Docker publishing
- [ ] Resolve timestamp anomalies and formalize time-zone handling
- [ ] Weather data acquisition and geographically justified merge
- [ ] PyTorch LSTM training and fair model comparison
- [ ] Optuna tuning with a dedicated validation period
- [ ] SHAP model interpretation
- [ ] MLflow experiment tracking and model registry/versioning
- [ ] FastAPI inference service
- [ ] Evidently drift monitoring and safe retraining workflow
- [ ] Streamlit monitoring/prediction dashboard

## 11. Reproducibility and claims

The original notebook's reported metrics were generated on a different, multi-company setup. They are historical reference results only. The numbers produced by this repository's PJME-only evaluation are the results to report for this project.

Do not claim weather integration, LSTM results, model registry, API deployment, drift monitoring, automated retraining or dashboard delivery until those components have been implemented and verified.
