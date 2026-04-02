# FedAIR MLOps Project

Federated air quality forecasting system for PM2.5 prediction across multiple monitoring stations, built around the FedAIR approach (CNN + GRU + self-attention) with an end-to-end MLOps workflow.

## Overview

This project trains a global forecasting model from decentralized station data without sharing raw data between clients. It includes:
- Federated training pipeline
- Experiment tracking with MLflow
- Monitoring API with drift detection
- Streamlit dashboards for health authority and citizen views
- Docker and Kubernetes deployment assets

## Project Structure

```text
MlOps_Project/
├── data_ingestion/              # Station-wise loading and stream simulation
├── data_preprocessing/          # Cleaning, feature engineering, splits
├── models/                      # FedAIR client/server model definitions
├── fed_learning/                # Federated trainer and aggregators
├── training/                    # End-to-end training entrypoint
├── monitoring/                  # FastAPI service + drift detection
├── dashboard/                   # Streamlit dashboards
├── mlops_pipeline/
│   ├── docker/                  # Dockerfile
│   └── k8s/                     # Kubernetes manifests
├── tests/                       # Unit tests
├── utils/                       # Centralized config
├── run_training.py
├── run_quick_test.py
├── requirements.txt
└── setup.py
```

## Tech Stack

- Python 3.9+
- PyTorch, NumPy, pandas, scikit-learn
- MLflow
- FastAPI + Uvicorn
- Streamlit + Plotly
- Docker + Kubernetes

## Prerequisites

- Python 3.9 or newer
- pip
- Optional: CUDA GPU for faster training
- Optional: Docker and Kubernetes for containerized deployment

## Installation

```bash
pip install -r requirements.txt
```

Optional editable install:

```bash
pip install -e .
```

## Configuration

Main configuration is in `utils/config.py`.

Important: the default data path is currently an absolute local Windows path in `DATA_ROOT`. Update it to your dataset location before training.

Example:

```python
DATA_ROOT = Path(r"D:\path\to\pollutant\pollutant")
```

## Running the Project

### 1) Run federated training

```bash
python training/train_federated.py
```

Alternative wrapper:

```bash
python run_training.py
```

### 2) Run quick validation script

```bash
python run_quick_test.py
```

### 3) Start monitoring API

```bash
python -m uvicorn monitoring.monitor_api:app --host 0.0.0.0 --port 8000
```

### 4) Launch dashboards

```bash
streamlit run dashboard/health_dashboard.py
streamlit run dashboard/citizen_dashboard.py
```

## Monitoring API Endpoints

Typical endpoints exposed by the service:
- `GET /health`
- `POST /predict`
- `GET /metrics`
- `GET /prometheus/metrics`

## MLflow Tracking

To inspect experiment logs locally:

```bash
mlflow ui --port 5000
```

Then open `http://localhost:5000`.

## Testing

```bash
pytest tests -v
```

Current automated tests are focused on core model behavior (`tests/test_models.py`).

## Containerization and Deployment

### Docker

```bash
docker build -t fedair-server -f mlops_pipeline/docker/Dockerfile .
docker run -p 8000:8000 fedair-server
```

### Kubernetes

```bash
kubectl apply -f mlops_pipeline/k8s/deployment.yaml
```

## Known Limitations / Notes

- `DATA_ROOT` is machine-specific by default and must be changed locally.
- Test coverage is currently limited (mostly model-level tests).
- `setup.py` defines `fedair-monitor=monitoring.monitor_api:main`, but `monitor_api.py` may not expose `main()`; run monitoring with Uvicorn command above.
- Some legacy docs may mention files (for example dashboard-specific Dockerfile or docker-compose) that are not present in this repository snapshot.

## Next Improvements

- Make data path configurable through environment variables
- Add broader tests for ingestion, preprocessing, API, and dashboards
- Align packaging entry points with actual runtime functions
- Add a reproducible `docker-compose` local stack (API + MLflow + dashboards)

