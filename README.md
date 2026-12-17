# Parakh Credit Risk Intelligence

Interactive Indian consumer credit risk assessment platform built with **XGBoost**, **FastAPI**, **Streamlit**, and **Plotly**, ready for single-service deployment on **Render**.

## Features
- **FastAPI Backend (`app/backend/`)**:
  - Loads `artifacts/credit_risk_bundle.pkl` once at startup via `lifespan`.
  - Runs the exact `app/preprocessing.py` pipeline (`apply_cleaning`, `engineer`, `build_X`).
  - Returns `P1`–`P4` class probabilities, composite `0–100` risk score, dataset median benchmarks, local feature attributions (`pred_contribs`), and tier-specific underwriting steps.
  - Supports single-applicant (`/predict`) and bulk CSV (`/predict/batch`) scoring.
- **Streamlit Risk Dashboard (`app/frontend/app.py`)**:
  - Sample presets (`P1`–`P4`), structured 5-tab bureau intake form, and live applicant vitals strip.
  - Executive Verdict Card + Risk Gauge + Probability Distribution.
  - Underwriting Action Plan, 50k+ Median Benchmark Comparison, Loan Portfolio Mix, TreeSHAP Driver Explainability, and What-If Simulator.

## Run Locally (Windows PowerShell)

1. Start FastAPI:
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
   ```
2. Start Streamlit (in a second terminal):
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app/frontend/app.py --server.port 8501
   ```

## Deploy on Render (Single Web Service)
Push this repository to GitHub and create a **Blueprint** (or **Web Service**) on Render using `render.yaml` (`startCommand: bash start.sh`).
