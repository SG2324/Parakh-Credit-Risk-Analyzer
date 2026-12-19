# पrakh — AI-Powered Credit Risk Analyzer

An interactive credit risk assessment web application built with **XGBoost**, **FastAPI**, **Streamlit**, and **Plotly**. Trained on **50,000+ Indian user credit records**, it evaluates applicant financials, loan portfolios, repayment history, and enquiry patterns to classify risk and provide underwriting guidance.

## Features
- **Risk Classification & Scoring**: Predicts user-friendly risk levels (**Low Risk**, **Moderate Risk**, **Elevated Risk**, **High Risk**) with a `0–100` risk gauge and class likelihoods.
- **Explainable Drivers & Benchmarks**: Shows top factors influencing each rating (`pred_contribs`) and compares applicant ratios against dataset medians.
- **Actionable Underwriting Steps & What-If Simulator**: Tailored next steps per risk tier, interactive sensitivity sliders, and **Bulk CSV Upload** (`/predict/batch`).
- **Single-Service Render Ready**: Configured via `render.yaml` and `start.sh` to run FastAPI internally (`127.0.0.1:8000`) and Streamlit publicly (`$PORT`).

## Run Locally

Start FastAPI and Streamlit in two terminals:

```powershell
python -m uvicorn app.backend.main:app --host 127.0.0.1 --port 8000
```

```powershell
python -m streamlit run app/frontend/app.py --server.port 8501
```

## Deploy on Render

Push this repository to GitHub and create a **Blueprint** (or **Web Service**) on Render using `render.yaml` (`bash start.sh`).
