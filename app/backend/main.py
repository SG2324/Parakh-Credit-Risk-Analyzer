import io
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from app.backend.predictor import TIER_INFO, RiskPredictor
from app.backend.schemas import (
    ApplicantInput,
    BatchPredictionResponse,
    HealthResponse,
    MetadataResponse,
    PredictionResponse,
)
from app.preprocessing import EDU_MAP

DEFAULT_BUNDLE_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "credit_risk_bundle.pkl"


def get_bundle_path() -> Path:
    return Path(os.getenv("MODEL_BUNDLE_PATH", str(DEFAULT_BUNDLE_PATH)))


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle_path = get_bundle_path()
    if not bundle_path.exists():
        raise RuntimeError(f"Model bundle not found at {bundle_path}")
    app.state.predictor = RiskPredictor.from_path(bundle_path)
    yield


app = FastAPI(
    title="Parakh Credit Risk API",
    description="XGBoost-powered multi-class Indian credit risk assessment API (P1-P4).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_predictor(request: Request) -> RiskPredictor:
    predictor: Optional[RiskPredictor] = getattr(request.app.state, "predictor", None)
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    return predictor


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    predictor: Optional[RiskPredictor] = getattr(request.app.state, "predictor", None)
    if predictor is None:
        return HealthResponse(status="loading", model_loaded=False, feature_count=0, classes=[])
    return HealthResponse(
        status="ok",
        model_loaded=True,
        feature_count=len(predictor.feature_columns),
        classes=predictor.classes,
    )


@app.get("/metadata", response_model=MetadataResponse)
def metadata(request: Request) -> MetadataResponse:
    predictor = _get_predictor(request)
    return MetadataResponse(
        classes=predictor.classes,
        tier_info=TIER_INFO,
        categorical_options={
            "EDUCATION": list(EDU_MAP.keys()),
            "MARITALSTATUS": ["Married", "Single"],
            "GENDER": ["M", "F"],
            "last_prod_enq2": ["PL", "CC", "ConsumerLoan", "HL", "AL", "others"],
            "first_prod_enq2": ["PL", "CC", "ConsumerLoan", "HL", "AL", "others"],
        },
        medians=predictor.medians,
        feature_count=len(predictor.feature_columns),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(applicant: ApplicantInput, request: Request) -> PredictionResponse:
    predictor = _get_predictor(request)
    return predictor.predict_one(applicant.model_dump())


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: Request, file: UploadFile = File(...)) -> BatchPredictionResponse:
    predictor = _get_predictor(request)
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")
    content = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc
    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains no rows.")
    if len(df) > 5000:
        raise HTTPException(status_code=400, detail="Batch limit is 5,000 rows per upload.")
    return predictor.predict_batch(df)
