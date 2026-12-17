import json
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

from app.preprocessing import EDU_MAP, MISSING_VALUE, apply_cleaning, build_X, engineer, preprocess_new
from app.backend.schemas import (
    BatchPredictionResponse,
    BatchPredictionRow,
    DriverImpact,
    EngineeredMetric,
    PredictionResponse,
    TierGuidance,
)

TIER_INFO: Dict[str, TierGuidance] = {
    "P1": TierGuidance(
        tier="P1",
        short_label="Low Risk",
        label="Low Risk — Strong Credit Profile",
        decision="Recommended for Priority Approval",
        color="#2e7d5b",
        summary=(
            "Strong credit history, reliable on-time repayments, and steady income."
        ),
        recommended_steps=[
            "Proceed with fast-track approval and standard e-KYC verification.",
            "Eligible for competitive interest rates and higher credit limits.",
            "Confirm monthly EMIs stay comfortably within income limits.",
        ],
    ),
    "P2": TierGuidance(
        tier="P2",
        short_label="Moderate Risk",
        label="Moderate Risk — Standard Profile",
        decision="Recommended for Standard Approval",
        color="#d97706",
        summary=(
            "Healthy overall profile with minor credit usage or shorter credit history."
        ),
        recommended_steps=[
            "Approve under standard loan terms and interest rates.",
            "Verify recent 3 months' salary slips or bank statements.",
            "Set up auto-debit (e-NACH) before loan disbursal.",
        ],
    ),
    "P3": TierGuidance(
        tier="P3",
        short_label="Elevated Risk",
        label="Elevated Risk — Needs Manual Review",
        decision="Requires Manual Underwriting Review",
        color="#ea580c",
        summary=(
            "Mixed signals such as recent loan enquiries, past late payments, or limited credit history."
        ),
        recommended_steps=[
            "Do not auto-approve—assign to a credit officer for manual review.",
            "Review 6 months' bank statements and confirm total EMIs stay under 45% of income.",
            "Check reasons for any past late payments or recent loan applications.",
            "Consider a smaller loan amount, shorter tenure, or adding a co-applicant/collateral.",
        ],
    ),
    "P4": TierGuidance(
        tier="P4",
        short_label="High Risk",
        label="High Risk — Likely Decline",
        decision="Not Recommended for Unsecured Approval",
        color="#c23b2b",
        summary=(
            "High risk of missed payments due to serious past delays, low credit score, or heavy recent borrowing."
        ),
        recommended_steps=[
            "Decline unsecured loan/card application under standard policy.",
            "If still considering, require full collateral or a strong co-applicant.",
            "Suggest a secured FD-backed card or 6 months of on-time payments before re-applying.",
        ],
    ),
}

FEATURE_LABELS: Dict[str, str] = {
    "Credit_Score": "CIBIL Credit Score",
    "NETMONTHLYINCOME": "Net Monthly Income (₹)",
    "log_income": "Log Monthly Income",
    "AGE": "Applicant Age (Years)",
    "EDUCATION": "Education Level (Encoded)",
    "Tot_Active_TL": "Active Trade Lines",
    "Total_TL_opened_L6M": "Accounts Opened (Last 6M)",
    "Tot_TL_closed_L6M": "Accounts Closed (Last 6M)",
    "Tot_TL_closed_L12M": "Accounts Closed (Last 12M)",
    "pct_tl_open_L6M": "% Accounts Opened (6M)",
    "pct_tl_closed_L6M": "% Accounts Closed (6M)",
    "pct_tl_open_L12M": "% Accounts Opened (12M)",
    "pct_tl_closed_L12M": "% Accounts Closed (12M)",
    "pct_of_active_TLs_ever": "Active Accounts Share",
    "Tot_Missed_Pmnt": "Total Missed Payments",
    "missed_pmnt_per_tl": "Missed Payments / Account",
    "ever_missed": "Ever Missed Payment Flag",
    "num_times_delinquent": "Delinquency Count",
    "delinq_rate": "Delinquency Rate / Account",
    "num_times_60p_dpd": "60+ DPD Count",
    "severe_delinq_ratio": "Severe Delinquency (60+ DPD) Share",
    "max_recent_level_of_deliq": "Max Recent Delinquency Level",
    "recent_level_of_deliq": "Recent Delinquency Level",
    "num_deliq_12mts": "Delinquencies (Last 12M)",
    "num_deliq_6_12mts": "Delinquencies (6-12M)",
    "num_std": "Standard Asset Reports",
    "num_std_6mts": "Standard Reports (6M)",
    "num_sub": "Sub-Standard Reports",
    "num_sub_12mts": "Sub-Standard Reports (12M)",
    "num_dbt": "Doubtful Asset Reports",
    "num_dbt_12mts": "Doubtful Reports (12M)",
    "num_lss": "Loss Asset Reports",
    "tot_enq": "Total Credit Enquiries",
    "enq_L3m": "Enquiries (Last 3M)",
    "enq_recent_ratio": "Recent Enquiry Share (6M / 12M)",
    "time_since_recent_enq": "Days Since Recent Enquiry",
    "time_since_recent_payment": "Days Since Recent Payment",
    "Age_Newest_TL": "Newest Account Age (Months)",
    "credit_history_to_age": "Credit History / Age Ratio",
    "job_stability": "Job Tenure / Age Ratio",
    "secured_ratio": "Secured Accounts Ratio",
    "new_credit_velocity": "New Credit Velocity (6M / 12M)",
    "CC_TL": "Credit Card Accounts",
    "Consumer_TL": "Consumer Loan Accounts",
    "Gold_TL": "Gold Loan Accounts",
    "Home_TL": "Home Loan Accounts",
    "PL_TL": "Personal Loan Accounts",
    "Other_TL": "Other Loan Accounts",
    "CC_enq": "Credit Card Enquiries",
    "CC_enq_L6m": "CC Enquiries (6M)",
    "CC_enq_L12m": "CC Enquiries (12M)",
    "PL_enq": "Personal Loan Enquiries",
    "PL_enq_L6m": "PL Enquiries (6M)",
    "pct_PL_enq_L6m_of_ever": "PL Enquiries 6M / Ever",
    "pct_CC_enq_L6m_of_ever": "CC Enquiries 6M / Ever",
    "CC_Flag": "Has Credit Card",
    "PL_Flag": "Has Personal Loan",
    "HL_Flag": "Has Home Loan",
    "GL_Flag": "Has Gold Loan",
    "MARITALSTATUS_Married": "Marital Status: Married",
    "MARITALSTATUS_Single": "Marital Status: Single",
    "GENDER_F": "Gender: Female",
    "GENDER_M": "Gender: Male",
    "last_prod_enq2_AL": "Last Enquiry: Auto Loan",
    "last_prod_enq2_CC": "Last Enquiry: Credit Card",
    "last_prod_enq2_ConsumerLoan": "Last Enquiry: Consumer Loan",
    "last_prod_enq2_HL": "Last Enquiry: Home Loan",
    "last_prod_enq2_PL": "Last Enquiry: Personal Loan",
    "last_prod_enq2_others": "Last Enquiry: Others",
    "first_prod_enq2_AL": "First Enquiry: Auto Loan",
    "first_prod_enq2_CC": "First Enquiry: Credit Card",
    "first_prod_enq2_ConsumerLoan": "First Enquiry: Consumer Loan",
    "first_prod_enq2_HL": "First Enquiry: Home Loan",
    "first_prod_enq2_PL": "First Enquiry: Personal Loan",
    "first_prod_enq2_others": "First Enquiry: Others",
}

RISK_WEIGHTS = {"P1": 0.0, "P2": 33.33, "P3": 66.67, "P4": 100.0}


def _decode_ubj_model(buf: bytes) -> dict:
    """Decode XGBoost UBJSON serialization buffer so Model JSON can be loaded across platforms."""
    pos = 0

    def read_len() -> int:
        nonlocal pos
        t = chr(buf[pos])
        pos += 1
        if t == "i":
            v = struct.unpack(">b", buf[pos : pos + 1])[0]
            pos += 1
            return v
        if t == "U":
            v = buf[pos]
            pos += 1
            return v
        if t == "I":
            v = struct.unpack(">h", buf[pos : pos + 2])[0]
            pos += 2
            return v
        if t == "l":
            v = struct.unpack(">i", buf[pos : pos + 4])[0]
            pos += 4
            return v
        if t == "L":
            v = struct.unpack(">q", buf[pos : pos + 8])[0]
            pos += 8
            return v
        raise ValueError(f"Unsupported UBJSON length marker {t!r}")

    def read_typed(dt: str) -> Any:
        nonlocal pos
        if dt == "i":
            v = struct.unpack(">b", buf[pos : pos + 1])[0]
            pos += 1
            return v
        if dt == "U":
            v = buf[pos]
            pos += 1
            return v
        if dt == "I":
            v = struct.unpack(">h", buf[pos : pos + 2])[0]
            pos += 2
            return v
        if dt == "l":
            v = struct.unpack(">i", buf[pos : pos + 4])[0]
            pos += 4
            return v
        if dt == "L":
            v = struct.unpack(">q", buf[pos : pos + 8])[0]
            pos += 8
            return v
        if dt == "d":
            v = struct.unpack(">f", buf[pos : pos + 4])[0]
            pos += 4
            return v
        if dt == "D":
            v = struct.unpack(">d", buf[pos : pos + 8])[0]
            pos += 8
            return v
        raise ValueError(f"Unsupported UBJSON typed marker {dt!r}")

    def read_val() -> Any:
        nonlocal pos
        t = chr(buf[pos])
        pos += 1
        if t == "Z":
            return None
        if t == "T":
            return True
        if t == "F":
            return False
        if t in ("i", "U", "I", "l", "L", "d", "D"):
            return read_typed(t)
        if t == "S":
            ln = read_len()
            s = buf[pos : pos + ln].decode("utf-8", "replace")
            pos += ln
            return s
        if t == "C":
            c = chr(buf[pos])
            pos += 1
            return c
        if t == "[":
            if chr(buf[pos]) == "#":
                pos += 1
                n = read_len()
                return [read_val() for _ in range(n)]
            if chr(buf[pos]) == "$":
                pos += 1
                dt = chr(buf[pos])
                pos += 2  # skip '#'
                n = read_len()
                return [read_typed(dt) for _ in range(n)]
            arr = []
            while chr(buf[pos]) != "]":
                arr.append(read_val())
            pos += 1
            return arr
        if t == "{":
            obj = {}
            while chr(buf[pos]) != "}":
                klen = read_len()
                k = buf[pos : pos + klen].decode("utf-8", "replace")
                pos += klen
                obj[k] = read_val()
            pos += 1
            return obj
        raise ValueError(f"Unsupported UBJSON marker {t!r}")

    return read_val()


def load_bundle_resilient(bundle_path: Path) -> Dict[str, Any]:
    """Load the pickled bundle, falling back to Model JSON extraction if Booster config fails."""
    try:
        return joblib.load(bundle_path)
    except xgb.core.XGBoostError:
        orig_setstate = xgb.Booster.__setstate__

        def _resilient_setstate(self: xgb.Booster, state: Dict[str, Any]) -> None:
            try:
                orig_setstate(self, state)
            except xgb.core.XGBoostError:
                decoded = _decode_ubj_model(bytes(state["handle"]))
                xgb.Booster.__init__(self)
                self.load_model(bytearray(json.dumps(decoded["Model"]).encode("utf-8")))

        xgb.Booster.__setstate__ = _resilient_setstate  # type: ignore[method-assign]
        try:
            return joblib.load(bundle_path)
        finally:
            xgb.Booster.__setstate__ = orig_setstate  # type: ignore[method-assign]


def _is_valid_num(val: Any) -> bool:
    return val is not None and not (isinstance(val, float) and np.isnan(val)) and val != MISSING_VALUE


def _safe_ratio(num: Any, den: Any) -> Optional[float]:
    if not (_is_valid_num(num) and _is_valid_num(den)) or float(den) == 0.0:
        return None
    return round(float(num) / float(den), 4)


class RiskPredictor:
    """Encapsulates preprocessing, XGBoost inference, and local feature explanations."""

    def __init__(self, bundle: Dict[str, Any]) -> None:
        self.model = bundle["model"]
        self.label_encoder = bundle["label_encoder"]
        self.state = bundle["state"]
        self.classes: List[str] = [str(c) for c in self.label_encoder.classes_]
        self.medians: Dict[str, float] = {
            str(k): float(v) for k, v in self.state["cleaning"]["medians"].items()
        }
        self.feature_columns: List[str] = list(self.state["feature_columns"])

    @classmethod
    def from_path(cls, bundle_path: Path) -> "RiskPredictor":
        return cls(load_bundle_resilient(bundle_path))

    def _prepare_row(self, raw: Dict[str, Any]) -> Dict[str, Any]:
        row = dict(raw)

        # Derive Total_TL and flags when omitted so counts remain coherent
        if not _is_valid_num(row.get("Total_TL")):
            active = row.get("Tot_Active_TL")
            closed = row.get("Tot_Closed_TL")
            secured = row.get("Secured_TL")
            unsecured = row.get("Unsecured_TL")
            if _is_valid_num(active) and _is_valid_num(closed):
                row["Total_TL"] = float(active) + float(closed)
            elif _is_valid_num(secured) and _is_valid_num(unsecured):
                row["Total_TL"] = float(secured) + float(unsecured)

        flag_map = {
            "CC_Flag": "CC_TL",
            "PL_Flag": "PL_TL",
            "HL_Flag": "Home_TL",
            "GL_Flag": "Gold_TL",
        }
        for flag_col, tl_col in flag_map.items():
            if not _is_valid_num(row.get(flag_col)) and _is_valid_num(row.get(tl_col)):
                row[flag_col] = 1.0 if float(row[tl_col]) > 0 else 0.0

        # Derive percentage features when omitted and underlying counts exist
        derived_pcts = {
            "pct_active_tl": _safe_ratio(row.get("Tot_Active_TL"), row.get("Total_TL")),
            "pct_closed_tl": _safe_ratio(row.get("Tot_Closed_TL"), row.get("Total_TL")),
            "pct_of_active_TLs_ever": _safe_ratio(row.get("Tot_Active_TL"), row.get("Total_TL")),
            "pct_tl_open_L6M": _safe_ratio(row.get("Total_TL_opened_L6M"), row.get("Total_TL")),
            "pct_tl_closed_L6M": _safe_ratio(row.get("Tot_TL_closed_L6M"), row.get("Total_TL")),
            "pct_tl_open_L12M": _safe_ratio(row.get("Total_TL_opened_L12M"), row.get("Total_TL")),
            "pct_tl_closed_L12M": _safe_ratio(row.get("Tot_TL_closed_L12M"), row.get("Total_TL")),
            "pct_opened_TLs_L6m_of_L12m": _safe_ratio(
                row.get("Total_TL_opened_L6M"), row.get("Total_TL_opened_L12M")
            ),
            "pct_PL_enq_L6m_of_L12m": _safe_ratio(row.get("PL_enq_L6m"), row.get("PL_enq_L12m")),
            "pct_CC_enq_L6m_of_L12m": _safe_ratio(row.get("CC_enq_L6m"), row.get("CC_enq_L12m")),
            "pct_PL_enq_L6m_of_ever": _safe_ratio(row.get("PL_enq_L6m"), row.get("PL_enq")),
            "pct_CC_enq_L6m_of_ever": _safe_ratio(row.get("CC_enq_L6m"), row.get("CC_enq")),
        }
        for col, val in derived_pcts.items():
            if not _is_valid_num(row.get(col)) and val is not None:
                row[col] = val

        # Ensure every expected median-tracked column exists so apply_cleaning fills None -> median
        for col in self.medians:
            if col not in row or row[col] is None:
                row[col] = np.nan

        return row

    def _compute_risk_score(self, probs: np.ndarray) -> float:
        score = sum(float(p) * RISK_WEIGHTS.get(cls, 50.0) for cls, p in zip(self.classes, probs))
        return round(score, 2)

    def _build_engineered_metrics(self, eng_df: pd.DataFrame) -> List[EngineeredMetric]:
        r = eng_df.iloc[0]
        med = self.medians

        def _med_ratio(num_k: str, den_k: str, scale: float = 1.0) -> Optional[float]:
            n, d = med.get(num_k), med.get(den_k)
            if n is None or not d:
                return None
            return round(float(n) / (float(d) * scale), 3)

        return [
            EngineeredMetric(
                name="Credit_Score",
                label="CIBIL Credit Score",
                value=round(float(r.get("Credit_Score", 0)), 1),
                benchmark=med.get("Credit_Score"),
            ),
            EngineeredMetric(
                name="NETMONTHLYINCOME",
                label="Net Monthly Income",
                value=round(float(r.get("NETMONTHLYINCOME", 0)), 0),
                benchmark=med.get("NETMONTHLYINCOME"),
                unit="₹",
            ),
            EngineeredMetric(
                name="delinq_rate",
                label="Delinquency Rate / Account",
                value=round(float(r.get("delinq_rate", 0)), 3),
                benchmark=_med_ratio("num_times_delinquent", "Total_TL"),
            ),
            EngineeredMetric(
                name="missed_pmnt_per_tl",
                label="Missed Payments / Account",
                value=round(float(r.get("missed_pmnt_per_tl", 0)), 3),
                benchmark=_med_ratio("Tot_Missed_Pmnt", "Total_TL"),
            ),
            EngineeredMetric(
                name="secured_ratio",
                label="Secured Credit Share",
                value=round(float(r.get("secured_ratio", 0)), 3),
                benchmark=_med_ratio("Secured_TL", "Total_TL"),
            ),
            EngineeredMetric(
                name="enq_recent_ratio",
                label="Recent Enquiry Ratio (6M/12M)",
                value=round(float(r.get("enq_recent_ratio", 0)), 3),
                benchmark=_med_ratio("enq_L6m", "enq_L12m"),
            ),
            EngineeredMetric(
                name="credit_history_to_age",
                label="Credit History / Age",
                value=round(float(r.get("credit_history_to_age", 0)), 3),
                benchmark=_med_ratio("Age_Oldest_TL", "AGE", scale=12.0),
            ),
            EngineeredMetric(
                name="job_stability",
                label="Employer Tenure / Age",
                value=round(float(r.get("job_stability", 0)), 3),
                benchmark=_med_ratio("Time_With_Curr_Empr", "AGE", scale=12.0),
            ),
        ]

    def predict_one(self, raw_payload: Dict[str, Any], top_k_drivers: int = 10) -> PredictionResponse:
        prepared = self._prepare_row(raw_payload)
        raw_df = pd.DataFrame([prepared])
        cleaned_df = apply_cleaning(raw_df, self.state["cleaning"])
        eng_df = engineer(cleaned_df)
        X = build_X(eng_df, self.state["num_cols"], self.state["cat_cols"], self.feature_columns)

        probs = self.model.predict_proba(X)[0]
        pred_idx = int(np.argmax(probs))
        pred_tier = self.classes[pred_idx]

        # Local feature attributions for the predicted class via XGBoost TreeSHAP
        contribs = self.model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        tier_contribs = contribs[0, pred_idx, :-1]  # exclude bias term
        feat_vals = X.iloc[0].values

        ranked_idx = np.argsort(np.abs(tier_contribs))[::-1][:top_k_drivers]
        top_drivers = [
            DriverImpact(
                feature=self.feature_columns[i],
                label=FEATURE_LABELS.get(self.feature_columns[i], self.feature_columns[i]),
                value=round(float(feat_vals[i]), 4),
                contribution=round(float(tier_contribs[i]), 4),
                direction=(
                    "increases_tier_likelihood"
                    if float(tier_contribs[i]) >= 0
                    else "decreases_tier_likelihood"
                ),
            )
            for i in ranked_idx
        ]

        prob_map = {cls: round(float(p), 4) for cls, p in zip(self.classes, probs)}
        return PredictionResponse(
            predicted_tier=pred_tier,
            confidence=round(float(probs[pred_idx]), 4),
            risk_score=self._compute_risk_score(probs),
            probabilities=prob_map,
            guidance=TIER_INFO[pred_tier],
            engineered_metrics=self._build_engineered_metrics(eng_df),
            top_drivers=top_drivers,
        )

    def predict_batch(self, df: pd.DataFrame) -> BatchPredictionResponse:
        prepared_rows = [self._prepare_row(rec) for rec in df.to_dict(orient="records")]
        batch_df = pd.DataFrame(prepared_rows)
        X = preprocess_new(batch_df, self.state)
        probs_matrix = self.model.predict_proba(X)

        rows: List[BatchPredictionRow] = []
        tier_counts = {cls: 0 for cls in self.classes}
        for idx, probs in enumerate(probs_matrix):
            pred_idx = int(np.argmax(probs))
            pred_tier = self.classes[pred_idx]
            tier_counts[pred_tier] += 1
            guide = TIER_INFO[pred_tier]
            prospect_id = batch_df.iloc[idx].get("PROSPECTID", idx + 1)
            if pd.isna(prospect_id):
                prospect_id = idx + 1
            elif isinstance(prospect_id, (np.integer, np.floating)):
                prospect_id = int(prospect_id) if float(prospect_id).is_integer() else float(prospect_id)
            rows.append(
                BatchPredictionRow(
                    row_index=idx,
                    prospect_id=prospect_id,
                    predicted_tier=pred_tier,
                    short_label=guide.short_label,
                    decision=guide.decision,
                    risk_score=self._compute_risk_score(probs),
                    confidence=round(float(probs[pred_idx]), 4),
                    probabilities={cls: round(float(p), 4) for cls, p in zip(self.classes, probs)},
                )
            )

        return BatchPredictionResponse(
            total_records=len(rows),
            tier_counts=tier_counts,
            predictions=rows,
        )
