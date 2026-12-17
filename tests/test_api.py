import io
from fastapi.testclient import TestClient

from app.backend.main import app


def test_health_and_metadata():
    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["feature_count"] == 75
        assert body["classes"] == ["P1", "P2", "P3", "P4"]

        meta = client.get("/metadata")
        assert meta.status_code == 200
        meta_body = meta.json()
        assert "P3" in meta_body["tier_info"]
        assert len(meta_body["tier_info"]["P3"]["recommended_steps"]) >= 3


def test_predict_tiers_and_partial_payload():
    with TestClient(app) as client:
        # P1 Prime profile
        r1 = client.post(
            "/predict",
            json={
                "AGE": 36,
                "GENDER": "M",
                "MARITALSTATUS": "Married",
                "EDUCATION": "GRADUATE",
                "NETMONTHLYINCOME": 85000,
                "Time_With_Curr_Empr": 120,
                "Credit_Score": 785,
                "Total_TL": 3,
                "Tot_Active_TL": 2,
                "Tot_Closed_TL": 1,
                "Secured_TL": 2,
                "Unsecured_TL": 1,
                "Home_TL": 1,
                "HL_Flag": 1,
                "Age_Oldest_TL": 96,
                "Tot_Missed_Pmnt": 0,
                "num_times_delinquent": 0,
                "enq_L3m": 0,
                "enq_L6m": 0,
                "enq_L12m": 1,
                "last_prod_enq2": "HL",
                "first_prod_enq2": "CC",
            },
        )
        assert r1.status_code == 200
        assert r1.json()["predicted_tier"] == "P1"
        assert len(r1.json()["top_drivers"]) == 10

        # P3 Elevated Risk profile
        r3 = client.post(
            "/predict",
            json={
                "AGE": 27,
                "GENDER": "M",
                "MARITALSTATUS": "Single",
                "EDUCATION": "12TH",
                "NETMONTHLYINCOME": 22000,
                "Time_With_Curr_Empr": 18,
                "Credit_Score": 660,
                "Total_TL": 4,
                "Tot_Active_TL": 3,
                "Tot_Closed_TL": 1,
                "Secured_TL": 1,
                "Unsecured_TL": 3,
                "num_times_delinquent": 1,
                "Tot_Missed_Pmnt": 1,
                "enq_L3m": 3,
                "enq_L6m": 4,
                "enq_L12m": 5,
                "tot_enq": 6,
                "last_prod_enq2": "ConsumerLoan",
                "first_prod_enq2": "others",
            },
        )
        assert r3.status_code == 200
        assert r3.json()["predicted_tier"] == "P3"
        assert r3.json()["guidance"]["decision"] == "Requires Manual Underwriting Review"

        # P4 High Risk profile with -99999 placeholder for missing recent payment
        r4 = client.post(
            "/predict",
            json={
                "AGE": 25,
                "NETMONTHLYINCOME": 15000,
                "Credit_Score": 540,
                "Total_TL": 6,
                "Secured_TL": 0,
                "Unsecured_TL": 6,
                "num_times_delinquent": 5,
                "num_times_60p_dpd": 3,
                "Tot_Missed_Pmnt": 6,
                "max_recent_level_of_deliq": 90,
                "recent_level_of_deliq": 90,
                "num_dbt": 2,
                "num_lss": 1,
                "enq_L3m": 5,
                "enq_L6m": 7,
                "enq_L12m": 10,
                "time_since_recent_payment": -99999,
                "last_prod_enq2": "PL",
            },
        )
        assert r4.status_code == 200
        assert r4.json()["predicted_tier"] == "P4"


def test_validation_error_and_batch_csv():
    with TestClient(app) as client:
        bad = client.post("/predict", json={"AGE": 15})
        assert bad.status_code == 422

        csv_bytes = (
            "PROSPECTID,AGE,NETMONTHLYINCOME,Credit_Score,EDUCATION,MARITALSTATUS,GENDER,last_prod_enq2,first_prod_enq2\n"
            "101,36,85000,785,GRADUATE,Married,M,HL,CC\n"
            "102,25,15000,540,SSC,Single,M,PL,PL\n"
        ).encode("utf-8")
        batch_res = client.post(
            "/predict/batch",
            files={"file": ("applicants.csv", io.BytesIO(csv_bytes), "text/csv")},
        )
        assert batch_res.status_code == 200
        batch_body = batch_res.json()
        assert batch_body["total_records"] == 2
        assert len(batch_body["predictions"]) == 2
