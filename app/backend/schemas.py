from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


EducationLevel = Literal[
    "SSC",
    "12TH",
    "UNDER GRADUATE",
    "GRADUATE",
    "POST-GRADUATE",
    "PROFESSIONAL",
    "OTHERS",
]
MaritalStatus = Literal["Married", "Single", "Unknown"]
GenderType = Literal["M", "F", "Unknown"]
ProductEnqType = Literal["AL", "CC", "ConsumerLoan", "HL", "PL", "others", "Unknown"]


class ApplicantInput(BaseModel):
    """Raw credit bureau and demographic input for a single applicant."""

    model_config = ConfigDict(extra="allow")

    PROSPECTID: Optional[int] = Field(default=1, description="Optional applicant ID")

    # Demographics & Income
    AGE: float = Field(default=32, ge=18, le=100, description="Applicant age in years")
    GENDER: GenderType = Field(default="M")
    MARITALSTATUS: MaritalStatus = Field(default="Married")
    EDUCATION: EducationLevel = Field(default="GRADUATE")
    NETMONTHLYINCOME: float = Field(default=23000, ge=0, description="Net monthly income in INR")
    Time_With_Curr_Empr: Optional[float] = Field(default=93, ge=-99999, description="Tenure with current employer (months)")

    # Credit Score & Trade Line Portfolio
    Credit_Score: Optional[float] = Field(default=680, ge=-99999, le=900, description="CIBIL credit score (300-900, or -99999 if unavailable)")
    Total_TL: Optional[float] = Field(default=None, ge=-99999)
    Tot_Active_TL: Optional[float] = Field(default=1, ge=-99999)
    Tot_Closed_TL: Optional[float] = Field(default=1, ge=-99999)
    Total_TL_opened_L6M: Optional[float] = Field(default=0, ge=-99999)
    Tot_TL_closed_L6M: Optional[float] = Field(default=0, ge=-99999)
    Total_TL_opened_L12M: Optional[float] = Field(default=1, ge=-99999)
    Tot_TL_closed_L12M: Optional[float] = Field(default=0, ge=-99999)

    # Product Mix & Flags
    Auto_TL: Optional[float] = Field(default=0, ge=-99999)
    CC_TL: Optional[float] = Field(default=0, ge=-99999)
    Consumer_TL: Optional[float] = Field(default=0, ge=-99999)
    Gold_TL: Optional[float] = Field(default=0, ge=-99999)
    Home_TL: Optional[float] = Field(default=0, ge=-99999)
    PL_TL: Optional[float] = Field(default=0, ge=-99999)
    Other_TL: Optional[float] = Field(default=0, ge=-99999)
    Secured_TL: Optional[float] = Field(default=1, ge=-99999)
    Unsecured_TL: Optional[float] = Field(default=1, ge=-99999)
    CC_Flag: Optional[float] = Field(default=None, ge=-99999, le=1)
    PL_Flag: Optional[float] = Field(default=None, ge=-99999, le=1)
    HL_Flag: Optional[float] = Field(default=None, ge=-99999, le=1)
    GL_Flag: Optional[float] = Field(default=None, ge=-99999, le=1)

    # Trade Line Ages & Payment Recency
    Age_Oldest_TL: Optional[float] = Field(default=33, ge=-99999)
    Age_Newest_TL: Optional[float] = Field(default=8, ge=-99999)
    time_since_recent_payment: Optional[float] = Field(default=74, ge=-99999)

    # Repayment & Delinquency History
    Tot_Missed_Pmnt: Optional[float] = Field(default=0, ge=-99999)
    num_times_delinquent: Optional[float] = Field(default=0, ge=-99999)
    max_recent_level_of_deliq: Optional[float] = Field(default=0, ge=-99999)
    recent_level_of_deliq: Optional[float] = Field(default=0, ge=-99999)
    num_deliq_6mts: Optional[float] = Field(default=0, ge=-99999)
    num_deliq_12mts: Optional[float] = Field(default=0, ge=-99999)
    num_deliq_6_12mts: Optional[float] = Field(default=0, ge=-99999)
    num_times_30p_dpd: Optional[float] = Field(default=0, ge=-99999)
    num_times_60p_dpd: Optional[float] = Field(default=0, ge=-99999)

    # Asset Classification Counts
    num_std: Optional[float] = Field(default=0, ge=-99999)
    num_std_6mts: Optional[float] = Field(default=0, ge=-99999)
    num_std_12mts: Optional[float] = Field(default=0, ge=-99999)
    num_sub: Optional[float] = Field(default=0, ge=-99999)
    num_sub_6mts: Optional[float] = Field(default=0, ge=-99999)
    num_sub_12mts: Optional[float] = Field(default=0, ge=-99999)
    num_dbt: Optional[float] = Field(default=0, ge=-99999)
    num_dbt_6mts: Optional[float] = Field(default=0, ge=-99999)
    num_dbt_12mts: Optional[float] = Field(default=0, ge=-99999)
    num_lss: Optional[float] = Field(default=0, ge=-99999)
    num_lss_6mts: Optional[float] = Field(default=0, ge=-99999)
    num_lss_12mts: Optional[float] = Field(default=0, ge=-99999)

    # Credit Enquiries
    tot_enq: Optional[float] = Field(default=3, ge=-99999)
    enq_L12m: Optional[float] = Field(default=2, ge=-99999)
    enq_L6m: Optional[float] = Field(default=1, ge=-99999)
    enq_L3m: Optional[float] = Field(default=1, ge=-99999)
    CC_enq: Optional[float] = Field(default=0, ge=-99999)
    CC_enq_L6m: Optional[float] = Field(default=0, ge=-99999)
    CC_enq_L12m: Optional[float] = Field(default=0, ge=-99999)
    PL_enq: Optional[float] = Field(default=0, ge=-99999)
    PL_enq_L6m: Optional[float] = Field(default=0, ge=-99999)
    PL_enq_L12m: Optional[float] = Field(default=0, ge=-99999)
    time_since_recent_enq: Optional[float] = Field(default=75, ge=-99999)
    last_prod_enq2: ProductEnqType = Field(default="others")
    first_prod_enq2: ProductEnqType = Field(default="others")

    # Optional Ratio Overrides (derived automatically if omitted)
    pct_tl_open_L6M: Optional[float] = Field(default=None, ge=-99999)
    pct_tl_closed_L6M: Optional[float] = Field(default=None, ge=-99999)
    pct_active_tl: Optional[float] = Field(default=None, ge=-99999)
    pct_closed_tl: Optional[float] = Field(default=None, ge=-99999)
    pct_tl_open_L12M: Optional[float] = Field(default=None, ge=-99999)
    pct_tl_closed_L12M: Optional[float] = Field(default=None, ge=-99999)
    pct_of_active_TLs_ever: Optional[float] = Field(default=None, ge=-99999)
    pct_opened_TLs_L6m_of_L12m: Optional[float] = Field(default=None, ge=-99999)
    pct_currentBal_all_TL: Optional[float] = Field(default=None, ge=-99999)
    pct_PL_enq_L6m_of_L12m: Optional[float] = Field(default=None, ge=-99999)
    pct_CC_enq_L6m_of_L12m: Optional[float] = Field(default=None, ge=-99999)
    pct_PL_enq_L6m_of_ever: Optional[float] = Field(default=None, ge=-99999)
    pct_CC_enq_L6m_of_ever: Optional[float] = Field(default=None, ge=-99999)


class DriverImpact(BaseModel):
    feature: str
    label: str
    value: float
    contribution: float
    direction: Literal["increases_tier_likelihood", "decreases_tier_likelihood"]


class EngineeredMetric(BaseModel):
    name: str
    label: str
    value: float
    benchmark: Optional[float] = None
    unit: str = ""


class TierGuidance(BaseModel):
    tier: str
    short_label: str
    label: str
    decision: str
    color: str
    summary: str
    recommended_steps: List[str]


class PredictionResponse(BaseModel):
    predicted_tier: str
    confidence: float
    risk_score: float
    probabilities: Dict[str, float]
    guidance: TierGuidance
    engineered_metrics: List[EngineeredMetric]
    top_drivers: List[DriverImpact]


class BatchPredictionRow(BaseModel):
    row_index: int
    prospect_id: Any
    predicted_tier: str
    short_label: str
    decision: str
    risk_score: float
    confidence: float
    probabilities: Dict[str, float]


class BatchPredictionResponse(BaseModel):
    total_records: int
    tier_counts: Dict[str, int]
    predictions: List[BatchPredictionRow]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    feature_count: int
    classes: List[str]


class MetadataResponse(BaseModel):
    classes: List[str]
    tier_info: Dict[str, TierGuidance]
    categorical_options: Dict[str, List[str]]
    medians: Dict[str, float]
    feature_count: int
