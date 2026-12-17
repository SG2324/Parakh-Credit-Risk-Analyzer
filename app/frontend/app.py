import os
from typing import Any, Dict, List, Optional

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from app.frontend.presets import APPLICANT_PRESETS
except (ImportError, ModuleNotFoundError):
    from presets import APPLICANT_PRESETS

API_URL = os.getenv("PARAKH_API_URL", "http://127.0.0.1:8000").rstrip("/")

TIER_DISPLAY = {
    "P1": {"name": "Low Risk", "color": "#2e7d5b", "hint": "Strong profile · Priority approval"},
    "P2": {"name": "Moderate Risk", "color": "#d97706", "hint": "Standard profile · Normal approval"},
    "P3": {"name": "Elevated Risk", "color": "#ea580c", "hint": "Borderline · Manual review needed"},
    "P4": {"name": "High Risk", "color": "#c23b2b", "hint": "High default risk · Likely decline"},
}

EDU_LABELS = {
    "SSC": "10th Pass (SSC)",
    "12TH": "12th Pass",
    "UNDER GRADUATE": "Undergraduate (Pursuing)",
    "GRADUATE": "Graduate / Bachelor's",
    "POST-GRADUATE": "Post-Graduate / Master's",
    "PROFESSIONAL": "Professional Degree (CA, B.Tech, etc.)",
    "OTHERS": "Other",
}

GENDER_LABELS = {"M": "Male", "F": "Female", "Unknown": "Prefer not to say"}
MARITAL_LABELS = {"Married": "Married", "Single": "Single", "Unknown": "Other / Not specified"}
PRODUCT_LABELS = {
    "PL": "Personal Loan",
    "CC": "Credit Card",
    "ConsumerLoan": "Consumer / EMI Loan",
    "HL": "Home Loan",
    "AL": "Auto / Vehicle Loan",
    "others": "Other Loan",
    "Unknown": "Not Sure / None",
}

st.set_page_config(
    page_title="पrakh · Credit Risk Analyzer",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Fraunces:wght@700;800&family=Noto+Sans+Devanagari:wght@700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        color: #1c1410;
    }
    .stApp {
        background: #f8f1e5;
    }
    /* High-contrast Warm Sand Sidebar */
    section[data-testid="stSidebar"] {
        background: #ebdcc8;
        border-right: 2px solid #bfa88c;
    }
    section[data-testid="stSidebar"] * {
        color: #1c1410;
    }
    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        padding: 0.35rem 0 0.25rem;
    }
    .sidebar-icon-box {
        width: 42px;
        height: 42px;
        border-radius: 11px;
        background: #b5451b;
        color: #fffaf2 !important;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.35rem;
        box-shadow: 0 3px 10px rgba(181, 69, 27, 0.28);
        flex-shrink: 0;
    }
    .sidebar-brand-name {
        font-family: 'Fraunces', serif;
        font-size: 1.55rem;
        font-weight: 800;
        color: #1c1410 !important;
        line-height: 1.05;
    }
    .sidebar-brand-tag {
        font-size: 0.76rem;
        font-weight: 600;
        color: #5a4638 !important;
        letter-spacing: 0.03em;
    }

    /* Top Brand Header Card */
    .brand-header-card {
        background: linear-gradient(135deg, #fffaf2 0%, #f3e6d3 100%);
        border: 2px solid #b89f82;
        border-left: 7px solid #b5451b;
        border-radius: 16px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 16px rgba(44, 34, 30, 0.07);
    }
    .parakh-wordmark {
        font-family: 'Fraunces', serif;
        font-size: 2.35rem;
        font-weight: 800;
        color: #1c1410;
        line-height: 1.15;
        margin: 0 0 0.45rem;
        letter-spacing: -0.01em;
    }
    .parakh-hindi {
        font-family: 'Noto Sans Devanagari', sans-serif;
        color: #b5451b;
        font-weight: 800;
        font-size: 2.55rem;
        margin-right: 1px;
    }
    .parakh-subtitle-role {
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.15rem;
        font-weight: 700;
        color: #3d2c22;
    }
    .brand-desc {
        color: #2f221a;
        font-size: 0.95rem;
        line-height: 1.55;
        margin: 0;
        max-width: 920px;
    }

    h1, h2, h3, h4 {
        color: #1c1410 !important;
    }
    .section-note {
        color: #4f3e33;
        font-size: 0.86rem;
        margin-top: -0.35rem;
        margin-bottom: 0.75rem;
        font-weight: 500;
    }

    /* Stronger card & container outlines */
    [data-testid="stVerticalBlockBorderWrapper"],
    [data-testid="stExpander"],
    [data-testid="stForm"] {
        border-color: #bfa88c !important;
        border-width: 1.5px !important;
        background-color: #fffdf9;
        border-radius: 14px !important;
    }
    .verdict-box {
        background: #fffdf9;
        border: 1.5px solid #bfa88c;
        border-radius: 14px;
        padding: 1.25rem 1.35rem;
        height: 100%;
        box-shadow: 0 3px 12px rgba(44, 34, 30, 0.06);
    }
    .tier-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        border: 1px solid currentColor;
    }
    .verdict-heading {
        font-family: 'Fraunces', serif;
        font-size: 1.85rem;
        font-weight: 800;
        margin: 0.45rem 0 0.25rem;
        line-height: 1.15;
    }
    .verdict-decision {
        font-weight: 700;
        font-size: 0.98rem;
        color: #1c1410;
        margin-bottom: 0.4rem;
    }
    .verdict-desc {
        color: #3d2e24;
        font-size: 0.9rem;
        line-height: 1.45;
    }
    .next-step {
        background: #f9f1e4;
        border: 1px solid #d5c2aa;
        border-left: 5px solid #b5451b;
        border-radius: 8px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 0.5rem;
        font-size: 0.92rem;
        color: #1c1410;
    }
    div[data-testid="stMetric"] {
        background: #fffdf9;
        border: 1.5px solid #bfa88c;
        border-radius: 12px;
        padding: 0.75rem 0.9rem;
        box-shadow: 0 2px 6px rgba(44, 34, 30, 0.04);
    }
    div[data-testid="stMetricLabel"] p {
        color: #3d2e24 !important;
        font-weight: 600 !important;
    }
    div[data-testid="stMetricValue"] {
        color: #1c1410 !important;
    }
    button[kind="primary"] {
        background-color: #b5451b !important;
        border-color: #963612 !important;
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    button[kind="primary"]:hover {
        background-color: #963612 !important;
        border-color: #7a2b0d !important;
    }
    .footer-note {
        color: #5a4638;
        font-size: 0.8rem;
        text-align: center;
        padding: 1.5rem 0 0.5rem;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(ttl=20, show_spinner=False)
def get_health() -> Dict[str, Any]:
    try:
        r = httpx.get(f"{API_URL}/health", timeout=6)
        r.raise_for_status()
        return r.json()
    except Exception:
        return {"status": "offline", "model_loaded": False}


def call_predict(payload_data: Dict[str, Any]) -> Dict[str, Any]:
    r = httpx.post(f"{API_URL}/predict", json=payload_data, timeout=20)
    r.raise_for_status()
    return r.json()


def safe_index(options: List[str], value: Any, default_idx: int = 0) -> int:
    try:
        return options.index(value)
    except ValueError:
        return default_idx


def format_inr(amount: float) -> str:
    return f"₹{amount:,.0f}"


def render_risk_gauge(risk_score: float, color: str) -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            number={"suffix": " / 100", "font": {"size": 25, "color": "#2c221e"}},
            title={"text": "Risk Score (Lower is Safer)", "font": {"size": 13, "color": "#6b5e52"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#a89888"},
                "bar": {"color": color, "thickness": 0.3},
                "bgcolor": "#fbf7f0",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 25], "color": "rgba(46, 125, 91, 0.14)"},
                    {"range": [25, 50], "color": "rgba(217, 119, 6, 0.14)"},
                    {"range": [50, 75], "color": "rgba(234, 88, 12, 0.16)"},
                    {"range": [75, 100], "color": "rgba(194, 59, 43, 0.16)"},
                ],
                "threshold": {"line": {"color": "#2c221e", "width": 2.5}, "thickness": 0.75, "value": risk_score},
            },
        )
    )
    fig.update_layout(height=225, margin=dict(l=20, r=20, t=40, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def render_probability_chart(probabilities: Dict[str, float]) -> go.Figure:
    order = ["P1", "P2", "P3", "P4"]
    labels = [TIER_DISPLAY[t]["name"] for t in order]
    colors = [TIER_DISPLAY[t]["color"] for t in order]
    vals = [probabilities.get(t, 0.0) * 100 for t in order]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker=dict(color=colors, cornerradius=6),
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        height=225,
        margin=dict(l=10, r=45, t=10, b=15),
        xaxis=dict(range=[0, 108], title="Likelihood (%)", ticksuffix="%", gridcolor="#f3ebe0"),
        yaxis=dict(autorange="reversed", title=""),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        showlegend=False,
    )
    return fig


def render_drivers_chart(drivers: List[Dict[str, Any]], pred_tier: str) -> go.Figure:
    top = list(reversed(drivers[:8]))
    labels = [f"{d['label']} ({d['value']:g})" for d in top]
    contribs = [d["contribution"] for d in top]
    # Highlight whether factor pushes toward higher risk or lower risk
    colors = [
        "#c23b2b" if (c > 0 and pred_tier in ("P3", "P4")) or (c < 0 and pred_tier in ("P1", "P2")) else "#2e7d5b"
        for c in contribs
    ]
    fig = go.Figure(
        go.Bar(
            x=contribs,
            y=labels,
            orientation="h",
            marker=dict(color=colors, cornerradius=5),
            text=[f"{c:+.2f}" for c in contribs],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig.update_layout(
        height=310,
        margin=dict(l=10, r=50, t=15, b=15),
        xaxis=dict(title="Strength of Influence", zeroline=True, zerolinecolor="#a89888", gridcolor="#f3ebe0"),
        yaxis=dict(title=""),
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        showlegend=False,
    )
    return fig


def render_portfolio_mix_chart(applicant_payload: Dict[str, Any]) -> go.Figure:
    products = {
        "Home Loan": float(applicant_payload.get("Home_TL") or 0),
        "Auto Loan": float(applicant_payload.get("Auto_TL") or 0),
        "Gold Loan": float(applicant_payload.get("Gold_TL") or 0),
        "Personal Loan": float(applicant_payload.get("PL_TL") or 0),
        "Credit Card": float(applicant_payload.get("CC_TL") or 0),
        "Consumer Loan": float(applicant_payload.get("Consumer_TL") or 0),
        "Other": float(applicant_payload.get("Other_TL") or 0),
    }
    active = {k: v for k, v in products.items() if v > 0}
    if not active:
        active = {"No Loans Reported": 1}
        colors = ["#d6cbbd"]
    else:
        colors = ["#2e7d5b", "#d97706", "#c85a32", "#c23b2b", "#8c6d53", "#b45309", "#78716c"]
    fig = go.Figure(
        go.Pie(
            labels=list(active.keys()),
            values=list(active.values()),
            hole=0.52,
            marker=dict(colors=colors[: len(active)]),
            textinfo="label+value",
        )
    )
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=15, b=10), showlegend=False, paper_bgcolor="#ffffff")
    return fig


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
          <div class="sidebar-icon-box">⚖️</div>
          <div>
            <div class="sidebar-brand-name"><span style="font-family:'Noto Sans Devanagari',sans-serif; color:#b5451b;">प</span>rakh</div>
            <div class="sidebar-brand-tag">Credit Risk Analyzer</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    health = get_health()
    if health.get("model_loaded"):
        st.success("Model & API ready")
    else:
        st.error("API offline — start FastAPI on port 8000")

    st.divider()
    mode = st.radio("🧭 Choose Mode", ["Single Applicant Check", "Bulk CSV Upload"], index=0)

    if mode == "Single Applicant Check":
        st.divider()
        preset_name = st.selectbox(
            "📋 Try a Sample Profile",
            list(APPLICANT_PRESETS.keys()),
            help="Pick an example borrower to pre-fill the form, or choose 'Custom Profile' to enter your own details.",
        )

        if "active_preset" not in st.session_state:
            st.session_state.active_preset = preset_name
            st.session_state.payload = dict(APPLICANT_PRESETS[preset_name]["payload"])
        elif st.session_state.active_preset != preset_name:
            st.session_state.active_preset = preset_name
            st.session_state.payload = dict(APPLICANT_PRESETS[preset_name]["payload"])
            st.session_state.pop("last_result", None)

        st.caption(APPLICANT_PRESETS[preset_name]["description"])

        st.divider()
        st.markdown("**📊 Risk Level Guide**")
        for code in ("P1", "P2", "P3", "P4"):
            info = TIER_DISPLAY[code]
            st.markdown(f"- **{info['name']}**: {info['hint']}")

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="brand-header-card">
      <div class="parakh-wordmark">
        <span class="parakh-hindi">प</span>rakh
        <span class="parakh-subtitle-role">— AI-Powered Credit Risk Analyzer</span>
      </div>
      <p class="brand-desc">
        Built on an XGBoost model trained on <b>50,000+ Indian user credit records</b> from leading banks and bureaus.
        Enter an applicant's income, loan portfolio, repayment track record, and enquiry history below to evaluate
        creditworthiness, understand key risk drivers, and get clear underwriting next steps.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Mode 1: Single Applicant ───────────────────────────────────────────────────
if mode == "Single Applicant Check":
    payload: Dict[str, Any] = st.session_state.payload

    with st.expander("Applicant Details Form", expanded=("last_result" not in st.session_state)):
        with st.form("applicant_form"):
            st.markdown("#### 1. Personal & Income Details")
            st.markdown('<div class="section-note">Basic information about the applicant\'s age, education, and monthly earnings.</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                payload["AGE"] = st.number_input(
                    "Age (Years)", 18, 100, int(payload.get("AGE", 32)),
                    help="Applicant's current age in years (must be 18 or older).",
                )
                payload["GENDER"] = st.selectbox(
                    "Gender", list(GENDER_LABELS.keys()),
                    index=safe_index(list(GENDER_LABELS.keys()), payload.get("GENDER", "M")),
                    format_func=lambda x: GENDER_LABELS[x],
                    help="Applicant's gender as recorded on KYC documents.",
                )
            with c2:
                payload["NETMONTHLYINCOME"] = st.number_input(
                    "Monthly Take-Home Income (₹)", 0.0, 10000000.0, float(payload.get("NETMONTHLYINCOME", 23000)), step=1000.0,
                    help="Net salary or monthly business income after deductions, in Indian Rupees.",
                )
                payload["MARITALSTATUS"] = st.selectbox(
                    "Marital Status", list(MARITAL_LABELS.keys()),
                    index=safe_index(list(MARITAL_LABELS.keys()), payload.get("MARITALSTATUS", "Married")),
                    format_func=lambda x: MARITAL_LABELS[x],
                    help="Current marital status of the applicant.",
                )
            with c3:
                payload["Time_With_Curr_Empr"] = st.number_input(
                    "Current Job Tenure (Months)", 0.0, 600.0, float(payload.get("Time_With_Curr_Empr", 93)), step=1.0,
                    help="How many months the applicant has worked at their current job or business.",
                )
                payload["EDUCATION"] = st.selectbox(
                    "Highest Education", list(EDU_LABELS.keys()),
                    index=safe_index(list(EDU_LABELS.keys()), payload.get("EDUCATION", "GRADUATE"), 3),
                    format_func=lambda x: EDU_LABELS[x],
                    help="Highest completed educational qualification.",
                )

            st.divider()
            st.markdown("#### 2. Credit Score & Loan Summary")
            st.markdown('<div class="section-note">Overview of existing loans, credit cards, and credit history length from CIBIL/bureau report.</div>', unsafe_allow_html=True)
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                payload["Credit_Score"] = st.number_input(
                    "CIBIL Credit Score", 300, 900, int(payload.get("Credit_Score", 680)),
                    help="3-digit credit score between 300 and 900 (higher means better credit history).",
                )
                payload["Age_Oldest_TL"] = st.number_input(
                    "Oldest Account Age (Months)", 0, 600, int(payload.get("Age_Oldest_TL", 33)),
                    help="Age in months of the applicant's very first loan or credit card.",
                )
            with c2:
                payload["Total_TL"] = st.number_input(
                    "Total Loans & Cards Ever Held", 0, 100, int(payload.get("Total_TL", 2)),
                    help="Total number of loan accounts and credit cards (both active and closed).",
                )
                payload["Tot_Active_TL"] = st.number_input(
                    "Currently Active Loans / Cards", 0, 100, int(payload.get("Tot_Active_TL", 1)),
                    help="Number of loans or credit cards that are currently open.",
                )
            with c3:
                payload["Secured_TL"] = st.number_input(
                    "Secured Loans (Home / Auto / Gold)", 0, 100, int(payload.get("Secured_TL", 1)),
                    help="Loans backed by collateral like a house, car, or gold.",
                )
                payload["Unsecured_TL"] = st.number_input(
                    "Unsecured Loans / Credit Cards", 0, 100, int(payload.get("Unsecured_TL", 1)),
                    help="Personal loans, consumer loans, or credit cards with no collateral.",
                )
            with c4:
                payload["Tot_Closed_TL"] = st.number_input(
                    "Closed Loans / Cards", 0, 100, int(payload.get("Tot_Closed_TL", 1)),
                    help="Number of past loans or cards that have been fully paid off and closed.",
                )
                payload["Total_TL_opened_L6M"] = st.number_input(
                    "New Accounts in Last 6 Months", 0, 100, int(payload.get("Total_TL_opened_L6M", 0)),
                    help="How many new loans or credit cards were opened in the past 6 months.",
                )

            st.divider()
            st.markdown("#### 3. Repayment Track Record & Recent Applications")
            st.markdown('<div class="section-note">Information about missed/late EMIs and how often the applicant recently applied for credit.</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns(3)
            with c1:
                payload["Tot_Missed_Pmnt"] = st.number_input(
                    "Total Missed Payments", 0, 100, int(payload.get("Tot_Missed_Pmnt", 0)),
                    help="Total number of EMI or credit card bills missed across all accounts.",
                )
                payload["num_times_delinquent"] = st.number_input(
                    "Total Late Payment Events", 0, 100, int(payload.get("num_times_delinquent", 0)),
                    help="How many times an account was marked overdue/delinquent in the credit report.",
                )
            with c2:
                payload["num_times_60p_dpd"] = st.number_input(
                    "Severe Delays (60+ Days Late)", 0, 100, int(payload.get("num_times_60p_dpd", 0)),
                    help="Number of times a payment was overdue by more than 60 days.",
                )
                payload["max_recent_level_of_deliq"] = st.number_input(
                    "Longest Recent Delay (Days)", 0, 365, int(payload.get("max_recent_level_of_deliq", 0)),
                    help="Maximum number of days past due in recent billing cycles (0 if always on time).",
                )
            with c3:
                payload["enq_L3m"] = st.number_input(
                    "Loan Applications (Last 3 Months)", 0, 500, int(payload.get("enq_L3m", 1)),
                    help="Number of hard credit checks from banks/lenders in the last 3 months.",
                )
                payload["last_prod_enq2"] = st.selectbox(
                    "Most Recent Loan Applied For", list(PRODUCT_LABELS.keys()),
                    index=safe_index(list(PRODUCT_LABELS.keys()), payload.get("last_prod_enq2", "others"), 5),
                    format_func=lambda x: PRODUCT_LABELS[x],
                    help="Type of loan or card the applicant most recently enquired about.",
                )

            with st.expander("Optional: Detailed Loan Types & Bureau History (pre-filled with typical values)"):
                st.caption("You only need to change these if you are entering a full CIBIL report.")
                d1, d2, d3, d4 = st.columns(4)
                with d1:
                    payload["Home_TL"] = st.number_input("Home Loans", 0, 100, int(payload.get("Home_TL", 0)), help="Number of home loan accounts.")
                    payload["Auto_TL"] = st.number_input("Auto Loans", 0, 100, int(payload.get("Auto_TL", 0)), help="Number of car/two-wheeler loans.")
                    payload["Gold_TL"] = st.number_input("Gold Loans", 0, 100, int(payload.get("Gold_TL", 0)), help="Number of gold-backed loans.")
                with d2:
                    payload["PL_TL"] = st.number_input("Personal Loans", 0, 100, int(payload.get("PL_TL", 0)), help="Number of personal loan accounts.")
                    payload["CC_TL"] = st.number_input("Credit Cards", 0, 100, int(payload.get("CC_TL", 0)), help="Number of credit card accounts.")
                    payload["Consumer_TL"] = st.number_input("Consumer EMI Loans", 0, 100, int(payload.get("Consumer_TL", 0)), help="Appliance/mobile EMI loans.")
                with d3:
                    payload["tot_enq"] = st.number_input("All-Time Credit Checks", 0, 500, int(payload.get("tot_enq", 3)), help="Total credit enquiries on record.")
                    payload["enq_L6m"] = st.number_input("Credit Checks (Last 6M)", 0, 500, int(payload.get("enq_L6m", 1)), help="Hard enquiries in the last 6 months.")
                    payload["enq_L12m"] = st.number_input("Credit Checks (Last 12M)", 0, 500, int(payload.get("enq_L12m", 2)), help="Hard enquiries in the last 12 months.")
                with d4:
                    payload["Total_TL_opened_L12M"] = st.number_input("Accounts Opened (Last 12M)", 0, 100, int(payload.get("Total_TL_opened_L12M", 1)), help="New accounts opened in past 12 months.")
                    payload["Age_Newest_TL"] = st.number_input("Newest Account Age (Months)", 0, 600, int(payload.get("Age_Newest_TL", 8)), help="Months since the most recent loan/card was opened.")
                    payload["first_prod_enq2"] = st.selectbox(
                        "First Loan Type Ever Applied For", list(PRODUCT_LABELS.keys()),
                        index=safe_index(list(PRODUCT_LABELS.keys()), payload.get("first_prod_enq2", "others"), 5),
                        format_func=lambda x: PRODUCT_LABELS[x],
                        help="Earliest recorded loan/card enquiry type.",
                    )

            submitted = st.form_submit_button("Check Credit Risk", use_container_width=True, type="primary")

    if submitted:
        if not health.get("model_loaded"):
            st.error("Prediction service is offline. Please start the FastAPI backend first.")
        else:
            try:
                with st.spinner("Analyzing applicant profile..."):
                    st.session_state["last_result"] = call_predict(payload)
                    st.session_state["last_payload"] = dict(payload)
            except httpx.HTTPStatusError as exc:
                detail = exc.response.json().get("detail", exc.response.text)
                st.error(f"Could not score profile: {detail}")
            except httpx.RequestError:
                st.error("Could not connect to the prediction API.")

    # ── Clean Profile Analysis Dashboard ───────────────────────────────────────
    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        scored_payload = st.session_state.get("last_payload", payload)
        tier_code = result["predicted_tier"]
        tier_meta = TIER_DISPLAY[tier_code]
        guidance = result["guidance"]
        color = tier_meta["color"]

        st.markdown("### Profile Risk Summary")

        col_v, col_g, col_p = st.columns([0.34, 0.30, 0.36], gap="medium")
        with col_v:
            st.markdown(
                f"""
                <div class="verdict-box" style="border-top: 5px solid {color};">
                  <span class="tier-badge" style="background:{color}18; color:{color};">Risk Rating</span>
                  <div class="verdict-heading" style="color:{color};">{tier_meta['name']}</div>
                  <div class="verdict-decision">{guidance['decision']}</div>
                  <div class="verdict-desc">{guidance['summary']}</div>
                  <div style="margin-top:0.85rem; font-size:0.84rem; color:#6b5e52;">
                    Model certainty: <b>{result['confidence']:.1%}</b>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_g:
            with st.container(border=True):
                st.plotly_chart(render_risk_gauge(result["risk_score"], color), use_container_width=True)

        with col_p:
            with st.container(border=True):
                st.markdown("**Risk Level Breakdown**")
                st.plotly_chart(render_probability_chart(result["probabilities"]), use_container_width=True)

        # Row 2: Next Steps + Profile Snapshot
        st.markdown("### Recommended Next Steps & Key Metrics")
        s_col, k_col = st.columns([0.52, 0.48], gap="medium")

        with s_col:
            with st.container(border=True):
                st.markdown(f"**Action Plan for {tier_meta['name']}**")
                for i, step in enumerate(guidance["recommended_steps"], start=1):
                    st.markdown(
                        f'<div class="next-step" style="border-left-color:{color};"><b>{i}.</b> {step}</div>',
                        unsafe_allow_html=True,
                    )

        with k_col:
            metrics = result.get("engineered_metrics", [])
            key_names = {"Credit_Score", "NETMONTHLYINCOME", "delinq_rate", "enq_recent_ratio"}
            shown = [m for m in metrics if m["name"] in key_names][:4]
            m_grid = st.columns(2)
            for idx, m in enumerate(shown):
                bench = m.get("benchmark")
                unit = m.get("unit", "")
                val_str = f"{unit}{m['value']:,.0f}" if unit == "₹" else f"{m['value']:g}"
                delta_str: Optional[str] = None
                if bench is not None:
                    diff = m["value"] - bench
                    delta_str = f"{diff:+,.0f} vs avg" if unit == "₹" else f"{diff:+.2g} vs avg"
                m_grid[idx % 2].metric(m["label"], val_str, delta=delta_str, delta_color="off")

        # Row 3: Why This Result + Loan Mix
        tab_reasons, tab_profile, tab_whatif = st.tabs(
            ["Why This Result?", "Full Profile & Loan Mix", "Test 'What-If' Changes"]
        )

        with tab_reasons:
            with st.container(border=True):
                st.markdown("**Top Factors Behind This Rating**")
                st.caption("Green bars support a safer rating; red bars push the profile toward higher risk.")
                drivers = result.get("top_drivers", [])
                if drivers:
                    c_chart, c_list = st.columns([0.62, 0.38], gap="medium")
                    with c_chart:
                        st.plotly_chart(render_drivers_chart(drivers, tier_code), use_container_width=True)
                    with c_list:
                        df_d = pd.DataFrame(
                            [{"Factor": d["label"], "Applicant Value": round(d["value"], 2)} for d in drivers[:8]]
                        )
                        st.dataframe(df_d, use_container_width=True, hide_index=True, height=300)
                else:
                    st.info("No factor breakdown available.")

        with tab_profile:
            p_left, p_right = st.columns([0.55, 0.45], gap="medium")
            with p_left:
                with st.container(border=True):
                    st.markdown("**All Profile Ratios vs. Typical Borrower**")
                    all_rows = [
                        {
                            "Metric": m["label"],
                            "Applicant": f"₹{m['value']:,.0f}" if m.get("unit") == "₹" else f"{m['value']:g}",
                            "Typical Median": (
                                f"₹{m['benchmark']:,.0f}"
                                if m.get("unit") == "₹" and m.get("benchmark") is not None
                                else (f"{m['benchmark']:g}" if m.get("benchmark") is not None else "—")
                            ),
                        }
                        for m in result.get("engineered_metrics", [])
                    ]
                    st.dataframe(pd.DataFrame(all_rows), use_container_width=True, hide_index=True)
            with p_right:
                with st.container(border=True):
                    st.markdown("**Loan & Card Mix**")
                    st.plotly_chart(render_portfolio_mix_chart(scored_payload), use_container_width=True)

        with tab_whatif:
            with st.container(border=True):
                st.markdown("**Check How Changes Affect the Rating**")
                st.caption("Adjust the sliders below and click Re-Check to see how improvements change the risk level.")
                w1, w2, w3, w4 = st.columns(4)
                sim_cibil = w1.slider("CIBIL Score", 300, 900, int(scored_payload.get("Credit_Score", 680)), key="sim_cibil")
                sim_income = w2.slider(
                    "Monthly Income (₹)", 5000, 300000,
                    min(300000, max(5000, int(scored_payload.get("NETMONTHLYINCOME", 23000)))),
                    step=2500, key="sim_income",
                )
                sim_missed = w3.slider("Missed Payments", 0, 20, min(20, int(scored_payload.get("Tot_Missed_Pmnt", 0))), key="sim_missed")
                sim_enq3m = w4.slider("3M Loan Enquiries", 0, 15, min(15, int(scored_payload.get("enq_L3m", 1))), key="sim_enq3m")

                if st.button("Re-Check With These Values", type="primary"):
                    sim_payload = dict(scored_payload)
                    sim_payload["Credit_Score"] = sim_cibil
                    sim_payload["NETMONTHLYINCOME"] = sim_income
                    sim_payload["Tot_Missed_Pmnt"] = sim_missed
                    sim_payload["enq_L3m"] = sim_enq3m
                    sim_payload["enq_L6m"] = max(int(sim_payload.get("enq_L6m", 0)), sim_enq3m)
                    sim_payload["enq_L12m"] = max(int(sim_payload.get("enq_L12m", 0)), sim_payload["enq_L6m"])
                    try:
                        sim_res = call_predict(sim_payload)
                        sim_name = TIER_DISPLAY[sim_res["predicted_tier"]]["name"]
                        sc1, sc2, sc3 = st.columns(3)
                        sc1.metric("New Risk Rating", sim_name, delta=f"was {tier_meta['name']}", delta_color="off")
                        sc2.metric("New Risk Score", f"{sim_res['risk_score']:.1f}", delta=f"{sim_res['risk_score'] - result['risk_score']:+.1f}", delta_color="inverse")
                        sc3.metric("Outlook", sim_res["guidance"]["decision"])
                    except Exception as exc:
                        st.error(f"Could not re-check: {exc}")

# ── Mode 2: Bulk CSV Upload ────────────────────────────────────────────────────
else:
    with st.container(border=True):
        st.markdown("#### Score Multiple Applicants via CSV")
        st.caption("Upload a CSV file containing applicant records. Any missing columns will automatically use dataset averages.")

        sample_df = pd.DataFrame([APPLICANT_PRESETS[k]["payload"] for k in list(APPLICANT_PRESETS.keys())[1:]])
        sample_df.insert(0, "PROSPECTID", [101, 102, 103, 104])
        st.download_button(
            "Download Sample CSV",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="parakh_sample_applicants.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Choose a CSV file (up to 5,000 rows)", type=["csv"])
        if uploaded is not None and st.button("Score CSV Records", type="primary"):
            if not health.get("model_loaded"):
                st.error("Prediction service is offline.")
            else:
                try:
                    with st.spinner("Scoring records..."):
                        r = httpx.post(
                            f"{API_URL}/predict/batch",
                            files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
                            timeout=60,
                        )
                        r.raise_for_status()
                        batch = r.json()

                    st.success(f"Scored {batch['total_records']} applicants.")
                    tc = batch["tier_counts"]
                    bc1, bc2, bc3, bc4 = st.columns(4)
                    bc1.metric("Low Risk", tc.get("P1", 0))
                    bc2.metric("Moderate Risk", tc.get("P2", 0))
                    bc3.metric("Elevated Risk", tc.get("P3", 0))
                    bc4.metric("High Risk", tc.get("P4", 0))

                    out_df = pd.DataFrame(
                        [
                            {
                                "Applicant ID": row["prospect_id"],
                                "Risk Rating": TIER_DISPLAY[row["predicted_tier"]]["name"],
                                "Recommendation": row["decision"],
                                "Risk Score": row["risk_score"],
                                "Confidence": f"{row['confidence']:.1%}",
                            }
                            for row in batch["predictions"]
                        ]
                    )
                    st.dataframe(out_df, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download Results CSV",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="parakh_scored_results.csv",
                        mime="text/csv",
                    )
                except httpx.HTTPStatusError as exc:
                    st.error(f"Batch scoring failed: {exc.response.text}")
                except httpx.RequestError:
                    st.error("Could not connect to the prediction API.")

st.markdown(
    '<div class="footer-note">Parakh Credit Check · Decision support tool trained on 50,000+ Indian credit bureau records.</div>',
    unsafe_allow_html=True,
)
