import numpy as np
import pandas as pd

MISSING_VALUE = -99999          # CIBIL-style placeholder for "missing"
CAT_COLS = ['MARITALSTATUS', 'GENDER', 'last_prod_enq2', 'first_prod_enq2']
EDU_MAP = {'SSC': 1, 'OTHERS': 1, '12TH': 2, 'UNDER GRADUATE': 3,
           'GRADUATE': 3, 'PROFESSIONAL': 3, 'POST-GRADUATE': 4}


def safe_div(a, b):
    return a / b.replace(0, np.nan)


def fit_cleaning(d, thresh=20):
    # Training mode: learn which columns to drop and the medians, return cleaned data + state
    d = d.drop_duplicates().replace(MISSING_VALUE, np.nan)
    miss_pct = d.isna().mean() * 100
    drop_cols = miss_pct[miss_pct > thresh].index.tolist()
    d = d.drop(columns=drop_cols)
    num = d.select_dtypes(include=np.number).columns
    medians = d[num].median().to_dict()
    d = d.dropna()
    return d, {'drop_cols': drop_cols, 'medians': medians}


def apply_cleaning(d, state):
    # Inference mode: re-apply the rules learned on training data (never drops rows)
    d = d.replace(MISSING_VALUE, np.nan)
    d = d.drop(columns=[c for c in state['drop_cols'] if c in d.columns])
    for c, m in state['medians'].items():
        if c in d.columns:
            d[c] = d[c].fillna(m)
    for c in CAT_COLS:
        if c in d.columns:
            d[c] = d[c].fillna('Unknown')
    return d


def engineer(d):
    d = d.copy()
    has = lambda *cols: all(c in d.columns for c in cols)

    if has('Tot_Missed_Pmnt', 'Total_TL'):
        d['missed_pmnt_per_tl'] = safe_div(d['Tot_Missed_Pmnt'], d['Total_TL'])
        d['ever_missed'] = (d['Tot_Missed_Pmnt'] > 0).astype(int)
    if has('num_times_delinquent', 'Total_TL'):
        d['delinq_rate'] = safe_div(d['num_times_delinquent'], d['Total_TL'])
    if has('num_times_60p_dpd', 'num_times_delinquent'):
        d['severe_delinq_ratio'] = safe_div(d['num_times_60p_dpd'], d['num_times_delinquent'])
    if has('enq_L6m', 'enq_L12m'):
        d['enq_recent_ratio'] = safe_div(d['enq_L6m'], d['enq_L12m'])
    if has('Secured_TL', 'Total_TL'):
        d['secured_ratio'] = safe_div(d['Secured_TL'], d['Total_TL'])
    if has('Total_TL_opened_L6M', 'Total_TL_opened_L12M'):
        d['new_credit_velocity'] = safe_div(d['Total_TL_opened_L6M'], d['Total_TL_opened_L12M'])
    if has('Age_Oldest_TL', 'AGE'):
        # assumes Age_Oldest_TL is in months and AGE in years: check your data
        d['credit_history_to_age'] = safe_div(d['Age_Oldest_TL'], d['AGE'] * 12)
    if has('Time_With_Curr_Empr', 'AGE'):
        d['job_stability'] = safe_div(d['Time_With_Curr_Empr'], d['AGE'] * 12)
    if 'NETMONTHLYINCOME' in d.columns:
        d['log_income'] = np.log1p(d['NETMONTHLYINCOME'].clip(lower=0))
    if 'EDUCATION' in d.columns:
        d['EDUCATION'] = d['EDUCATION'].map(EDU_MAP).fillna(1)

    num = d.select_dtypes(include=np.number).columns
    d[num] = d[num].replace([np.inf, -np.inf], np.nan).fillna(0)
    return d


def build_X(d, num_cols, cat_cols, feature_columns=None):
    # Selected numeric columns + one-hot of selected categoricals, aligned to feature_columns
    X = d.reindex(columns=num_cols, fill_value=0).copy()
    cats = [c for c in cat_cols if c in d.columns]
    if cats:
        X = pd.concat([X, pd.get_dummies(d[cats].astype(str), dtype=int)], axis=1)
    if feature_columns is not None:
        X = X.reindex(columns=feature_columns, fill_value=0)
    return X


def preprocess_new(d, state):
    # Full pipeline for NEW data: clean -> engineer -> select/encode -> align columns
    d = apply_cleaning(d, state['cleaning'])
    d = engineer(d)
    return build_X(d, state['num_cols'], state['cat_cols'], state['feature_columns'])
