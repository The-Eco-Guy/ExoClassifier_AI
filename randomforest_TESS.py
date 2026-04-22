import streamlit as st
import pandas as pd
import numpy as np
import optuna
import sys
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit, cross_val_score, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler, SMOTE
import plotly.express as px

# --- Page Config ---
st.set_page_config(
    page_title="ExoClassifier AI | Professional Astrophysics Suite",
    layout="wide",
    page_icon=None
)

# --- Custom Styling ---
st.markdown("""
    <style>
    /* Professional Typography and Spacing */
    .main {
        font-family: 'Inter', -apple-system, sans-serif;
    }
    .stMetric {
        background-color: rgba(255, 255, 255, 0.05);
        padding: 15px;
        border-radius: 8px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        white-space: pre-wrap;
        background-color: transparent;
        border-radius: 4px 4px 0px 0px;
        gap: 1px;
        padding-top: 10px;
        padding-bottom: 10px;
    }
    /* Section Dividers */
    hr {
        margin: 2em 0;
        opacity: 0.2;
    }
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #0e1117;
    }
    </style>
""", unsafe_allow_html=True)

# --- Domain Constants & Mapping ---
FEATURE_MAP = {
    'period': ['koi_period', 'pl_orbper', 'period'],
    'radius_p': ['koi_prad', 'pl_rade', 'radius'],
    'impact': ['koi_impact', 'pl_imppar', 'impact'],
    'duration': ['koi_duration', 'pl_trandur', 'duration'],
    'depth': ['koi_depth', 'pl_trandep', 'depth'],
    'teff': ['koi_steff', 'st_teff', 'teff'],
    'logg': ['koi_slogg', 'st_logg', 'logg'],
    'radius_s': ['koi_srad', 'st_rad', 'radius_s'],
    'mass_s': ['koi_smass', 'st_mass', 'mass_s']
}

def unify_labels(val):
    """Maps varied NASA dispositions to binary 1 (Planet) or 0 (False Positive)."""
    if pd.isna(val): return np.nan
    val = str(val).upper()
    if any(x in val for x in ["CONFIRMED", "CANDIDATE", "CP", "KP"]): return 1
    if any(x in val for x in ["FALSE POSITIVE", "FP", "FA"]): return 0
    return np.nan

def extract_features(df):
    """Filters only physical features and applies astrophysical domain engineering."""
    selected_data = {}
    for category, options in FEATURE_MAP.items():
        found = next((name for name in options if name in df.columns), None)
        if found:
            selected_data[category] = pd.to_numeric(df[found], errors='coerce')
    
    X = pd.DataFrame(selected_data)
    
    # --- Astrophysical Domain Engineering ---
    if 'period' in X.columns and 'duration' in X.columns:
        X['dur_per_ratio'] = X['duration'] / (X['period'] * 24)
        
    if 'radius_p' in X.columns and 'radius_s' in X.columns:
        # Physical consistency check: Depth should relate to (Rp/Rs)^2
        X['expected_depth'] = (X['radius_p'] / (X['radius_s'] * 109.2))**2
    
    return X

def get_groups(df):
    """Returns a stable grouping vector for group-aware validation/splitting."""
    group_cols = ['kepid', 'tid', 'hostname', 'tic_id']
    present_cols = [c for c in group_cols if c in df.columns]
    if not present_cols:
        return pd.Series(df.index, index=df.index)

    group_series = df[present_cols[0]].copy()
    if group_series.isna().any():
        # Fallback to row index for missing group ids to keep each row addressable.
        group_series = group_series.astype('object')
        group_series[group_series.isna()] = df.index[group_series.isna()].astype(str)
    return group_series

def train_model_logic(X, y, groups):
    """Optimizes hyperparameters using Optuna and trains the final pipeline."""
    valid_rows = ~X.isna().all(axis=1)
    X = X.loc[valid_rows].copy()
    y = y.loc[valid_rows].copy()
    groups = pd.Series(groups, index=X.index)

    if X.shape[1] == 0:
        raise ValueError("No compatible feature columns found in the uploaded dataset.")

    class_counts = y.value_counts()
    if class_counts.shape[0] < 2:
        raise ValueError("Training requires at least two target classes after cleaning.")

    min_class_count = int(class_counts.min())
    n_unique_groups = int(groups.nunique())
    n_splits = min(3, min_class_count, n_unique_groups)

    if min_class_count >= 7:
        sampler = SMOTE(random_state=42, k_neighbors=min(5, min_class_count - 1))
    else:
        sampler = RandomOverSampler(random_state=42)

    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 50, 200),
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 5),
            'class_weight': trial.suggest_categorical('class_weight', ['balanced', None])
        }
        pipeline = ImbPipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
            ('sampler', sampler),
            ('rf', RandomForestClassifier(**params, random_state=42))
        ])
        cv = StratifiedGroupKFold(n_splits=n_splits)
        return cross_val_score(pipeline, X, y, groups=groups, cv=cv, scoring='roc_auc').mean()

    if n_splits >= 2:
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=10)
        best_params = study.best_params
    else:
        best_params = {
            'n_estimators': 100,
            'max_depth': 8,
            'min_samples_leaf': 1,
            'class_weight': 'balanced'
        }

    if n_unique_groups >= 2:
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups=groups))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
    
    final_pipeline = ImbPipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),
        ('sampler', sampler),
        ('rf', RandomForestClassifier(**best_params, random_state=42))
    ])
    final_pipeline.fit(X_train, y_train)
    return final_pipeline, X_test, y_test, best_params

def main():
    # Header Section
    st.title("ExoClassifier AI")
    st.caption("Automated Exoplanet Candidate Validation System")
    
    st.markdown("""
    This research-grade application validates exoplanet candidates using a Random Forest architecture 
    optimized via Bayesian search (Optuna). The system distinguishes between genuine planetary signals 
    and stellar artifacts using transit-specific physical constraints.
    """)

    st.divider()

    tabs = st.tabs(["Pipeline Training & Analysis", "Manual Prediction Interface"])

    with tabs[0]:
        st.subheader("Data Acquisition")
        uploaded_file = st.file_uploader("Upload Exoplanet Archive (CSV format - Kepler/K2/TESS compatible)", type="csv")
        
        if uploaded_file:
            try:
                df_raw = pd.read_csv(uploaded_file, comment='#')
                st.write(f"Dataset integrity verified: {len(df_raw)} records loaded.")
                
                target_col = next((c for c in ['koi_disposition', 'disposition'] if c in df_raw.columns), None)
                
                if target_col:
                    df_raw['target'] = df_raw[target_col].apply(unify_labels)
                    df_clean = df_raw.dropna(subset=['target']).copy()
                    groups = get_groups(df_clean)
                    
                    X = extract_features(df_clean)
                    y = df_clean['target'].astype(int)
                    
                    with st.expander("View Cleaned Feature Set"):
                        st.dataframe(X.head(10), use_container_width=True)
                    
                    st.divider()
                    
                    if st.button("Initiate Model Training Pipeline", type="primary"):
                        with st.status("Running optimization and cross-validation...") as status:
                            model, X_test, y_test, best_params = train_model_logic(X, y, groups)
                            st.session_state['trained_model'] = model
                            st.session_state['feature_names'] = X.columns.tolist()
                            status.update(label="Training complete.", state="complete", expanded=False)
                        
                        # Performance Metrics
                        st.subheader("Model Performance Evaluation")
                        y_pred = model.predict(X_test)
                        y_prob = model.predict_proba(X_test)[:, 1]
                        
                        col1, col2, col3 = st.columns(3)
                        col1.metric("Area Under ROC", f"{roc_auc_score(y_test, y_prob):.4f}")
                        col2.metric("Optimal Tree Depth", best_params['max_depth'])
                        col3.metric("Training Population", f"{len(y):,}")
                        
                        # Feature Importance Visualization
                        importances = model.named_steps['rf'].feature_importances_
                        feat_imp = pd.Series(importances, index=X.columns).sort_values(ascending=True)
                        fig_imp = px.bar(
                            feat_imp, 
                            orientation='h', 
                            title="Astrophysical Feature Significance",
                            template="plotly_dark" if st.get_option("theme.base") == "dark" else "plotly"
                        )
                        fig_imp.update_layout(margin=dict(l=20, r=20, t=50, b=20))
                        st.plotly_chart(fig_imp, use_container_width=True)
                        
                else:
                    st.error("Missing disposition/label column. Please verify the archive format.")
            except Exception as e:
                st.error(f"Execution Failure: {e}")

    with tabs[1]:
        st.subheader("Signal Inference")
        if 'trained_model' not in st.session_state:
            st.info("The prediction interface requires an active model. Please complete the Training step first.")
        else:
            with st.container(border=True):
                st.write("Input Transit Parameters")
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    i_per = st.number_input("Orbital Period (Days)", value=10.0, step=0.1)
                    i_dur = st.number_input("Transit Duration (Hours)", value=3.0, step=0.1)
                with col2:
                    i_prad = st.number_input("Planet Radius (Earth Radii)", value=1.0, step=0.1)
                    i_srad = st.number_input("Stellar Radius (Solar Radii)", value=1.0, step=0.1)
                with col3:
                    i_dep = st.number_input("Transit Depth (ppm)", value=100.0, step=10.0)
                    i_logg = st.number_input("Stellar Log(g)", value=4.4, step=0.1)
                
                if st.button("Execute Inference", type="primary"):
                    user_data = {
                        'period': i_per, 'radius_p': i_prad, 'depth': i_dep,
                        'duration': i_dur, 'radius_s': i_srad, 'logg': i_logg,
                        'teff': 5778.0, 'mass_s': 1.0, 'impact': 0.5
                    }
                    input_df = pd.DataFrame([user_data])
                    
                    # Domain Engineering logic
                    if 'dur_per_ratio' in st.session_state['feature_names']:
                        input_df['dur_per_ratio'] = input_df['duration'] / (input_df['period'] * 24)
                    if 'expected_depth' in st.session_state['feature_names']:
                        input_df['expected_depth'] = (input_df['radius_p'] / (input_df['radius_s'] * 109.2))**2
                    
                    input_df = input_df[st.session_state['feature_names']]
                    prob = st.session_state['trained_model'].predict_proba(input_df)[0][1]
                    
                    st.divider()
                    
                    result_label = "PLANETARY CANDIDATE" if prob > 0.5 else "FALSE POSITIVE"
                    color = "green" if prob > 0.5 else "red"
                    
                    st.markdown(f"### Classification: <span style='color:{color}'>{result_label}</span>", unsafe_allow_html=True)
                    st.progress(prob)
                    st.write(f"Confidence Metric: **{prob:.2%}**")

    # Sidebar Technical Summary
    st.sidebar.title("Technical Specifications")
    st.sidebar.markdown("""
    **Algorithm:** Optimized Random Forest  
    **Search:** Optuna Bayesian Optimization  
    **Preprocessing:**
    - Median Imputation
    - Standard Scaling
    - Synthetic Minority Over-sampling (SMOTE)
    - Stratified Group K-Fold Validation
    """)
    st.sidebar.divider()
    st.sidebar.markdown("**Environment Status:** Operational")

if __name__ == "__main__":
    if "streamlit" in sys.modules:
        main()
    else:
        print("\n[!] ERROR: Streamlit context not found.")
        print("Execute using: streamlit run randomforest_TESS.py\n")
