import os, json
import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ---------------------------
# Page & artifact paths
# ---------------------------
st.set_page_config(page_title="Medical Cost Prediction", layout="wide")

ART_DIR = "artifacts"
MODEL_PATH = os.path.join(ART_DIR, "model.joblib")
SCHEMA_PATH = os.path.join(ART_DIR, "schema.json")
METRICS_PATH = os.path.join(ART_DIR, "metrics.json")
PLOTS_DIR = os.path.join(ART_DIR, "plots")

# ---------------------------
# Load trained pipeline + meta
# ---------------------------
@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    with open(SCHEMA_PATH, "r") as f:
        schema = json.load(f)
    metrics = {}
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r") as f:
            metrics = json.load(f)
    return model, schema, metrics

model, SCHEMA, MET = load_artifacts()
RAW_COLS = SCHEMA["raw_feature_order"]  # required input order

# ---------------------------
# UI
# ---------------------------
st.title(" Medical Cost Prediction (Insurance)")
st.write("Predict **charges** from age, BMI, children, sex, smoker, and region.")

# Sidebar: metrics + permutation importance
st.sidebar.header("Model Metrics")
if MET:
    st.sidebar.metric("RMSE (test)", f"{MET['test']['RMSE']:.2f}")
    st.sidebar.metric("MAE (test)", f"{MET['test']['MAE']:.2f}")
    st.sidebar.metric("R² (test)", f"{MET['test']['R2']:.3f}")
else:
    st.sidebar.caption("metrics.json not found")

perm_plot = os.path.join(PLOTS_DIR, "permutation_importance.png")
if os.path.exists(perm_plot):
    # FIX: use_container_width instead of deprecated use_column_width
    st.sidebar.image(perm_plot, caption="Permutation Importance (Top 15)", use_container_width=True)

# (Optional) show runtime sklearn version for quick debugging
try:
    import sklearn
    st.sidebar.caption(f"scikit-learn runtime: **{sklearn.__version__}**")
except Exception:
    pass

tab1, tab2, tab3 = st.tabs([" Batch CSV", " Single Entry", " Schema & Template"])

# ---------------------------
# Helpers
# ---------------------------
def predict_df(df: pd.DataFrame) -> pd.DataFrame | None:
    """Validate columns, run model, and return predictions joined to input."""
    missing = [c for c in RAW_COLS if c not in df.columns]
    if missing:
        st.error(f"Missing columns: {missing}")
        return None
    X = df[RAW_COLS].copy()
    y_pred = model.predict(X)
    out = df.copy()
    out["predicted_charges"] = y_pred
    return out

# ---------------------------
# Tab 1: Batch CSV
# ---------------------------
with tab1:
    st.subheader("Batch CSV Upload")
    st.caption("CSV must contain columns (in any order):")
    st.code(", ".join(RAW_COLS), language="text")

    up = st.file_uploader("Upload CSV", type=["csv"])
    if up is not None:
        try:
            df_in = pd.read_csv(up)
            st.write("Preview:", df_in.head())
            out = predict_df(df_in)
            if out is not None:
                st.success("Predictions generated.")
                st.write(out.head(10))
                st.download_button(
                    "Download Predictions CSV",
                    out.to_csv(index=False),
                    file_name="predicted_costs.csv",
                    mime="text/csv"
                )
        except Exception as e:
            st.error(f"Error reading CSV: {e}")

# ---------------------------
# Tab 2: Single Entry
# ---------------------------
with tab2:
    st.subheader("Single Entry Form")

    cols = st.columns(3)
    age = cols[0].number_input("age", min_value=0, value=35)
    bmi = cols[1].number_input("bmi", min_value=0.0, value=28.5)
    children = cols[2].number_input("children", min_value=0, value=1, step=1)

    cols2 = st.columns(3)
    sex = cols2[0].selectbox("sex", options=["male", "female"])
    smoker = cols2[1].selectbox("smoker", options=["yes", "no"])
    region = cols2[2].selectbox("region", options=["southeast", "southwest", "northeast", "northwest"])

    if st.button("Predict Charges"):
        row = pd.DataFrame([{
            "age": age, "sex": sex, "bmi": bmi, "children": children,
            "smoker": smoker, "region": region
        }])
        out = predict_df(row)
        if out is not None:
            st.success(f"Predicted charges: ${float(out.loc[0, 'predicted_charges']):,.2f}")
            st.write("Input row:", row)

# ---------------------------
# Tab 3: Schema & Template
# ---------------------------
with tab3:
    st.subheader("Schema")
    st.code(", ".join(RAW_COLS), language="text")

    st.subheader("Download CSV Template")
    tmpl = pd.DataFrame([{c: '' for c in RAW_COLS}])
    st.download_button(
        "Download CSV Template",
        tmpl.to_csv(index=False).encode(),
        file_name="insurance_template.csv",
        mime="text/csv"
    )

st.markdown("---")
st.caption("Pipeline = OneHotEncoder + StandardScaler + best-of (Linear/Ridge/RandomForest). Ensure artifacts are in /artifacts next to this file.")
