# Streamlit Churn Predictor + SHAP (works with a saved sklearn tree-based model)
# ---------------------------------------------------------------
# What this app does
# - Loads your trained model (e.g., RandomForest) and scaler from disk
# - Lets you set feature values with sliders/toggles
# - Shows live churn probability and a configurable decision threshold
# - Visualizes SHAP explanations for the current customer (global + local)
# ---------------------------------------------------------------

import json
import numpy as np
import pandas as pd
import streamlit as st
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Bank Churn Predictor", page_icon="💳", layout="wide")
st.title("💳 Customer Churn Predictor")
st.caption("Interactive demo: set features, predict churn probability, and see SHAP explanations.")

# ------------------------
# 0) Load artifacts
# ------------------------
# Expect these files in the working directory:
#   - model.pkl           (e.g., tuned RandomForestClassifier)
#   - scaler.pkl          (StandardScaler used during training – optional)
#   - feature_columns.json (ordered list of training feature names)
# If you trained without a scaler, the app will skip scaling.

@st.cache_resource(show_spinner=True)
def load_artifacts():
    model = joblib.load("model.pkl")
    try:
        scaler = joblib.load("scaler.pkl")
    except Exception:
        scaler = None
    with open("feature_columns.json", "r") as f:
        feature_cols = json.load(f)
    return model, scaler, feature_cols

try:
    model, scaler, feature_cols = load_artifacts()
except Exception as e:
    st.error("❌ Couldn't load artifacts. Make sure model.pkl, scaler.pkl, and feature_columns.json are in the folder.")
    st.exception(e)
    st.stop()

# ------------------------
# 1) Sidebar controls
# ------------------------
st.sidebar.header("⚙️ Settings")
thresh = st.sidebar.slider("Decision threshold (flag churn if prob ≥ threshold)", 0.05, 0.95, 0.40, 0.01)
show_global = st.sidebar.checkbox("Show global SHAP importance (top features)", value=True)
show_local = st.sidebar.checkbox("Show local SHAP explanation for current inputs", value=True)

# Convenience: sane input ranges for a typical bank churn dataset
# NOTE: Adjust these if your training columns are different. The app will dynamically
# build inputs based on 'feature_cols' but we provide friendly widgets when names match.

def feature_widget(name: str):
    key = f"inp_{name}"
    # Numeric fields
    if name in ["CreditScore"]:
        return st.number_input(name, min_value=300, max_value=900, value=650, step=1, key=key)
    if name in ["Age"]:
        return st.number_input(name, min_value=18, max_value=92, value=40, step=1, key=key)
    if name in ["Tenure"]:
        return st.number_input(name, min_value=0, max_value=10, value=5, step=1, key=key)
    if name in ["Balance"]:
        return st.number_input(name, min_value=0.0, max_value=300000.0, value=120000.0, step=100.0, key=key)
    if name in ["EstimatedSalary"]:
        return st.number_input(name, min_value=0.0, max_value=250000.0, value=100000.0, step=100.0, key=key)

    if name in ["NumOfProducts"]:
        return st.select_slider(name, options=[1,2,3,4], value=2, key=key)

    # Binary flags 0/1
    if name in ["HasCrCard", "IsActiveMember", "Gender"]:
        return 1 if st.toggle(f"{name} (on=1, off=0)", value=True, key=key) else 0

    # One-hot geographies (adjust if using a different scheme)
    if name.startswith("Geography_"):
        # We'll set these later from a single select box; return placeholder for now
        return None

    # Fallback generic numeric
    return st.number_input(name, value=0.0, step=0.1, key=key)

# Geography handling: if your columns include Geography_Germany / Geography_Spain,
# we'll create a single-select and map to the one-hot positions; France is the base.
geo_options = []
for col in feature_cols:
    if col.startswith("Geography_"):
        geo_options.append(col.split("Geography_")[-1])

selected_geo = None
if geo_options:
    selected_geo = st.selectbox("Geography", options=["France"] + sorted(list(set(geo_options))), index=0)

# ------------------------
# 2) Build a single-row DataFrame in the *exact* training column order
# ------------------------
values = []
for col in feature_cols:
    if col.startswith("Geography_"):
        # one-hot mapping
        val = 1 if selected_geo and col.endswith(selected_geo) else 0
        values.append(val)
    else:
        values.append(feature_widget(col))

# Some widgets for Geography placeholders may have returned None; ensure all values are set
values = [0 if v is None else v for v in values]

X_input = pd.DataFrame([values], columns=feature_cols)

# Optionally scale if a scaler exists
if scaler is not None:
    X_input_scaled = pd.DataFrame(scaler.transform(X_input), columns=feature_cols)
else:
    X_input_scaled = X_input.copy()

# ------------------------
# 3) Predict
# ------------------------
try:
    # Tree models expose predict_proba
    prob = float(model.predict_proba(X_input_scaled)[:, 1][0])
except Exception:
    # For linear models without predict_proba, fall back to decision_function if available
    if hasattr(model, "decision_function"):
        from scipy.special import expit
        prob = float(expit(model.decision_function(X_input_scaled))[0])
    else:
        prob = float(model.predict(X_input_scaled)[0])

pred = int(prob >= thresh)

left, right = st.columns([1,2])
with left:
    st.metric(label="Churn probability", value=f"{prob:.2%}")
    st.metric(label="Decision threshold", value=f"{thresh:.0%}")
    st.metric(label="Prediction", value="🚨 Churn" if pred==1 else "✅ Stay")

with right:
    st.subheader("Current input features")
    st.dataframe(X_input)

st.divider()

# ------------------------
# 4) SHAP explanations
# ------------------------
# Use TreeExplainer for tree-based models; otherwise fallback to generic Explainer.
try:
    explainer = shap.TreeExplainer(model)
    # Newer versions sometimes require raw numpy
    shap_vals = explainer.shap_values(X_input_scaled)
    # Handle binary list vs array output
    shap_to_plot = shap_vals[1] if isinstance(shap_vals, list) else shap_vals
    # Some SHAP versions add a constant column; trim if needed
    if shap_to_plot.shape[1] != X_input_scaled.shape[1]:
        shap_to_plot = shap_to_plot[:, : X_input_scaled.shape[1]]
except Exception:
    explainer = shap.Explainer(model, X_input_scaled)
    sv = explainer(X_input_scaled)
    shap_to_plot = sv.values

if show_global:
    st.subheader("Global feature importance (SHAP)")

    shap_array = np.abs(shap_to_plot[0])

    # If SHAP returns 2D (n_features, 2), flatten it
    if shap_array.ndim == 2:
        shap_array = shap_array.mean(axis=1)

    imp = pd.Series(shap_array, index=feature_cols).sort_values(ascending=False).head(15)

    fig, ax = plt.subplots(figsize=(6, 4))
    imp[::-1].plot(kind="barh", ax=ax)
    ax.set_xlabel("Absolute SHAP value (impact on model output)")
    ax.set_ylabel("Feature")
    st.pyplot(fig)


if show_local:
    st.subheader("Local explanation for the current customer")

    try:
        row_vals = shap_to_plot[0]

        # 🔧 If 2D (features × classes), take the mean across classes
        if row_vals.ndim == 2:
            row_vals = row_vals.mean(axis=1)

        # 🔧 Ensure same length as feature list
        if len(row_vals) != len(feature_cols):
            row_vals = row_vals[: len(feature_cols)]

        contrib = pd.Series(row_vals, index=feature_cols).sort_values(key=np.abs, ascending=False).head(10)

        fig2, ax2 = plt.subplots(figsize=(6, 4))
        colors = ["#ff6b6b" if v > 0 else "#4dabf7" for v in contrib]
        ax2.barh(contrib.index[::-1], contrib.values[::-1], color=colors[::-1])
        ax2.axvline(0, color="gray", lw=1)
        ax2.set_xlabel("SHAP contribution to prediction")
        ax2.set_ylabel("Top features")
        st.pyplot(fig2)

    except Exception as e:
        st.error(f"Local SHAP plotting failed: {e}")

st.caption("Tip: Save your trained model as model.pkl, the scaler as scaler.pkl, and the feature order as feature_columns.json. Then run: `streamlit run app_streamlit.py`.")
