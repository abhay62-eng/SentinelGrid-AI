import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
from datetime import datetime

# Page config
st.set_page_config(page_title="Enterprise Server Failure Predictor", page_icon="🖥️", layout="wide")

# Load saved model bundle (supports OLD 3-key pkl and NEW enriched pkl)
@st.cache_resource
def load_bundle():
    bundle = joblib.load("server_failure_hgb_model.pkl")
    # Backward-compat defaults if bundle is OLD (no training stats)
    bundle.setdefault("temp_by_model", {})
    bundle.setdefault("latency_by_dc", {})
    bundle.setdefault("global_temp_mean", 70.0)
    bundle.setdefault("global_latency_mean", 50.0)
    bundle.setdefault("maintenance_col", "maintenance_days_ago")
    bundle.setdefault("note", "OLD bundle: per-model/latency means not stored - using fallback. Re-run fixed notebook to get exact stats.")
    return bundle

bundle = load_bundle()
model = bundle["model"]
feature_cols = bundle["feature_columns"]
server_categories = list(bundle["server_model_categories"])
TEMP_BY_MODEL = bundle.get("temp_by_model", {}) or {}
LAT_BY_DC = bundle.get("latency_by_dc", {}) or {}
GLOBAL_TEMP = float(bundle.get("global_temp_mean", 70.0))
GLOBAL_LAT = float(bundle.get("global_latency_mean", 50.0))

if not TEMP_BY_MODEL:
    st.caption("⚠️ Old model bundle detected (no per-model temperature stats). Single-server normalized features use fallback. For 100% accuracy, re-run the fixed notebook once with your CSV to regenerate the .pkl.")

MAINT_ALIASES = ["maintenance_days_ago", "days_since_last_maintenance", "maintenance_days", "days_since_maintenance"]

def _resolve_maintenance_col(df):
    """Return a Series for maintenance days, accepting either column name."""
    for c in MAINT_ALIASES:
        if c in df.columns:
            return pd.to_numeric(df[c], errors="coerce"), c
    # not found -> all NaN
    return pd.Series(np.nan, index=df.index), None

def _timestamp_features(df):
    """Create month/weekday cyclical features. Uses 'timestamp' col if present, else current date."""
    out = df.copy()
    if "timestamp" in out.columns:
        ts = pd.to_datetime(out["timestamp"], errors="coerce")
        # fill NaT with now
        ts = ts.fillna(pd.Timestamp.now())
    else:
        now = datetime.now()
        ts = pd.Series(pd.Timestamp(now), index=out.index)
    month = ts.dt.month
    dow = ts.dt.dayofweek
    out["month"] = month
    out["day_of_week"] = dow
    out["weekday_sin"] = np.sin(2 * np.pi * dow / 7)
    out["weekday_cos"] = np.cos(2 * np.pi * dow / 7)
    out["month_sin"] = np.sin(2 * np.pi * month / 12)
    out["month_cos"] = np.cos(2 * np.pi * month / 12)
    return out

def prepare_features(raw_df):
    """
    FIXED feature engineering - identical logic for Single + Batch.
    - Fixes column mismatch (maintenance_days_ago vs days_since_last_maintenance)
    - Fixes single-row groupby bug (uses TRAINING means lookup, not 1-row groupby)
    - Adds missing timestamp/total_iops features expected by model
    """
    df_proc = raw_df.copy()

    # 0. Normalize maintenance column -> canonical 'maintenance_days_ago'
    maint_series, found_col = _resolve_maintenance_col(df_proc)
    df_proc["maintenance_days_ago"] = maint_series
    # keep alias in sync so downstream never breaks
    df_proc["days_since_last_maintenance"] = maint_series

    # 1. Timestamp features (model was trained WITH these)
    df_proc = _timestamp_features(df_proc)

    # 2. Basic engineered features (no groupby - safe for 1 row)
    # total_iops
    if "disk_read_iops" in df_proc.columns and "disk_write_iops" in df_proc.columns:
        df_proc["total_iops"] = pd.to_numeric(df_proc["disk_read_iops"], errors="coerce") + pd.to_numeric(df_proc["disk_write_iops"], errors="coerce")
        df_proc["write_read_ratio"] = pd.to_numeric(df_proc["disk_write_iops"], errors="coerce") / (pd.to_numeric(df_proc["disk_read_iops"], errors="coerce") + 1)
    else:
        df_proc["total_iops"] = np.nan
        df_proc["write_read_ratio"] = np.nan

    df_proc["maintenance_uptime_ratio"] = pd.to_numeric(df_proc["maintenance_days_ago"], errors="coerce") / (pd.to_numeric(df_proc.get("uptime_days"), errors="coerce") + 1)

    # resource_pressure with skipna (one missing metric doesn't kill it)
    if "memory_usage_percent" in df_proc.columns and "disk_io_util_percent" in df_proc.columns:
        df_proc["resource_pressure"] = df_proc[["memory_usage_percent", "disk_io_util_percent"]].mean(axis=1, skipna=True)
    else:
        df_proc["resource_pressure"] = np.nan

    # 3. FIXED normalized features - TRAINING lookup, NOT groupby on input
    # cpu_temp_diff_from_model_mean
    def _temp_lookup(row):
        m = TEMP_BY_MODEL.get(str(row.get("server_model", "")), GLOBAL_TEMP)
        try:
            return float(row.get("cpu_temp_c", np.nan)) - float(m)
        except Exception:
            return np.nan
    # latency_ratio_to_dc
    def _lat_lookup(row):
        m = LAT_BY_DC.get(str(row.get("datacenter_id", "")), GLOBAL_LAT)
        try:
            return float(row.get("network_latency_ms", np.nan)) / (float(m) + 1e-5)
        except Exception:
            return np.nan

    # Use lookup ALWAYS (works for 1 row AND batch identically).
    # Only if bundle has NO stats at all AND batch has >5 rows, blend with batch means as fallback:
    if len(df_proc) == 1 or TEMP_BY_MODEL:
        df_proc["cpu_temp_diff_from_model_mean"] = df_proc.apply(_temp_lookup, axis=1)
        df_proc["latency_ratio_to_dc"] = df_proc.apply(_lat_lookup, axis=1)
    else:
        # Old bundle + large batch: use batch groupby as approximation
        df_proc["cpu_temp_diff_from_model_mean"] = df_proc["cpu_temp_c"] - df_proc.groupby("server_model")["cpu_temp_c"].transform("mean")
        df_proc["latency_ratio_to_dc"] = df_proc["network_latency_ms"] / (df_proc.groupby("datacenter_id")["network_latency_ms"].transform("mean") + 1e-5)

    # 4. Missingness flags (AFTER engineering, BEFORE impute - model handles NaN natively)
    for col in feature_cols:
        if col.endswith("_is_missing"):
            base = col.replace("_is_missing", "")
            if base in df_proc.columns:
                df_proc[col] = df_proc[base].isna().astype(int)
            else:
                df_proc[col] = 0

    # 5. Categorical + exact column alignment (handles unseen hardware for Task 3)
    if "server_model" in df_proc.columns:
        # unseen categories -> NaN, HGB handles natively
        df_proc["server_model"] = pd.Categorical(df_proc["server_model"], categories=server_categories)

    return df_proc.reindex(columns=feature_cols)

# --- UI Header ---
st.title("🖥️ Enterprise Server Failure Prediction (Next 7 Days)")
st.markdown("Predicts server failure risk across global data centers — handling **up to 25% missing logs** with **< 5s inference latency**.")

tab1, tab2 = st.tabs(["🔍 Single Server Live Simulator", "📂 Batch CSV Log Analyzer"])

# ==================== TAB 1: SINGLE SERVER ====================
with tab1:
    st.subheader("Simulate Server Telemetry Logs")
    col1, col2, col3 = st.columns(3)

    with col1:
        client_id = st.text_input("Client ID", "Client_Global_01")
        datacenter_id = st.text_input("Data Center ID", "DC_MUM_01")
        server_model = st.selectbox("Server Hardware Model", server_categories)
        uptime_days = st.number_input("Uptime (Days)", min_value=1, max_value=1000, value=120)
        days_maint = st.number_input("Days Since Last Maintenance", min_value=0, max_value=365, value=45)

    with col2:
        mem_missing = st.checkbox("Simulate Missing Memory Log (NaN)")
        memory_usage = np.nan if mem_missing else st.slider("Memory Usage (%)", 0.0, 100.0, 72.5)

        disk_missing = st.checkbox("Simulate Missing Disk I/O Log (NaN)")
        disk_io = np.nan if disk_missing else st.slider("Disk I/O Utilization (%)", 0.0, 100.0, 65.0)

        disk_read = st.number_input("Disk Read IOPS", min_value=0.0, value=4500.0)
        disk_write = st.number_input("Disk Write IOPS", min_value=0.0, value=3200.0)

    with col3:
        temp_missing = st.checkbox("Simulate Missing CPU Temp (NaN)")
        cpu_temp = np.nan if temp_missing else st.slider("CPU Temperature (°C)", 30.0, 105.0, 68.0)

        net_latency = st.slider("Network Latency (ms)", 1.0, 300.0, 42.0)
        error_logs = st.number_input("Error Logs (Last 24h)", min_value=0, value=8)
        app_crashes = st.number_input("Application Crashes (Last 7d)", min_value=0, value=1)

    if st.button("🚀 Predict 7-Day Failure Risk", type="primary"):
        # NOTE: we send BOTH maintenance names so old/new bundles both work
        input_df = pd.DataFrame([{
            "client_id": client_id,
            "datacenter_id": datacenter_id,
            "server_model": server_model,
            "memory_usage_percent": memory_usage,
            "disk_io_util_percent": disk_io,
            "network_latency_ms": net_latency,
            "cpu_temp_c": cpu_temp,
            "disk_read_iops": disk_read,
            "disk_write_iops": disk_write,
            "error_log_count_24h": float(error_logs),
            "app_crash_count_7d": float(app_crashes),
            "maintenance_days_ago": float(days_maint),
            "days_since_last_maintenance": float(days_maint),
            "uptime_days": float(uptime_days),
            "timestamp": pd.Timestamp.now()
        }])

        t0 = time.perf_counter()
        X_input = prepare_features(input_df)
        prob = model.predict_proba(X_input)[0, 1]
        pred = model.predict(X_input)[0]
        latency_ms = (time.perf_counter() - t0) * 1000

        st.divider()
        m1, m2, m3 = st.columns(3)
        m1.metric("7-Day Failure Risk", f"{prob * 100:.2f}%")
        m2.metric("Status", "⚠️ FAILURE ALERT" if pred == 1 else "✅ HEALTHY")
        m3.metric("Prediction Latency", f"{latency_ms:.2f} ms", delta="Target: < 5000 ms")
        with st.expander("🔧 Debug: model-ready features (verify no all-NaN columns)"):
            st.dataframe(X_input.T)

# ==================== TAB 2: BATCH CSV UPLOAD ====================
with tab2:
    st.subheader("Upload Client Server Logs (CSV)")
    st.info("Upload a CSV containing server logs (handles up to 25% missing values automatically). Accepts either `maintenance_days_ago` or `days_since_last_maintenance`.")

    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        raw_batch = pd.read_csv(uploaded_file)
        st.write("Preview of Uploaded Data:", raw_batch.head())

        if st.button("Run Batch Prediction"):
            t0 = time.perf_counter()
            X_batch = prepare_features(raw_batch)
            probs = model.predict_proba(X_batch)[:, 1]
            preds = model.predict(X_batch)
            total_time = time.perf_counter() - t0

            raw_batch["7D_Failure_Risk_%"] = (probs * 100).round(2)
            raw_batch["Prediction"] = np.where(preds == 1, "FAILURE ALERT", "HEALTHY")

            st.success(f"Processed {len(raw_batch)} servers in {total_time:.3f} seconds ({total_time/len(raw_batch)*1000:.2f} ms/server)!")
            st.dataframe(raw_batch)

            csv_out = raw_batch.to_csv(index=False).encode("utf-8")
            st.download_button("⬇️ Download Prediction Report (CSV)", csv_out, "server_predictions.csv", "text/csv")
