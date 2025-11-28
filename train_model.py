# ==============================
# 🤖 train_model.py — Fixed & Hardened (Full)
# ==============================
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import traceback

st.set_page_config(page_title="🤖 Train Flight Price Models", layout="wide")

# --- Minimal styling kept (original theme) ---
st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600&display=swap" rel="stylesheet">
<style>
html, body, [class*="css"] {
    background: linear-gradient(180deg,#e0f7fa 0%,#b2ebf2 50%,#80deea 100%) !important;
    color: #083b46 !important;
    font-family: 'Poppins', sans-serif;
}
.metric-card {
    background: rgba(255,255,255,0.9);
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 4px 15px rgba(0,150,136,0.3);
    text-align: center;
    color: #004d61;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background: linear-gradient(90deg,#0097a7 0%,#4dd0e1 100%);
            padding: 1.2rem; border-radius: 12px; text-align:center;
            box-shadow: 0 4px 15px rgba(0,150,136,0.4);">
<h1 style="color:white;">🤖 Flight Price Model Training</h1>
<p style="color:#e0f7fa;">Automated ML pipeline for flight price prediction (4-model comparison).</p>
</div>
""", unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# ---------------------------
# Data upload / load
# ---------------------------
uploaded = st.file_uploader("📂 Upload flight dataset (CSV)", type=["csv"])

try:
    if uploaded:
        # uploaded is a file-like Streamlit UploadedFile: reading via pandas works
        df = pd.read_csv(uploaded)
        df.to_csv("Flight1.csv", index=False)
        st.success("📁 Dataset uploaded & saved as Flight1.csv")
    elif os.path.exists("Flight1.csv"):
        df = pd.read_csv("Flight1.csv")
        st.info("Using existing dataset: Flight1.csv")
    else:
        st.error("❌ Upload a dataset to continue.")
        st.stop()

    st.write(f"Dataset shape: {df.shape}")
except Exception as e:
    st.error("Failed to read dataset.")
    st.text(traceback.format_exc())
    st.stop()

# ---------------------------
# Helper: robust parsing for mixed date/time formats
# ---------------------------
def parse_series_with_formats(series, formats, dayfirst=True):
    """Try each format; then fallback to infer where needed."""
    s = series.astype(str).fillna("").replace({"nan": ""})
    parsed = pd.Series([pd.NaT] * len(s), index=s.index)
    for fmt in formats:
        try:
            p = pd.to_datetime(s, format=fmt, errors="coerce", dayfirst=dayfirst)
            parsed = parsed.fillna(p)
        except Exception:
            # continue trying other formats
            pass
    # final fallback (slower): try to infer remaining values
    mask_na = parsed.isna()
    if mask_na.any():
        try:
            inferred = pd.to_datetime(s[mask_na], errors="coerce", dayfirst=dayfirst)
            parsed.loc[mask_na] = inferred
        except Exception:
            pass
    return parsed

# ---------------------------
# Data cleaning + feature engineering
# ---------------------------
with st.spinner("🧹 Cleaning & transforming dataset..."):
    try:
        # simple forward/backward fill for small gaps
        df.ffill(inplace=True)
        df.bfill(inplace=True)

        # ----- Date_of_Journey -----
        if "Date_of_Journey" in df.columns:
            # explicit parse with dayfirst (common format dd-mm-yyyy)
            df["Date_of_Journey_parsed"] = parse_series_with_formats(
                df["Date_of_Journey"], ["%d-%m-%Y", "%Y-%m-%d"], dayfirst=True
            )
            if df["Date_of_Journey_parsed"].isna().any():
                st.warning("Some Date_of_Journey values couldn't be parsed. Showing examples:")
                st.write(df.loc[df["Date_of_Journey_parsed"].isna(), "Date_of_Journey"].head(10))
            df["Journey_Day"] = df["Date_of_Journey_parsed"].dt.day
            df["Journey_Month"] = df["Date_of_Journey_parsed"].dt.month
            df["Journey_Year"] = df["Date_of_Journey_parsed"].dt.year
            df.drop(columns=["Date_of_Journey", "Date_of_Journey_parsed"], inplace=True, errors="ignore")

        # ----- Total_Stops mapping -----
        stop_map = {
            'non-stop':0,'non stop':0,'nonstop':0,
            '1 stop':1,'2 stops':2,'3 stops':3,'4 stops':4,
            '1-stop':1, '2-stop':2, '0':0
        }
        if "Total_Stops" in df.columns:
            df["Total_Stops"] = df["Total_Stops"].astype(str).str.strip().replace("", np.nan)
            df["Total_Stops_mapped"] = df["Total_Stops"].map(stop_map)
            # fallback: try to extract digits
            df.loc[df["Total_Stops_mapped"].isna() & df["Total_Stops"].notna(), "Total_Stops_mapped"] = \
                df.loc[df["Total_Stops_mapped"].isna() & df["Total_Stops"].notna(), "Total_Stops"].str.extract(r'(\d+)').astype(float)
            df["Total_Stops"] = df["Total_Stops_mapped"].astype(float)
            df.drop(columns=["Total_Stops_mapped"], inplace=True, errors="ignore")

        # ----- Duration to minutes -----
        def duration_to_min(x):
            try:
                s = str(x).lower().strip()
                if not s or s == "nan":
                    return np.nan
                hours = 0
                mins = 0
                # common formats: "2h 50m", "2h50m", "150m", "2.5h", "2:50"
                if ":" in s and s.count(":") == 1:
                    h, m = s.split(":")
                    hours = int(h) if h.isdigit() else 0
                    mins = int(m) if m.isdigit() else 0
                elif "h" in s:
                    parts = s.split("h")
                    h_part = parts[0].strip()
                    try:
                        if "." in h_part:
                            # 2.5h => 2h30m
                            hours = int(float(h_part))
                            mins = int((float(h_part)-hours)*60)
                        else:
                            hours = int(h_part) if h_part.isdigit() else 0
                    except:
                        hours = 0
                    # minutes after 'h'
                    if len(parts) > 1 and "m" in parts[1]:
                        try:
                            mins = int(parts[1].replace("m","").strip())
                        except:
                            mins = 0
                elif "m" in s and "h" not in s:
                    try:
                        mins = int(s.replace("m","").strip())
                    except:
                        mins = 0
                else:
                    # fallback numeric
                    try:
                        if "." in s:
                            hours = int(float(s))
                            mins = int((float(s)-hours)*60)
                        else:
                            mins = int(s)
                    except:
                        mins = 0
                total = hours*60 + mins
                return total if total > 0 else np.nan
            except:
                return np.nan

        if "Duration" in df.columns:
            df["Duration"] = df["Duration"].apply(duration_to_min)

        # ----- Times: Dep_Time and Arrival_Time (robust) -----
        time_formats = ["%H:%M", "%H:%M:%S", "%d-%m-%Y %H:%M", "%d-%m-%Y %H:%M:%S", "%Y-%m-%d %H:%M"]
        if "Dep_Time" in df.columns:
            dep_dt = parse_series_with_formats(df["Dep_Time"], time_formats, dayfirst=True)
            if dep_dt.isna().any():
                st.warning("Some Dep_Time rows couldn't be parsed; showing examples:")
                st.write(df.loc[dep_dt.isna(), "Dep_Time"].head(10))
            df["Dep_Hour"] = dep_dt.dt.hour
            df["Dep_Min"] = dep_dt.dt.minute
            df.drop(columns=["Dep_Time"], inplace=True, errors="ignore")

        if "Arrival_Time" in df.columns:
            arr_dt = parse_series_with_formats(df["Arrival_Time"], time_formats, dayfirst=True)
            if arr_dt.isna().any():
                st.warning("Some Arrival_Time rows couldn't be parsed; showing examples:")
                st.write(df.loc[arr_dt.isna(), "Arrival_Time"].head(10))
            df["Arr_Hour"] = arr_dt.dt.hour
            df["Arr_Min"] = arr_dt.dt.minute
            df.drop(columns=["Arrival_Time"], inplace=True, errors="ignore")

        # ----- One-hot encode known categorical columns if present -----
        # IMPORTANT: use drop_first=False so every level has an explicit column (reduces mismatch risk)
        to_ohe = [c for c in ["Airline","Source","Destination"] if c in df.columns]
        if to_ohe:
            df = pd.get_dummies(df, columns=to_ohe, drop_first=False)

        # ----- Fill remaining nulls intelligently -----
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()

        if len(numeric_cols) > 0:
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

        # categorical: fill with mode (if any)
        for c in non_numeric_cols:
            mode = None
            try:
                mode = df[c].mode().iloc[0]
            except Exception:
                mode = ""
            df[c].fillna(mode, inplace=True)

        # After fills, ensure no remaining NaNs in numeric columns
        if numeric_cols and df[numeric_cols].isna().any().any():
            st.warning("There are still NaNs in numeric columns after filling. Showing counts:")
            st.write(df[numeric_cols].isna().sum().loc[lambda x: x>0])

        # Convert any remaining object cols to dummies to produce a numeric X
        remaining_obj = df.select_dtypes(include=["object"]).columns.tolist()
        if remaining_obj:
            st.info(f"Converting remaining object columns to dummies: {remaining_obj}")
            df = pd.get_dummies(df, columns=remaining_obj, drop_first=False)

        st.success("✨ Dataset cleaned & transformed!")
    except Exception:
        st.error("Error during cleaning / feature engineering.")
        st.text(traceback.format_exc())
        st.stop()

# ---------------------------
# Sanity checks: Price exists and numeric
# ---------------------------
if "Price" not in df.columns:
    st.error("❌ 'Price' column not found in dataset. Please include target column named 'Price'.")
    st.stop()

if not np.issubdtype(df["Price"].dtype, np.number):
    try:
        df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    except Exception:
        st.error("❌ Could not convert 'Price' to numeric.")
        st.stop()

if df["Price"].isna().any():
    st.warning("Some Price values are missing after conversion; dropping rows with missing Price.")
    df = df[~df["Price"].isna()]

if df.shape[0] < 10:
    st.warning("Dataset has very few rows; models may not train well.")

# ---------------------------
# Feature / target split
# ---------------------------
X = df.drop("Price", axis=1)
y = df["Price"]

# Ensure X is entirely numeric (sklearn requirement)
if X.select_dtypes(exclude=[np.number]).shape[1] > 0:
    st.info("Converting remaining non-numeric feature columns to dummies.")
    X = pd.get_dummies(X, drop_first=False)

# Align columns after dummying
X = X.fillna(0)

# Save columns list for later
model_columns = list(X.columns)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------
# Model definitions & training
# ---------------------------
st.subheader("🚀 Training 4 Models Automatically")

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    "XGBoost": XGBRegressor(n_estimators=200, learning_rate=0.1, random_state=42, n_jobs=-1, verbosity=0)
}

results = []
progress = st.progress(0)
status = st.empty()

# ====== Training loop, results and saving (fixed) ======
try:
    total_models = len(models)
    results = []  # ensure results list exists/reset
    for i, (name, mdl) in enumerate(models.items(), start=1):
        status.text(f"🔹 Training {name}...")
        mdl.fit(X_train, y_train)

        # Train & Test predictions
        train_pred = mdl.predict(X_train)
        test_pred  = mdl.predict(X_test)

        # Train/Test R²
        train_r2 = r2_score(y_train, train_pred)
        test_r2  = r2_score(y_test, test_pred)

        # MAE & RMSE on test set
        mae = mean_absolute_error(y_test, test_pred)
        rmse = np.sqrt(mean_squared_error(y_test, test_pred))

        # Save results (consistent shape)
        results.append([name, round(train_r2, 4), round(test_r2, 4), round(mae, 4), round(rmse, 4)])

        # Safe progress update (avoid division by zero)
        progress.progress(min(i / max(total_models, 1), 1.0))

    status.text("✅ Training Completed!")
    progress.empty()
except Exception:
    st.error("Error while training models.")
    st.text(traceback.format_exc())
    st.stop()

# ---------------------------
# Results / summary
# ---------------------------
results_df = pd.DataFrame(results, columns=["Model", "Train R2", "Test R2", "MAE", "RMSE"])
if results_df.empty:
    st.error("No results captured during training.")
    st.stop()

# Pick best model by Test R2 (more realistic than Train R2)
best_idx = results_df["Test R2"].idxmax()
best = results_df.iloc[best_idx]

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(f"<div class='metric-card'><h3>🏆 Best Model</h3><h2>{best['Model']}</h2></div>", unsafe_allow_html=True)
with c2:
    st.markdown(f"<div class='metric-card'><h3>📊 Test R²</h3><h2>{best['Test R2']}</h2></div>", unsafe_allow_html=True)
with c3:
    st.markdown(f"<div class='metric-card'><h3>🎯 MAE</h3><h2>{best['MAE']}</h2></div>", unsafe_allow_html=True)

st.markdown("### 📋 Full Model Comparison")
st.dataframe(results_df, use_container_width=True)

fig = px.bar(
    results_df, x="Model", y="Test R2", color="Model",
    title="Model Performance Comparison",
    color_discrete_sequence=px.colors.sequential.Tealgrn
)
st.plotly_chart(fig, use_container_width=True, key="train_model_r2_chart")

# ---------------------------
# Save best model (robust)
# ---------------------------
best_model_name = str(best["Model"]).strip().lower()

# Safe lookup (case-insensitive)
best_model_obj = None
for name, obj in models.items():
    if name.strip().lower() == best_model_name:
        best_model_obj = obj
        break

# Fallback — choose model object by index if lookup fails
if best_model_obj is None:
    try:
        fallback_name = results_df.iloc[best_idx]["Model"]
        best_model_obj = models.get(fallback_name, list(models.values())[0])
    except Exception:
        best_model_obj = list(models.values())[0]

try:
    joblib.dump(best_model_obj, "best_flight_model.pkl")
    # make sure model_columns exists; otherwise save an empty list to avoid crashing
    joblib.dump(model_columns if 'model_columns' in globals() else [], "model_columns.pkl")
    results_df.to_csv("model_results.csv", index=False)

    st.success(f"💾 Best model saved successfully: {best['Model']}")
    st.caption("📁 Files: best_flight_model.pkl • model_columns.pkl • model_results.csv")
except Exception:
    st.error("Failed to save model/files.")
    st.text(traceback.format_exc())
