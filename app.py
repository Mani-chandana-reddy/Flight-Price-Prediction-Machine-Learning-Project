# ======================================================================
# ✈️ app.py — Flight Price Prediction Dashboard (Aqua-Teal PRO Edition)
# ======================================================================

import streamlit as st
import pandas as pd
import joblib
import os
import plotly.express as px
import plotly.io as pio
from datetime import datetime, time
import statsmodels.api as sm
import re

# ======================================================================
# 🌈 PAGE CONFIGURATION
# ======================================================================

st.set_page_config(
    page_title="✈️ Flight Price Prediction",
    page_icon="💰",
    layout="wide"
)

# ======================================================================
# 🎨 PLOTLY THEME — AQUA TEAL
# ======================================================================

pio.templates.default = "plotly_white"
pio.templates["plotly_white"].layout.update({
    "paper_bgcolor": "rgba(240,250,252,1)",
    "plot_bgcolor": "rgba(240,250,252,1)",
    "font": {"color": "#083b46", "family": "Poppins"},
    "xaxis": {"gridcolor": "#d4f1f4"},
    "yaxis": {"gridcolor": "#d4f1f4"},
    "title": {"font": {"size": 20, "color": "#00796b"}}
})

# ======================================================================
# 🎨 GLOBAL CSS
# ======================================================================

st.markdown("""
<style>
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0097a7, #006064);
    border-right: 2px solid #00acc1;
}
.metric-card {
    background: rgba(255,255,255,0.9);
    padding: 20px;
    border-radius: 12px;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# ======================================================================
# 🧭 SIDEBAR
# ======================================================================

st.sidebar.image("https://cdn-icons-png.flaticon.com/512/744/744502.png", width=75)
st.sidebar.title("🧭 Navigation")

page = st.sidebar.radio(
    "Go to:",
    ["🏠 Overview", "📊 Dataset Overview", "🔍 EDA", "📈 Model Metrics", "💰 Prediction"]
)

# ======================================================================
# LOAD MODEL + COLUMNS
# ======================================================================

model = joblib.load("best_flight_model.pkl") if os.path.exists("best_flight_model.pkl") else None
model_columns = joblib.load("model_columns.pkl") if os.path.exists("model_columns.pkl") else None

# ======================================================================
# 🏠 OVERVIEW (Enhanced Version)
# ======================================================================
# ======================================================================
# 🏠 OVERVIEW (Enhanced Version)
# ======================================================================

if page == "🏠 Overview":
    st.title("✈️ Flight Price Prediction Dashboard")

    st.markdown("""
    ### 📘 Project Overview  
    Welcome to the **Flight Price Prediction Dashboard**, an end-to-end machine learning system  
    built to analyze, visualize, and predict real-world **flight ticket prices**.

    This dashboard helps you explore:
    - ✈ Price variation across **airlines**
    - 🛫 Influence of **source & destination**
    - ⏱ Impact of **flight duration & times**
    - 🛑 Effect of **number of stops**
    - 📊 Rich visual **EDA**
    - 🤖 Live **ML-powered predictions**
    """)

    st.divider()

    if os.path.exists("Flight1.csv"):
        df = pd.read_csv("Flight1.csv").ffill()

        df["Price"] = (
            df["Price"].astype(str)
            .str.replace("[^0-9]", "", regex=True)
            .astype(float)
        )

        total_flights = df.shape[0]
        unique_airlines = df["Airline"].nunique()
        avg_price = df["Price"].mean()
        max_price = df["Price"].max()
        min_price = df["Price"].min()

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Flights", f"{total_flights:,}")
        c2.metric("Unique Airlines", unique_airlines)
        c3.metric("Avg Ticket Price", f"₹{avg_price:,.0f}")

        c4, c5 = st.columns(2)
        c4.metric("Maximum Ticket Price", f"₹{max_price:,.0f}")
        c5.metric("Minimum Ticket Price", f"₹{min_price:,.0f}")

    # 🚫 Stop rendering anything else (removes Predict button)
    st.stop()
   

# ======================================================================
# 📊 DATASET OVERVIEW  — ENHANCED VERSION
# ======================================================================

elif page == "📊 Dataset Overview":

    st.header("📊 Dataset Overview")

    # Load dataset
    if not os.path.exists("Flight1.csv"):
        st.error("❌ Dataset 'Flight1.csv' not found!")
        st.stop()

    df = pd.read_csv("Flight1.csv").ffill()

    # ------------------------------
    # TOP SUMMARY CARDS
    # ------------------------------
    st.subheader("📌 Dataset Quick Summary")

    total_rows = df.shape[0]
    total_cols = df.shape[1]
    missing_total = df.isna().sum().sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("📄 Total Rows", f"{total_rows:,}")
    c2.metric("📊 Total Columns", f"{total_cols}")
    c3.metric("⚠ Missing Values", f"{missing_total}")

    st.divider()

    # ------------------------------
    # SAMPLE PREVIEW
    # ------------------------------
    st.subheader("🔍 Sample Preview (Top 20 Rows)")
    st.dataframe(df.head(20), use_container_width=True)

    st.divider()

    # ------------------------------
    # SUMMARY STATISTICS
    # ------------------------------
    st.subheader("📘 Summary Statistics (Auto)")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

    # IMPORTANT: STOP EXECUTION HERE
    st.stop()

# ======================================================================
#  EDA
# ======================================================================
elif page == "🔍 EDA":
    st.header("🔍 Exploratory Data Analysis")

    df = pd.read_csv("Flight1.csv").ffill()

    # --------------------------- PREPROCESSING ---------------------------
    df["Price"] = (
        df["Price"].astype(str)
        .str.replace("[^0-9]", "", regex=True)
        .astype(float)
    )

    # Duration → minutes
    def to_min(x):
        try:
            x = x.lower().replace(" ", "")
            h = int(x.split("h")[0]) if "h" in x else 0
            m = int(x.split("m")[0].split("h")[-1]) if "m" in x else 0
            return h * 60 + m
        except:
            return None

    if "Duration" in df.columns:
        df["Duration_min"] = df["Duration"].astype(str).apply(to_min)

    # Extract Journey date components
    if "Date_of_Journey" in df.columns:
        df["Date_of_Journey"] = pd.to_datetime(df["Date_of_Journey"])
        df["Journey_Day"] = df["Date_of_Journey"].dt.day
        df["Journey_Month"] = df["Date_of_Journey"].dt.month
        df["Journey_Year"] = df["Date_of_Journey"].dt.year

    # Convert Dep_Time + Arrival_Time
    def time_to_hour_min(t):
        try:
            dt = pd.to_datetime(t)
            return dt.hour, dt.minute
        except:
            return None, None

    if "Dep_Time" in df.columns:
        df["Dep_Hour"], df["Dep_Min"] = zip(*df["Dep_Time"].apply(time_to_hour_min))

    if "Arrival_Time" in df.columns:
        df["Arr_Hour"], df["Arr_Min"] = zip(*df["Arrival_Time"].apply(time_to_hour_min))

    # Stops map
    stop_map = {"non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3}
    df["Total_Stops"] = df["Total_Stops"].astype(str).str.lower().replace(stop_map)

    # --------------------------- EDA PLOTS ---------------------------
    st.subheader("📌 Price Distribution")
    fig = px.histogram(df, x="Price", nbins=50,
                       color_discrete_sequence=["#00796b"])
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📌 Airline vs Average Price")
    airline_price = df.groupby("Airline")["Price"].mean().reset_index().sort_values("Price")
    fig = px.bar(airline_price, x="Airline", y="Price", text_auto=True,
                 color="Price", color_continuous_scale="teal")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📌 Source Airport Frequency")
    fig = px.pie(df, names="Source", hole=0.4,
                 color_discrete_sequence=px.colors.sequential.Teal)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📌 Destination Airport Frequency")
    fig = px.pie(df, names="Destination", hole=0.4,
                 color_discrete_sequence=px.colors.sequential.Tealgrn)
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📌 Duration vs Price")
    fig = px.scatter(df, x="Duration_min", y="Price", opacity=0.7,
                     trendline="ols", color_discrete_sequence=["#0097a7"])
    st.plotly_chart(fig, use_container_width=True)


    # --------------------------- CORRELATION HEATMAP ---------------------------
    st.subheader("📌 Correlation Heatmap (All Numeric Features)")

    numeric_df = df.select_dtypes(include=["int64", "float64"])
    corr_matrix = numeric_df.corr()

    fig = px.imshow(
        corr_matrix,
        text_auto=True,                      # show values inside
        aspect="auto",
        color_continuous_scale=px.colors.sequential.Teal,  # Teal theme
        labels=dict(color="Correlation"),
    )

    fig.update_layout(
        width=650,      # reduced width
        height=650,     # reduced height
        margin=dict(l=20, r=20, t=40, b=20),
        coloraxis_colorbar=dict(
            title="Corr",
            tickfont=dict(size=9)
        )
    )

    fig.update_xaxes(tickangle=45, tickfont=dict(size=8))
    fig.update_yaxes(tickfont=dict(size=8))

    st.plotly_chart(fig, use_container_width=True)

    st.stop()

# ======================================================================
# 📈 MODEL METRICS
# ======================================================================

elif page == "📈 Model Metrics":
    st.header("📈 Model Metrics")

    if not os.path.exists("model_results.csv"):
        st.error("❌ model_results.csv not found!")
        st.stop()

    results = pd.read_csv("model_results.csv")
    st.dataframe(results, use_container_width=True)

    if "R² Score" in results.columns:
        best = results.loc[results["R² Score"].idxmax()]
        st.success(f"🏆 Best Model: {best['Model']} (R² = {best['R² Score']:.3f})")

    st.plotly_chart(
        px.bar(results, x="Model", y="R² Score", color="Model",
               title="Model Performance Comparison"),
        use_container_width=True
    )
# ======================================================================
# 💰 PREDICTION
# ======================================================================
elif page == "💰 Prediction":
    st.header("💰 Predict Flight Price")

    # Load model safely
    try:
        model = joblib.load("best_flight_model.pkl")
        model_columns = joblib.load("model_columns.pkl")
    except:
        st.error("❌ Model files missing.")
        st.stop()

    # Load dataset for dropdowns
    df_raw = pd.read_csv("Flight1.csv") if os.path.exists("Flight1.csv") else None

    airlines = sorted(df_raw["Airline"].unique()) if df_raw is not None else ["IndiGo", "Air India"]
    sources  = sorted(df_raw["Source"].unique())  if df_raw is not None else ["Delhi", "Mumbai"]
    dests    = sorted(df_raw["Destination"].unique()) if df_raw is not None else ["Cochin", "Delhi"]

    # ----------------------------------------------------------
    # USER INPUTS
    # ----------------------------------------------------------
    col1, col2 = st.columns(2)

    with col1:
        airline = st.selectbox("✈ Airline", airlines)
        source = st.selectbox("🛫 Source", sources)
        stops = st.selectbox("🔁 Stops", ["non-stop", "1 stop", "2 stops", "3 stops"])

    with col2:
        destination = st.selectbox("🛬 Destination", dests)

        journey = st.date_input(
            "📅 Journey Date",
            value=datetime.today(),
            min_value=datetime(2024, 1, 1),
            max_value=datetime(2030, 12, 31),
            format="YYYY/MM/DD"
        )

        # ----------------------------------------------------------
        # FULL TIME DROPDOWN
        # ----------------------------------------------------------
        def generate_time_slots():
            slots = []
            for h in range(24):
                for m in [0, 15, 30, 45]:
                    slots.append(f"{h:02d}:{m:02d}")
            return slots

        time_slots = generate_time_slots()

        dep_str = st.selectbox("🕘 Departure Time", time_slots, index=time_slots.index("09:00"))
        arr_str = st.selectbox("🕛 Arrival Time", time_slots, index=time_slots.index("12:00"))

        dep = datetime.strptime(dep_str, "%H:%M").time()
        arr = datetime.strptime(arr_str, "%H:%M").time()

    # ----------------------------------------------------------
    # VALIDATION #1 : Source == Destination
    # ----------------------------------------------------------
    if source == destination:
        st.error("❌ Invalid Input: Source and Destination cannot be the same.")
        st.stop()

    # ----------------------------------------------------------
    # DURATION CALCULATION
    # ----------------------------------------------------------
    dep_dt = datetime.combine(journey, dep)
    arr_dt = datetime.combine(journey, arr)

    if arr_dt < dep_dt:
        arr_dt += pd.Timedelta(days=1)

    duration = int((arr_dt - dep_dt).total_seconds() / 60)

    # ----------------------------------------------------------
    # VALIDATION #2 : Duration must match realistic range by STOPS
    # ----------------------------------------------------------
    duration_rules = {
        "non-stop": (30, 180),
        "1 stop":   (60, 240),
        "2 stops":  (120, 360),
        "3 stops":  (180, 480)
    }

    min_dur, max_dur = duration_rules[stops]

    if not (min_dur <= duration <= max_dur):
        st.error(
            f"❌ Invalid Duration for **{stops}**.\n\n"
            f"Selected Duration: **{duration} minutes**\n"
            f"Valid Range: **{min_dur} – {max_dur} minutes**"
        )
        st.stop()

    # ----------------------------------------------------------
    # PREPARE INPUT DF
    # ----------------------------------------------------------
    stop_map = {"non-stop": 0, "1 stop": 1, "2 stops": 2, "3 stops": 3}
    stops_val = stop_map.get(stops, 0)

    df_in = pd.DataFrame([{
        "Journey_Day": journey.day,
        "Journey_Month": journey.month,
        "Journey_Year": journey.year,
        "Duration": duration,
        "Total_Stops": stops_val,
        "Dep_Hour": dep.hour,
        "Dep_Min": dep.minute,
        "Arr_Hour": arr.hour,
        "Arr_Min": arr.minute
    }])

    def normalize(x):
        return re.sub(r"[^\w_]", "", x.lower().strip().replace(" ", "_"))

    for prefix, value in [
        ("Airline", airline),
        ("Source", source),
        ("Destination", destination)
    ]:
        target = normalize(f"{prefix}_{value}")
        for col in model_columns:
            if normalize(col) == target:
                df_in[col] = 1

    df_in = df_in.reindex(columns=model_columns, fill_value=0)

    # ----------------------------------------------------------
    # PREDICT BUTTON
    # ----------------------------------------------------------
    if st.button("🔮 Predict"):
        pred = model.predict(df_in)[0]

        st.success(f"Estimated Flight Price: ₹{pred:,.2f}")

        summary_html = f"""
        <html>
        <head>
        <style>
            body {{
                font-family: 'Segoe UI', sans-serif;
            }}
            .summary-box {{
                background-color: #002b28;
                border: 2px solid #1abc9c;
                padding: 22px;
                border-radius: 14px;
                color: #e0f7f4;
                font-size: 18px;
                line-height: 1.8;
            }}
            .summary-title {{
                font-size: 26px;
                font-weight: bold;
                color: #1abc9c;
                margin-bottom: 10px;
            }}
            .label {{
                font-weight: bold;
                color: #b2dfdb;
            }}
        </style>
        </head>

        <body>
        <div class="summary-box">
            <div class="summary-title">🎫 Flight Details Summary</div>

            <span class="label">✈ Airline:</span> {airline}<br>
            <span class="label">🛫 Source:</span> {source}<br>
            <span class="label">🛬 Destination:</span> {destination}<br>
            <span class="label">🔁 Stops:</span> {stops}<br>
            <span class="label">📅 Journey Date:</span> {journey}<br>
            <span class="label">🕘 Departure Time:</span> {dep_str}<br>
            <span class="label">🕛 Arrival Time:</span> {arr_str}<br>
            <span class="label">⏱ Duration:</span> {duration} minutes<br>

            <hr style="border: 1px solid #1abc9c; margin: 14px 0;">
            <h3 style="color:#1abc9c; margin:0;">💰 Predicted Price: ₹{pred:,.2f}</h3>
        </div>
        </body>
        </html>
        """

        # 🔥 Render HTML properly (NO CODE BLOCKS EVER)
        st.components.v1.html(summary_html, height=520)
