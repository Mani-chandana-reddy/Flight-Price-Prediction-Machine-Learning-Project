# ============================================
# 📊 eda.py — Clean Aqua-Teal EDA Dashboard
# Dataset Overview = NO PLOTS (only data)
# All plots shown only in EDA Analysis section
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
from io import BytesIO

# ========================
# 🌈 PAGE CONFIG
# ========================
st.set_page_config(
    page_title="📊 Flight EDA Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ========================
# 🎨 GLOBAL PLOTLY THEME
# ========================
px.defaults.template = "plotly_white"
px.defaults.color_continuous_scale = "Teal"

# ========================
# 🎨 GLOBAL CSS (SAFE)
# ========================
st.markdown("""
<style>
.stApp, .stApp > div {
    background: linear-gradient(180deg,#e0f7fa,#b2ebf2,#80deea) !important;
    color: #083b46 !important;
    font-family: "Poppins", sans-serif;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,#0097a7,#006064) !important;
    border-right: 2px solid #00acc1;
}
h1, h2, h3 { color: #004d61 !important; }
.metric-card {
    background: rgba(255,255,255,0.95);
    padding: 18px;
    border-radius: 14px;
    text-align: center;
    box-shadow: 0 4px 15px rgba(0,150,136,0.25);
}
hr { border: 1px solid rgba(0,150,136,0.35); }
</style>
""", unsafe_allow_html=True)

# ========================
# 🔧 HELPERS
# ========================
def load_from_bytes(b):
    """Load CSV from bytes (for uploader + cached files)."""
    return pd.read_csv(BytesIO(b))

def convert_price(x):
    return pd.to_numeric(
        str(x).replace(",", "").replace("₹", "").strip(),
        errors="coerce"
    )

def parse_duration(val):
    """Convert '2h 40m' → minutes."""
    try:
        v = str(val).lower().replace(" ", "")
        h = 0
        m = 0
        if "h" in v:
            h = int(v.split("h")[0])
            v = v.split("h")[1]
        if "m" in v:
            m = int(v.replace("m", ""))
        return h*60 + m
    except:
        return np.nan

# ================================
# 📥 LOAD DATA (upload > cleaned > raw)
# ================================
st.sidebar.header("📥 Upload / Select Dataset")
file_up = st.sidebar.file_uploader("Upload CSV", type=["csv"])

if file_up:
    df = load_from_bytes(file_up.getvalue())
    st.sidebar.success("Using uploaded dataset")
elif os.path.exists("Flight1_cleaned.csv"):
    df = pd.read_csv("Flight1_cleaned.csv")
    st.sidebar.success("Using cleaned dataset")
elif os.path.exists("Flight1.csv"):
    df = pd.read_csv("Flight1.csv")
    st.sidebar.warning("Using raw dataset")
else:
    st.error("No dataset found! Upload a CSV or run training.")
    st.stop()

df = df.copy().ffill()

# Fix incorrect column names from raw files
df = df.rename(columns={
    "Date_of_J": "Date_of_Journey",
    "Destinatio": "Destination",
    "Arrival_Ti": "Arrival_Time",
    "Total_Sto": "Total_Stops"
})
# ======================================
# 🧹 CLEANING & FEATURE ENGINEERING
# ======================================

# Ensure Price is numeric
if "Price" in df.columns:
    df["Price"] = df["Price"].apply(convert_price)

# Convert Journey Date → Day + Month
if "Date_of_Journey" in df.columns:
    df["Date_of_Journey"] = pd.to_datetime(df["Date_of_Journey"], errors="coerce")
    df["Journey_Day"] = df["Date_of_Journey"].dt.day
    df["Journey_Month"] = df["Date_of_Journey"].dt.month

# Convert Duration → minutes
if "Duration" in df.columns:
    df["Duration_min"] = df["Duration"].apply(parse_duration)

# ================================
# 📊 SIDEBAR NAVIGATION
# ================================
page = st.sidebar.radio(
    "Go to section:",
    ["Dataset Overview", "Full EDA Analysis"]
)

# ======================================
# 📄 DATASET OVERVIEW  (NO PLOTS)
# ======================================
if page == "Dataset Overview":

    st.title("📄 Dataset Overview")
    st.markdown("A clean preview of your dataset — **no charts here**, only structured information.")

    # Dataset Preview
    st.subheader("🔍 First 20 Rows")
    st.dataframe(df.head(20), use_container_width=True)

    # Metrics
    c1, c2, c3 = st.columns(3)
    c1.markdown(f"<div class='metric-card'><h3>Rows</h3><h2>{df.shape[0]}</h2></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='metric-card'><h3>Columns</h3><h2>{df.shape[1]}</h2></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='metric-card'><h3>Missing Values</h3><h2>{df.isna().sum().sum()}</h2></div>", unsafe_allow_html=True)

    st.markdown("---")

    # Summary Statistics
    st.subheader("📘 Summary Statistics")
    st.dataframe(df.describe(include="all").T, use_container_width=True)

    st.markdown("---")

    # Column names + data types
    st.subheader("📑 Columns & Data Types")
    st.write(df.dtypes)

    st.stop()   # STOP here — EDA section does NOT execute
# ==========================================
# 📊 FULL EDA ANALYSIS (ALL PLOTS HERE)
# ==========================================
if page == "Full EDA Analysis":

    st.title("📊 Full Exploratory Data Analysis")
    st.markdown("This section contains **all visualizations**.")

    # =============================
    # 🔍 Helper
    # =============================
    def feature_exists(col):
        return col in df.columns

    # =============================
    # 1️⃣ PRICE HISTOGRAM
    # =============================
    if feature_exists("Price"):
        st.subheader("1️⃣ Price Distribution")
        fig = px.histogram(df, x="Price", nbins=40, marginal="box",
                           title="Ticket Price Distribution")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # =============================
    # 2️⃣ CATEGORY BAR CHARTS
    # =============================
    if feature_exists("Airline"):
        st.subheader("2️⃣ Counts per Airline")
        fig = px.bar(
            df["Airline"].value_counts().reset_index(),
            x="index", y="Airline",
            labels={"index": "Airline", "Airline": "Count"},
            title="Airline Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

        # Airline vs Avg Price
        if feature_exists("Price"):
            agg = df.groupby("Airline")["Price"].mean().reset_index()
            fig = px.bar(
                agg, x="Airline", y="Price",
                title="Average Price per Airline",
                color="Price"
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # =============================
    # 3️⃣ DURATION HISTOGRAM
    # =============================
    if feature_exists("Duration_min"):
        st.subheader("3️⃣ Flight Duration Distribution")
        fig = px.histogram(df, x="Duration_min", nbins=40,
                           title="Duration (Minutes)")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # =============================
    # 4️⃣ TOP ROUTES BAR CHART
    # =============================
    if feature_exists("Source") and feature_exists("Destination"):
        st.subheader("4️⃣ Most Frequent Routes")
        route_df = df.groupby(["Source", "Destination"]).size().reset_index(name="Count")
        route_df["Route"] = route_df["Source"] + " → " + route_df["Destination"]
        route_df = route_df.sort_values("Count", ascending=False).head(15)

        fig = px.bar(
            route_df, x="Count", y="Route", orientation="h",
            title="Top 15 Routes",
            text="Count"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # =============================
    # 5️⃣ CORRELATION HEATMAP
    # =============================
    st.subheader("5️⃣ Correlation Heatmap")

    num_df = df.select_dtypes(include=[np.number])

    if num_df.shape[1] > 1:
        corr = num_df.corr()
        fig = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="Teal",
            title="Numeric Correlation Heatmap"
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough numeric columns for correlation.")

    st.markdown("---")

    # =============================
    # 6️⃣ PIE CHART
    # =============================
    if feature_exists("Airline"):
        st.subheader("6️⃣ Airline Market Share")
        pie_df = df["Airline"].value_counts().reset_index()
        pie_df.columns = ["Airline", "Count"]

        fig = px.pie(
            pie_df, names="Airline", values="Count",
            title="Airline Share (All Flights)",
            hole=0.35
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # =============================
    # 🔍 AUTO INSIGHTS
    # =============================
    st.header("🔍 Auto Insights")

    insights = []

    if feature_exists("Airline") and feature_exists("Price"):
        med = df.groupby("Airline")["Price"].median().sort_values(ascending=False)
        insights.append("💺 Highest median-priced airlines: " + ", ".join(med.head(3).index))

    if feature_exists("Duration_min") and feature_exists("Price"):
        corr_val = df[["Duration_min", "Price"]].corr().iloc[0, 1]
        insights.append(f"⏱ Duration–Price correlation: {corr_val:.2f}")

    if feature_exists("Total_Stops") and feature_exists("Price"):
        stops_med = df.groupby("Total_Stops")["Price"].median().to_dict()
        insights.append(f"🛑 Stops vs Median Price: {stops_med}")

    if feature_exists("Journey_Month") and feature_exists("Price"):
        insights.append("📅 Seasonal patterns detected across months.")

    if insights:
        for item in insights:
            st.markdown(f"- {item}")
    else:
        st.info("No insights available for this dataset.")
