import streamlit as st
import pandas as pd
import numpy as np
from tsfresh import extract_features
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import pairwise_distances
from prophet import Prophet
import plotly.graph_objects as go
from fpdf import FPDF
from io import BytesIO
import logging

# --------------------------
# Suppress CmdStanPy Info Logs
# --------------------------
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

# --------------------------
# 1️⃣ Data Generation / Upload
# --------------------------
def generate_health_data():
    np.random.seed(42)
    timestamps = pd.date_range(start="2024-01-01", periods=200, freq="D")
    df = pd.DataFrame({
        "timestamp": timestamps,
        "heart_rate": 70 + 10*np.sin(np.linspace(0, 10, 200)) + np.random.normal(0, 2, 200),
        "steps": np.random.randint(2000, 12000, size=200),
        "sleep": 6 + np.random.normal(0, 1, 200)  # in hours
    })
    return df

def load_file(file):
    if file.type == "application/vnd.ms-excel" or file.name.endswith(".xlsx"):
        df = pd.read_excel(file)
    elif file.type == "text/csv" or file.name.endswith(".csv"):
        df = pd.read_csv(file)
    elif file.type == "application/json" or file.name.endswith(".json"):
        df = pd.read_json(file)
    else:
        st.error("Unsupported file format!")
        return None

    # Convert timestamp
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors='coerce')
    
    # Drop rows with missing timestamps
    df = df.dropna(subset=["timestamp"])

    # Ensure numeric columns and fill missing values
    for col in ["heart_rate", "steps", "sleep"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].ffill()  # safe forward-fill

    # Resample to daily frequency if needed
    df = df.set_index("timestamp").resample("D").mean().reset_index()
    return df

# --------------------------
# 2️⃣ Feature Extraction
# --------------------------
def extract_tsfresh_features(df, column):
    try:
        temp_df = df[["timestamp", column]].reset_index().rename(columns={"index": "id"})
        features = extract_features(temp_df, column_id="id", column_sort="timestamp", disable_progressbar=True)
        features.replace([np.inf, -np.inf], 0, inplace=True)
        features.fillna(0, inplace=True)
        return features
    except Exception as e:
        st.warning(f"Feature extraction skipped: {e}")
        return pd.DataFrame()

# --------------------------
# 3️⃣ Clustering + Outlier Detection
# --------------------------
def cluster_features(features, algorithm="kmeans", n_clusters=3, eps=0.5, min_samples=5):
    if features.empty:
        return pd.DataFrame(), None, None, None

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(features)
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    if algorithm == "kmeans":
        n_clusters = min(n_clusters, len(features))
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = model.fit_predict(X_pca)
        centers = model.cluster_centers_
        dists = np.min(pairwise_distances(X_pca, centers), axis=1)
        dist_threshold = np.percentile(dists, 95)
        cluster_anomaly = dists > dist_threshold
    elif algorithm == "dbscan":
        model = DBSCAN(eps=eps, min_samples=min_samples)
        clusters = model.fit_predict(X_pca)
        cluster_anomaly = clusters == -1
        dist_threshold = None
        dists = np.zeros(len(features))
    else:
        clusters = np.zeros(len(features))
        cluster_anomaly = np.zeros(len(features), dtype=bool)
        dist_threshold = None
        dists = np.zeros(len(features))

    cluster_df = pd.DataFrame({
        "PCA1": X_pca[:, 0],
        "PCA2": X_pca[:, 1],
        "Cluster": clusters,
        "Distance": dists,
        "Cluster Anomaly": cluster_anomaly
    })
    return cluster_df, X_pca, clusters, dist_threshold

# --------------------------
# 4️⃣ Prophet + Residual Anomaly Detection
# --------------------------
def detect_anomalies(df, column):
    if len(df) < 2:
        st.warning("Not enough data points for Prophet anomaly detection.")
        return df.copy(), 0

    prophet_df = df.rename(columns={"timestamp": "ds", column: "y"})
    model = Prophet(daily_seasonality=True)
    try:
        model.fit(prophet_df)
    except Exception as e:
        st.warning(f"Prophet fitting failed: {e}")
        return df.copy(), 0

    forecast = model.predict(prophet_df)
    merged = prophet_df.merge(
        forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]],
        on="ds", how="left"
    )
    merged["residual"] = merged["y"] - merged["yhat"]
    threshold = 2 * merged["residual"].std()
    merged["Threshold Anomaly"] = abs(merged["residual"]) > threshold
    merged["Residual Anomaly"] = (merged["y"] < merged["yhat_lower"]) | (merged["y"] > merged["yhat_upper"])
    return merged, threshold

# --------------------------
# 5️⃣ PDF Report Generator
# --------------------------
def create_pdf_report(df, title):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, title, ln=True, align="C")
    pdf.ln(10)
    pdf.set_font("Arial", "", 12)
    for i in range(min(10, len(df))):
        row = df.iloc[i]
        pdf.cell(0, 8, ", ".join([f"{col}: {row[col]}" for col in df.columns]), ln=True)
    pdf_bytes = pdf.output(dest='S').encode('latin1')
    pdf_file = BytesIO(pdf_bytes)
    pdf_file.seek(0)
    return pdf_file

# --------------------------
# 6️⃣ Sleep Formatting (HH:MM)
# --------------------------
def format_sleep_hours(sleep_value):
    if pd.isna(sleep_value):
        sleep_value = 0
    hours = int(sleep_value)
    minutes = int(round((sleep_value - hours) * 60))
    return f"{hours}h {minutes}m"

# --------------------------
# 7️⃣ Analysis Function
# --------------------------
def analyze_data(df, column, title, ylabel, clustering_algo="kmeans", n_clusters=3, eps=0.5, min_samples=5):
    st.subheader(f"📊 {title} Analysis")

    preview_df = df[["timestamp", column]].copy()
    if column == "sleep":
        preview_df[column] = preview_df[column].apply(format_sleep_hours)
    st.markdown(f"<div style='background-color:#FFF0F5;padding:10px;border-radius:10px'><b>{title} Data Preview</b></div>", unsafe_allow_html=True)
    st.dataframe(preview_df.head(5))

    # Trend plot
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["timestamp"], y=df[column], mode="lines", name=column, line=dict(color="#00796B")))
    fig.update_layout(title=f"{title} Trend", xaxis_title="Date", yaxis_title=ylabel)
    st.plotly_chart(fig, use_container_width=True)

    # Feature extraction
    features = extract_tsfresh_features(df, column)
    st.markdown(f"<div style='background-color:#FFF8DC;padding:10px;border-radius:10px'><b>{title} Feature Summary (TSFresh)</b></div>", unsafe_allow_html=True)
    if not features.empty:
        st.dataframe(features.describe())
    else:
        st.warning("No features extracted.")

    # Clustering
    cluster_df, X_pca, clusters, dist_threshold = cluster_features(features, algorithm=clustering_algo,
                                                                   n_clusters=n_clusters, eps=eps, min_samples=min_samples)
    if not cluster_df.empty:
        fig_c = go.Figure()
        normal = cluster_df[~cluster_df["Cluster Anomaly"]]
        anomaly = cluster_df[cluster_df["Cluster Anomaly"]]
        fig_c.add_trace(go.Scatter(x=normal["PCA1"], y=normal["PCA2"], mode="markers", name="Normal", marker=dict(color="green", size=8)))
        fig_c.add_trace(go.Scatter(x=anomaly["PCA1"], y=anomaly["PCA2"], mode="markers", name="Cluster Anomaly",
                                   marker=dict(color="red", size=10),
                                   text=["Cluster Anomaly"]*len(anomaly),
                                   hovertemplate="PCA1: %{x}<br>PCA2: %{y}<br>%{text}<extra></extra>"))
        fig_c.update_layout(title=f"{title} Cluster-Based Anomalies")
        st.plotly_chart(fig_c, use_container_width=True)
    else:
        st.warning("Clustering skipped.")

    # Prophet anomalies
    merged, threshold = detect_anomalies(df, column)

    # Threshold plot
    fig_th = go.Figure()
    fig_th.add_trace(go.Scatter(x=merged["ds"], y=merged["residual"], mode="lines", name="Residual", line=dict(color="purple")))
    fig_th.add_trace(go.Scatter(
        x=merged.loc[merged["Threshold Anomaly"],"ds"],
        y=merged.loc[merged["Threshold Anomaly"],"residual"],
        mode="markers",
        name="Threshold Anomaly",
        marker=dict(color="orange", size=10),
        text=["Threshold Anomaly"]*merged["Threshold Anomaly"].sum(),
        hovertemplate="Date: %{x}<br>Residual: %{y}<br>%{text}<extra></extra>"
    ))
    fig_th.update_layout(title=f"{title} Threshold-Based Anomalies")
    st.plotly_chart(fig_th, use_container_width=True)

    # Residual plot
    fig_res = go.Figure()
    fig_res.add_trace(go.Scatter(x=merged["ds"], y=merged["y"], mode="lines", name="Actual", line=dict(color="blue")))
    fig_res.add_trace(go.Scatter(x=merged["ds"], y=merged["yhat"], mode="lines", name="Forecast", line=dict(color="green")))
    fig_res.add_trace(go.Scatter(
        x=merged.loc[merged["Residual Anomaly"],"ds"],
        y=merged.loc[merged["Residual Anomaly"],"y"],
        mode="markers",
        name="Residual Anomaly",
        marker=dict(color="red", size=10),
        text=["Residual Anomaly"]*merged["Residual Anomaly"].sum(),
        hovertemplate="Date: %{x}<br>Value: %{y}<br>%{text}<extra></extra>"
    ))
    fig_res.update_layout(title=f"{title} Residual-Based Anomalies")
    st.plotly_chart(fig_res, use_container_width=True)

    # Colorful anomaly cards
    col1, col2, col3 = st.columns(3)
    col1.markdown(f"<div style='background-color:#FFD700;padding:15px;border-radius:10px;text-align:center'><h4>🟠 Threshold</h4><h3>{merged['Threshold Anomaly'].sum()}</h3></div>", unsafe_allow_html=True)
    col2.markdown(f"<div style='background-color:#FF4500;padding:15px;border-radius:10px;text-align:center'><h4>🔴 Residual</h4><h3>{merged['Residual Anomaly'].sum()}</h3></div>", unsafe_allow_html=True)
    if not cluster_df.empty:
        col3.markdown(f"<div style='background-color:#1E90FF;padding:15px;border-radius:10px;text-align:center'><h4>🔵 Cluster</h4><h3>{cluster_df['Cluster Anomaly'].sum()}</h3></div>", unsafe_allow_html=True)

    # Download buttons
    download_df = merged.copy()
    download_df["Cluster Anomaly"] = cluster_df["Cluster Anomaly"] if not cluster_df.empty else False
    # CSV
    st.download_button(f"📥 Download {title} Anomalies CSV", download_df.to_csv(index=False), f"{title}_anomalies.csv", key=f"{title}_csv")
    # PDF
    pdf_file = create_pdf_report(download_df, f"{title} Report")
    st.download_button(f"📥 Download {title} Anomalies PDF", pdf_file, f"{title}_report.pdf", key=f"{title}_pdf")

# --------------------------
# 8️⃣ Streamlit Main
# --------------------------
def main():
    st.set_page_config(page_title="FITPLUS HEALTH ANOMALY DETECTION", layout="wide")

    st.sidebar.image("https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcStGFzn8mhAwqeex-7NEGlcYU3ghcgvOUN1cDYTFdzmtzYpc7x0zuy9mE39JUPIiUYcg2E&usqp=CAU", width=150)
    st.sidebar.title("🩺 Dashboard Controls")
    
    st.markdown("<h1 style='text-align: center; color: #4B0082;'>FITPLUS HEALTH ANOMALY DETECTION</h1>", unsafe_allow_html=True)
    
    option = st.sidebar.radio("Data Option:", ["Upload File", "Generate Synthetic Data"])
    if option == "Upload File":
        file = st.sidebar.file_uploader("Upload CSV / JSON / XLSX", type=["csv", "json", "xlsx"])
        if file:
            df = load_file(file)
        else:
            st.warning("Please upload a file or select Generate Synthetic Data.")
            return
    else:
        df = generate_health_data()

    st.sidebar.header("Filters")
    start_date, end_date = st.sidebar.date_input("Select Date Range", [df['timestamp'].min(), df['timestamp'].max()])
    clustering_algo = st.sidebar.selectbox("Select Clustering Algorithm", ["kmeans", "dbscan"])
    n_clusters = st.sidebar.slider("KMeans Clusters", 2, 10, 3)
    eps = st.sidebar.slider("DBSCAN eps", 0.1, 5.0, 0.5)
    min_samples = st.sidebar.slider("DBSCAN min_samples", 2, 20, 5)

    df_filtered = df[(df['timestamp'] >= pd.to_datetime(start_date)) & (df['timestamp'] <= pd.to_datetime(end_date))]

    tab1, tab2, tab3 = st.tabs(["💓 Heart Rate", "😴 Sleep", "🚶 Steps"])
    with tab1:
        analyze_data(df_filtered, "heart_rate", "Heart Rate", "BPM",
                     clustering_algo=clustering_algo, n_clusters=n_clusters, eps=eps, min_samples=min_samples)
    with tab2:
        analyze_data(df_filtered, "sleep", "Sleep Duration", "Hours",
                     clustering_algo=clustering_algo, n_clusters=n_clusters, eps=eps, min_samples=min_samples)
    with tab3:
        analyze_data(df_filtered, "steps", "Steps Count", "Steps",
                     clustering_algo=clustering_algo, n_clusters=n_clusters, eps=eps, min_samples=min_samples)

if __name__ == "__main__":
    main()
