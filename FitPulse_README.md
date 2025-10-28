# 🩺 FitPulse Health Anomaly Detection

### 📊 Overview
**FitPulse** is a health data analytics project designed to detect anomalies in fitness data collected from wearable devices. It analyzes heart rate, step count, and sleep duration to identify abnormal patterns and provide insights into user health trends. The system integrates **data preprocessing, feature extraction, anomaly detection**, and **visualization** through an interactive **Streamlit dashboard**.

---

## 🚀 Features

- 📥 **Data Import** – Supports CSV and JSON fitness data files.
- 🧹 **Data Preprocessing** – Cleans timestamps, handles missing values, and aligns time intervals.
- ⚙️ **Feature Extraction** – Uses **TSFresh** to derive meaningful statistical features from time-series data.
- 📈 **Modeling & Forecasting** – Implements **Facebook Prophet** for trend and seasonality analysis.
- 🤖 **Clustering Models** – Applies **KMeans** and **DBSCAN** to group similar behaviors and detect unusual clusters.
- 🚨 **Anomaly Detection** – Combines **rule-based**, **residual-based**, and **cluster-based** approaches for robust detection.
- 📊 **Visualization** – Generates interactive charts using **Matplotlib** and **Plotly**.
- 🧾 **Dashboard** – Built using **Streamlit** for easy file upload, analysis, and export of anomaly reports (PDF/CSV).

---

## 🧠 System Architecture

1. **Data Source** – Fitness watch exports (CSV/JSON).
2. **Preprocessing Layer** – Cleans, aligns, and fills missing data.
3. **Feature Extraction Layer** – Extracts statistical metrics using TSFresh.
4. **Modeling Layer** – Prophet models time-series patterns and forecasts trends.
5. **Clustering Layer** – Groups similar behavior using KMeans/DBSCAN.
6. **Anomaly Engine** – Detects outliers based on thresholds, model residuals, and clusters.
7. **Visualization Layer** – Displays insights using interactive charts.
8. **Application Layer** – Streamlit dashboard for end-user interaction.

---

## 🧰 Tools & Technologies

| Category | Tools Used |
|-----------|-------------|
| **Programming Language** | Python |
| **Libraries** | Pandas, NumPy, Matplotlib, Plotly, Scikit-learn |
| **Feature Extraction** | TSFresh |
| **Forecasting** | Facebook Prophet |
| **Web App** | Streamlit |
| **Data Formats** | CSV, JSON |
| **Export Formats** | PDF, CSV |

---

## 📂 Project Modules

1. **Data Collection & Preprocessing**
   - Import and clean data.
   - Handle missing timestamps.
   - Resample and align time intervals.

2. **Feature Extraction & Modeling**
   - Use TSFresh for statistical features.
   - Apply Prophet for seasonal trend modeling.
   - Cluster users’ behavior with KMeans/DBSCAN.

3. **Anomaly Detection & Visualization**
   - Rule-based, model-based, and cluster-based methods.
   - Plot results with Matplotlib and Plotly.

4. **Dashboard for Insights**
   - Upload fitness data.
   - Run anomaly detection pipeline.
   - Display and export results.

---

## 📈 Example Use Case

- **Input:** Fitness tracker data (heart rate, steps, sleep).
- **Output:** Interactive dashboard highlighting anomalies such as irregular heart rate spikes or poor sleep patterns.

---

## 🔮 Future Enhancements

In the future, this project can be enhanced with real-time wearable API integration, predictive anomaly alerts using LSTM/GRU models, and personalized health recommendations. Cloud-based scalability and mobile dashboard accessibility will make the system more user-friendly and adaptive to individual needs.

---

## 🧾 Conclusion

FitPulse successfully integrates data science and machine learning to provide a holistic view of personal health data. By identifying anomalies and trends, it empowers users to make informed lifestyle decisions and supports early detection of potential health issues.

---

## 👩‍💻 Author
**Shaik Tasleem Begum**  
📧 Email: shaiktasleem0901@gmail.com  
📍 Hyderabad, Telangana
