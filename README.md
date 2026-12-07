# SentinelGrid AI – Enterprise Server Failure Prediction (Global Data Centres)

**Student Name:** Abhay | **Course:** Data Science & AI (CountryEdu / Abhishek & Company)  
**Project Question 1:** Predicting Enterprise Server Failure Across Global Data Centers  
**Date:** 2nd December 2026  

> A Supervised Machine Learning + Streamlit application that predicts whether an enterprise server will fail within the next 7 days. Built and benchmarked locally on an 8GB RAM laptop.
> Working link:https://sentinelgrid-aigit-lv5ojjfrdghc8cgbvji8fy.streamlit.app/


---

## 1. Project Summary

1. **Problem Statement:** Across 10 global clients, 5–20 data centres per client, and 5,000+ servers, predict **server failure within the next 7 days** using telemetry metrics including Memory Usage, Disk I/O, Network Latency, Error Logs, and Application Crash Logs.
2. **Dataset:** Sample dataset `enterprise_server_failure_sample.csv` where each row represents a single server with features: `client_id`, `datacentre_id`, `server_id`, `server_model`, `memory_usage`, `disk_io`, `IOPS`, `latency`, `cpu_temp`, `error_log_count_24h`, `app_crash_7d`, `uptime_days`, `maintenance_days_ago`, and target `failure_in_next_7d` (`0`/`1`).
3. **Data Cleaning & Feature Engineering:** Standardized duplicate column names, engineered domain features (`total_iops`, `write_read_ratio`, `resource_pressure`, `maintenance_uptime_ratio`), cyclical sine/cosine time features, missing-value indicator flags, and hardware-relative features (comparing individual server temperature and latency against server-model and data-centre baselines).
4. **Client-Wise Validation (Group Split):** Prevented data leakage and tested cross-client generalization by holding out entire clients (`client_id`) for validation rather than using a random split. Validation set size: **2,014 servers** (1,489 Healthy, 525 Failures).
5. **Model Benchmarking:** Trained and compared **HistGradientBoosting**, **Random Forest**, and **XGBoost**, selecting **HistGradientBoosting** as the production model.
6. **Interactive Streamlit App:** Built a two-tab web interface featuring a **Single Server Live Simulator** and a **Bulk CSV Log Analyzer** (with downloadable prediction reports).
7. **Requirements Met:** Achieved **51.36%** estimated downtime reduction (target: $\ge 40\%$), **13.80 ms/server** prediction speed (target: $< 5\text{ sec}$), and maintained reliable inference with up to **25% missing telemetry logs**.

All visualizations, confusion matrices, and application screenshots are documented in `Enterprise_Server_Failure_Prediction_with_Screenshots.pdf` (16 pages).

---

## 2. Repository Structure

| File | Description |
|------|-------------|
| `enterpriceserverfailprediction.ipynb` | End-to-end Jupyter Notebook for data loading, cleaning, feature engineering, training 3 models, evaluation, and exporting `server_failure_hgb_model.pkl` |
| `server_failure_hgb_model.pkl` | Serialized HistGradientBoosting model, feature list, and training baselines (`joblib`) |
| `app.py` | Streamlit web application for single-server simulation and batch CSV inference using the shared `prepare_features()` pipeline |
| `enterprise_server_failure_sample.csv` | Sample server telemetry dataset used for development and testing (real production / Alibaba LMDI logs were not used) |
| `Enterprise_Server_Failure_Prediction_with_Screenshots.pdf` | Comprehensive 16-page technical report with 13 Streamlit application screenshots |
| `README.md` | Project overview, methodology, benchmark results, and local setup instructions |

---

## 3. Tech Stack & Architecture

* **Python 3 & Jupyter Notebook:** Data preprocessing, experimentation, and reproducible model training
* **pandas & NumPy:** Tabular data manipulation, cleaning, and numerical feature engineering
* **scikit-learn:** `HistGradientBoostingClassifier`, `RandomForestClassifier`, `GroupShuffleSplit`, and evaluation metrics
* **XGBoost:** Gradient boosted tree baseline for performance comparison
* **Streamlit:** Interactive web UI for real-time and batch failure risk scoring
* **joblib:** Model artifact serialization and loading
* **matplotlib:** Exploratory data analysis and performance visualization

**Workflow Architecture:**  
`Phase 1: Offline Training (Jupyter Notebook)` $\rightarrow$ `Model Artifact (.pkl)` $\rightarrow$ `Phase 2: Online Inference (Streamlit App)` $\rightarrow$ `7-Day Risk Score & Alert Status`

---

## 4. Methodology

1. **Schema Standardization:** Unified duplicate column aliases (e.g., `maintenance_days_ago` / `days_since_last_maintenance`).
2. **Temporal Encoding:** Extracted month and day-of-week features along with sine/cosine cyclical transformations.
3. **Domain Feature Engineering:** Computed `total_iops` (`read + write`), `write_read_ratio`, `resource_pressure` (combined memory and disk load), and `maintenance_uptime_ratio`.
4. **Missingness Indicators:** Created explicit binary missing-value flags so the model distinguishes true zero readings from missing sensor logs.
5. **Infrastructure-Relative Context:** Calculated deviations of each server's CPU temperature relative to its `server_model` baseline and network latency relative to its `datacentre_id` baseline.
6. **Group-Based Train/Validation Split:** Held out unseen clients using `GroupShuffleSplit` on `client_id` to simulate onboarding new enterprise clients.
7. **Cost-Based Model Selection:** Evaluated models on both standard classification metrics and estimated operational downtime savings before packaging the best model with `joblib`.
8. **Consistent Inference Pipeline:** Reused the exact `prepare_features()` preprocessing logic inside `app.py` to prevent training-serving skew.

---

## 5. Model Benchmark Results

**Validation Set:** 2,014 servers (525 Failures, 1,489 Healthy)

| Model | ROC-AUC | Failure Recall | Precision | F1 Score | Est. Downtime Reduction | Latency / Server |
|-------|---------|----------------|-----------|----------|-------------------------|------------------|
| **HistGradientBoosting (Selected)** | 0.7468 | **0.6400** | 0.4628 | **0.5372** | **51.36%** | **13.80 ms** |
| Random Forest | 0.7556 | 0.6400 | 0.4615 | 0.5363 | 51.33% | 89.57 ms |
| XGBoost (Baseline) | 0.7465 | 0.6133 | 0.4660 | 0.5296 | 49.27% | 27.15 ms |

### Why HistGradientBoosting Was Selected
* **Best Operational Balance:** Achieved the highest F1 Score (`0.5372`) and highest estimated downtime reduction (`51.36%`).
* **Strong Failure Detection:** Captures **64%** of actual server failures (`Recall = 0.6400`).
* **Low Latency:** Fastest inference speed at **13.80 ms per server**.
* **Native Missing-Value Support:** Handles `NaN` telemetry entries natively without heavy imputation overhead.

### Downtime Reduction Calculation (Report Page 6)
* **Without AI (Reactive):** `(TP + FN) × 4.0 hrs` = `525 × 4.0` = **`2,100.0 hrs`**
* **With AI (Proactive):** `(TP × 0.5) + (FN × 4.0) + (FP × 0.25)` = `(336 × 0.5) + (189 × 4.0) + (390 × 0.25)` = **`1,021.5 hrs`**
* **Estimated Savings:** **`51.36%`** *(Analytical estimate based on assumed operational cost weights: 4.0 hrs emergency outage, 0.5 hrs planned maintenance, and 0.25 hrs false-positive inspection).*

---

## 6. Streamlit Web Application

* **Tab 1 – Simulate Server Telemetry Logs (Single Server):**  
  Configure `client_id`, `datacentre_id`, `server_model`, uptime, maintenance history, and hardware utilization metrics, with an optional toggle to simulate missing telemetry values. Returns **7-Day Failure Risk %**, **HEALTHY / FAILURE ALERT** status, and **inference time** (benchmarked at 47 ms – 3,482 ms across test cases, well below the 5,000 ms limit).
* **Tab 2 – Batch CSV Log Analyzer (Bulk Inference):**  
  Upload a multi-server CSV log file, preview missing values (`None`), run batch predictions (benchmarked at **50 servers in 0.069 seconds**), and export results via the **Download Prediction Report (CSV)** button.

---

## 7. Assignment Requirements Checklist

| Requirement | Benchmark Result | Status |
|-------------|------------------|--------|
| Reduce downtime by at least 40% | **51.36%** estimated downtime reduction | ✅ PASS |
| Generalize across different clients | Evaluated via client-level `GroupShuffleSplit` | ✅ PASS |
| Adapt to new infrastructure | Hardware-relative features & categorical encoding | ⚠️ Partial *(requires further validation on unseen production hardware)* |
| Handle up to 25% missing telemetry logs | Tested with 25% randomly injected missing values | ✅ PASS |
| Prediction speed `< 5 seconds` per server | **4–13.8 ms** single / **0.01–0.02 sec** bulk | ✅ PASS |

---

## 8. Project Scope & Exclusions

As documented on Page 14 of the project report:
* **Synthetic / Sample Data Only:** Evaluated strictly on `enterprise_server_failure_sample.csv`; live enterprise logs or Alibaba LMDI datasets were not used.
* **Local Prototype Environment:** Developed and tested locally on an 8GB RAM laptop without Apache Spark, Hadoop, or cloud cluster deployment.
* **Monolithic Streamlit Prototype:** Built as a self-contained Streamlit app rather than a decoupled React + FastAPI + PostgreSQL production stack with authentication and live monitoring daemons.
* **Analytical Downtime Estimate:** The 51.36% downtime reduction is calculated from assumed maintenance cost weights rather than live production SLA logs.

---

## 9. Future Enhancements

* Decoupled microservice architecture using **React + FastAPI + PostgreSQL**
* Distributed big-data ingestion and training with **Apache Spark** on cloud infrastructure
* **SHAP / Feature Importance** explanations per alert to identify root-cause telemetry spikes
* Automated alerting integrations via **Email, SMS, and Slack**
* Automated **data drift detection** and scheduled model retraining
* **Remaining Useful Life (RUL)** regression and multi-class failure mode classification

---

## 10. Local Setup & Usage

```bash
# 1. Install dependencies
pip install pandas numpy scikit-learn xgboost streamlit joblib matplotlib

# 2. Ensure the following files are in the same working directory:
#    - enterprise_server_failure_sample.csv
#    - enterpriceserverfailprediction.ipynb
#    - app.py

# 3. (Optional) Retrain the model and regenerate server_failure_hgb_model.pkl
jupyter notebook enterpriceserverfailprediction.ipynb

# 4. Launch the Streamlit application
streamlit run app.py
