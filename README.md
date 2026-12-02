# SentinelGrid AI – Enterprise Server Failure Prediction (Global Data Centres)
**Student Name:** Abhay | **Course:** Data Science & AI (CountryEdu / Abhishek & Company)
**Project Question 1:** Predicting Enterprise Server Failure Across Global Data Centers
**Date:** 2nd December 2026

> 7 din me server fail hoga ya nahi – ye predict karne wala Supervised Machine Learning + Streamlit project. Mere 8GB RAM wale laptop par banaya aur test kiya gaya hai.

---

## 1. Maine Is Project Me Kya-Kya Kiya? (Summary)

Dost, viva / submission me ye 7 line bol dena – sab cover ho jayega:

1.  **Problem samjha:** 10 global clients, har client ke 5-20 data centres, 5000+ servers. Memory, Disk I/O, Network Latency, Error logs, App crash logs se **next 7 days me failure** predict karna hai.
2.  **Sample CSV data liya:** `enterprise_server_failure_sample.csv` – har row = 1 server. Columns: client_id, datacentre_id, server_id, server_model, memory_usage, disk_io, IOPS, latency, cpu_temp, error_log_count_24h, app_crash_7d, uptime_days, maintenance_days_ago, failure_in_next_7d (0/1).
3.  **Data cleaning + Feature Engineering ki:** Same naam wale columns ko standard kiya, total_iops, write_read_ratio, resource_pressure, maintenance_uptime_ratio banaye, month/day + sine-cosine time features, missing-value flag features, hardware-relative features (server ka temp vs us model ka average).
4.  **Client-wise testing ki:** Random split nahi kiya. `client_id` ke hisab se poore client ko validation me roka (Group Split) – taaki naye client par kaam karega ya nahi, ye pata chale. 2014 servers validation me the (1489 Healthy, 525 Failure).
5.  **3 Models compare kiye:** HistGradientBoosting vs Random Forest vs XGBoost. Best – **HistGradientBoosting** ko select kiya.
6.  **Streamlit Web App banayi:** Tab 1 – Single Server Live Simulator, Tab 2 – Bulk CSV Analyzer (50 servers ek saath + Download Report).
7.  **Saari Requirements prove ki:** 51.36% downtime reduction (target 40%), 13.8ms/server prediction (target <5 sec), 25% missing logs par bhi chala.

Yehi tumhara final PDF `Enterprise_Server_Failure_Prediction_with_Screenshots.pdf` (16 pages) me hai.

---

## 2. Project Files – Kya-Kya Banaya

| File | Maine Isse Kya Kiya |
|------|---------------------|
| `enterpriceserverfailprediction.ipynb` | Data loading, cleaning, feature engineering, 3 models ki training, comparison, testing, `server_failure_hgb_model.pkl` banana |
| `server_failure_hgb_model.pkl` | Final HistGradientBoosting model + feature list + training baselines (joblib se save) |
| `app.py` | Streamlit app – single + bulk prediction, `prepare_features()` function me training wali same cleaning |
| `enterprise_server_failure_sample.csv` | Example data – real server / Alibaba LMDI data nahi use kiya, ye baat PDF me clearly likhi hai |
| `Enterprise_Server_Failure_Prediction_with_Screenshots.pdf` | Final report – 16 pages + 13 Streamlit screenshots ke saath |
| `README.md` | Ye file – taaki pata chale tumne kya-kya kara hai |

---

## 3. Tools & Technology – Kya Use Kiya Aur Kyu

* **Python 3 + Jupyter Notebook –** data handling, training, repeatable experiment ke liye
* **pandas + NumPy –** CSV cleaning, maths, structured data ke liye best
* **scikit-learn –** HistGradientBoosting, RandomForest, GroupShuffleSplit, metrics
* **XGBoost –** 3rd model ke taur par baseline comparison ke liye
* **Streamlit –** Bina HTML/React ke Python me hi working web app banane ke liye
* **joblib –** Model package save/load karne ke liye
* **matplotlib –** Graphs / analysis ke liye

**Design:** Phase 1 = Notebook (Offline Training) -> Model Package (.pkl). Phase 2 = Streamlit App (Online Inference) -> Risk Score + Status.

---

## 4. Methodology – Step by Step Maine Kya Kiya

1. CSV load kiya, `maintenance_days_ago` / `days_since_last_maintenance` jaise duplicate naam standard kiye
2. Time features banaye (month, day-of-week + sine/cosine)
3. Domain features: `total_iops = read + write`, `write_read_ratio`, `resource_pressure (memory+disk)`, `maintenance_uptime_ratio`
4. Missing data ke liye alag flag column banaya – taaki model ko pata chale ye value asli zero hai ya missing hai
5. Hardware context: server ka CPU temp vs us `server_model` ka baseline, data centre latency vs us centre ka baseline
6. Client Partition: ek poore client ka data training me dala hi nahi – naye client par test karne ke liye
7. 3 models train kiye, Operational Cost se compare kiya, best ko joblib se pack kiya
8. App me same `prepare_features()` lagaya – taaki training aur prediction me same cleaning ho

---

## 5. Model Results – Kya Mila

Validation – 2014 servers (525 Fail, 1489 Healthy)

| Model | ROC-AUC | Failure Recall | Precision | F1 | Downtime Reduction | Time / Server |
|-------|---------|----------------|-----------|----|-------------------|---------------|
| **HistGradientBoosting (Selected)** | 0.7468 | **0.6400** | 0.4628 | **0.5372** | **51.36%** | **13.80ms** |
| Random Forest | 0.7556 | 0.6400 | 0.4615 | 0.5363 | 51.33% | 89.57ms |
| XGBoost (baseline) | 0.7465 | 0.6133 | 0.4660 | 0.5296 | 49.27% | 27.15ms |

**Maine HistGradientBoosting kyu chuna?**
* Highest F1 (0.5372), Highest downtime saving (51.36%)
* 64% real failures pakad leta hai (Recall 0.64)
* Sabse fast – 13.8ms/server
* NaN (missing) data ko khud handle kar leta hai

**Downtime Formula jo maine use kiya (PDF Page 6):**
* Bina AI: `(TP+FN) x 4.0 hrs` = 525 x 4 = 2100 hrs
* AI ke saath: `(TP x 0.5) + (FN x 4.0) + (FP x 0.25)` = (336×0.5)+(189×4.0)+(390×0.25) = ~1021.5 hrs
* Saving = **51.36%** – Ye live measured nahi hai, assumed cost (Emergency 4hr, Planned 0.5hr, False check 0.25hr) par based estimate hai.

---

## 6. Streamlit App – Kya Banaya

**Tab 1 – Simulate Server Telemetry Logs (Single Server):**
Client, datacentre, server_model, uptime, maintenance input karo. Memory/Disk/CPU values dalo, Missing simulate karne ka option tick karo. Submit par – **7-Day Failure Risk % + HEALTHY / FAILURE ALERT + inference time** milta hai.
*Example Screenshots se:* 97.94% Failure (3482ms), 97.49% Failure (121ms), 16.90% Healthy (58ms), 87.96% Failure (47ms) – sab <5000ms target ke andar.

**Tab 2 – Batch CSV Log Analyzer (Bulk):**
CSV upload karo -> Preview (None = missing dikhega) -> Predict dabao -> Har server ka risk + status. Test me **50 servers in 0.069 seconds** + **Download Prediction Report (CSV)** button.

---

## 7. Requirements – Sab Pass Hue?

| Assignment Requirement | Mera Result | Status |
|------------------------|-------------|--------|
| Downtime me min 40% kami | 51.36% estimated saving | ✅ PASS |
| Different client par kaam kare | Poore client ko validation me roka (Group Split) | ✅ PASS |
| New infrastructure par adapt | Relative features + category handling | ⚠️ Partial – asli naye hardware par aur test chahiye (PDF me likha hai) |
| 25% tak missing logs | 25% randomly missing par test kiya, chal gaya | ✅ PASS |
| Prediction <5 sec / server | 4-13.8ms single, 0.01-0.02 sec bulk (laptop test) | ✅ PASS |

---

## 8. Maine Kya Nahi Kiya? (Honest Exclusions – Viva Me Puchte Hai)

Ye PDF ke Page 14 me clearly likha hai, taaki examiner galat na samjhe:

* Real-time server data, Alibaba LMDI, big-data use nahi kiya – sirf example CSV
* Apache Spark / Hadoop, cloud deployment nahi kiya – 8GB laptop par local test hai
* React front-end, FastAPI, PostgreSQL, login/security, monitoring nahi banaya – Streamlit hi front-end + inference dono hai
* Downtime 51.36% live nap hua nahi hai, assumed cost se estimate hai

---

## 9. Future Me Kya Kar Sakte Hai

React + FastAPI + PostgreSQL, Cloud + Spark (bade data par), kaunsi value ne risk badhaya (Explainability), Email/SMS/Slack alert, Drift detection + re-training, Remaining life + failure reason prediction.

---

## 10. Kaise Chalaye (Mere Laptop Par Test Kiya Hua)

```bash
pip install pandas numpy scikit-learn xgboost streamlit joblib matplotlib

# Sab files ek hi folder me rakho:
# enterprise_server_failure_sample.csv
# enterpriceserverfailprediction.ipynb
# app.py

# 1. Model dobara train karna ho to:
# enterpriceserverfailprediction.ipynb ke saare cells chalao -> server_failure_hgb_model.pkl ban jayega

# 2. App chalana ho to:
streamlit run app.py
```

Links (submit karne se pehle dalna mat bhulna):
* Streamlit Cloud Link: [Insert Streamlit Community Cloud link]
* GitHub Repo + Notebook: [Insert GitHub link]
* Demo Video: [Insert Google Drive / Loom link]

---

## 11. References

scikit-learn, XGBoost, Streamlit, joblib docs + Assignment brief – Data Science & AI Question 1 (CountryEdu / Abhishek & Company).

**Statement:** Ye project Abhay ne khud apne computer (8GB RAM) par banaya aur test kiya hai. Ye deployed solution ya real global data centre par performance ka daava nahi hai – local prototype + test hai.

