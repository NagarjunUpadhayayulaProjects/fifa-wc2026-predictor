# 🏆 FIFA World Cup 2026 — ML Match Predictor & Tournament Simulator

A full end-to-end Data Science project that predicts FIFA World Cup 2026 match outcomes and simulates the tournament using a **Gradient Boosting Classifier** trained on **10,630 real competitive international matches** from 1993–2024.

---

## 📌 Project Overview

This project builds a genuinely predictive ML pipeline — not just a portfolio demo — by applying real-world data science practices including temporal train/test splitting, probability calibration, class imbalance handling, and validation on actual WC 2022 match results.

| Metric | Value |
|--------|-------|
| Training Matches | 10,630 real competitive matches |
| Model | Gradient Boosting Classifier (calibrated) |
| Features | 17 (rankings, form, H2H, goals, venue) |
| Temporal Test Accuracy | 57–61% |
| WC 2022 Real Validation | **45.3%** (random baseline = 33%) |
| Tournament Simulations | 3,000 Monte Carlo runs |

---

## 🗂️ Project Structure

```
fifa-wc2026-predictor/
│
├── Fifa_WC202_app.py                  ← Streamlit web application
├── Fiffa_WC2026_Project_Final.ipynb   ← Full project Jupyter notebook
├── requirements.txt                   ← Python dependencies
├── wc2026_model.pkl                   ← Trained & calibrated ML model
│
├── matches.csv                        ← WC 2026 fixture schedule (104 matches)
├── teams.csv                          ← 48 teams with group assignments
├── host_cities.csv                    ← 16 host cities (USA, Canada, Mexico)
├── tournament_stages.csv              ← 7 tournament stages
│
├── wcmatches.csv                      ← WC historical matches 1930–2022
├── results.csv                        ← International results 1872–2024
└── fifa_ranking-2024-06-20.csv        ← FIFA rankings (June 2024)
```

---

## 🚀 Live Demo

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://nagarjunupadhayayulaprojects-fifa-wc2026-predictor.streamlit.app)

---

## ⚙️ Installation & Setup

### 1. Clone the repository
```bash
git clone https://github.com/NagarjunUpadhayayulaProjects/fifa-wc2026-predictor.git
cd fifa-wc2026-predictor
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the app locally
```bash
streamlit run Fifa_WC202_app.py
```

The app opens at **http://localhost:8501**

---

## 📊 Data Sources

| Dataset | Source | Records |
|---------|--------|---------|
| WC 2026 Fixtures | Manually compiled | 104 matches |
| International Results | Kaggle — martj42 | 49,287 matches |
| FIFA Rankings | Kaggle — cashncarry | 67,472 entries |
| WC Historical Matches | Kaggle — abecklas | 900 matches |

---

## 🧠 ML Pipeline

### Phase 1 — Data Collection & Loading
- 4 WC 2026 CSV files merged into one master dataframe
- 3 external datasets loaded for training

### Phase 2 — Data Mining & EDA
- 104 matches across 16 cities in 3 countries
- 42 confirmed teams across 12 groups
- 32 null team IDs in knockout rounds (expected — TBD teams)

### Phase 3 — Data Cleaning
- Removed duplicates
- Separated group stage (72 matches, clean) from knockout rounds
- Filtered placeholder teams

### Phase 4 — Feature Engineering (17 Features)

| Feature Group | Features |
|---------------|----------|
| FIFA Rankings | `home_rank`, `away_rank`, `ranking_diff`, `strength_diff` |
| Head-to-Head | `h2h_win_rate` (from WC history 1930–2022) |
| Recent Form | `home/away_form_pts`, `form_gf`, `form_ga`, `form_wr` |
| Form Differential | `form_pts_diff`, `form_gf_diff`, `form_ga_diff` |
| Venue | `neutral` |

### Phase 5 — Model Training

```python
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV

# Temporal split — no data leakage
train_df = train_raw[train_raw['date'] < '2019-01-01']  # 7,590 matches
test_df  = train_raw[train_raw['date'] >= '2019-01-01'] # 3,040 matches

# Class weights for imbalance
sample_weights = compute_sample_weight('balanced', y_train)

# Calibrated model
model = CalibratedClassifierCV(GradientBoostingClassifier(...), method='sigmoid')
model.fit(X_train, y_train)
```

### Phase 6 — Model Improvements

| Fix | Impact |
|-----|--------|
| Temporal split (not random) | Honest accuracy — no data leakage |
| Sample weights | Draw recall: 13% → 28% |
| Probability calibration | Brazil 97% → 63% (realistic) |
| 17 features (was 6) | Better form & momentum signals |
| WC 2022 validation | 45.3% on 64 real matches |

### Phase 7 — Predictions & Simulation

```python
# Predict a single match
result = predict_match('Argentina', 'France')
# → Argentina Win: 42.1% | Draw: 21.3% | France Win: 36.6%

# Run tournament simulation
win_probs = simulate_tournament(n_sim=3000)
# → Argentina: 42.8% | France: 16.3% | Belgium: 13.2%
```

---

## 🏆 Tournament Predictions (Top 10)

| Rank | Team | Win Probability |
|------|------|----------------|
| 🥇 | Argentina | 42.8% |
| 🥈 | France | 16.3% |
| 🥉 | Belgium | 13.2% |
| 4 | Brazil | 8.1% |
| 5 | Portugal | 3.8% |
| 6 | England | 3.7% |
| 7 | Netherlands | 3.0% |
| 8 | Spain | 2.3% |
| 9 | Croatia | 1.2% |
| 10 | Morocco | 0.8% |

*Based on 3,000 Monte Carlo simulations using calibrated match probabilities*

---

## 🌐 Streamlit App Features

The app has **5 interactive tabs:**

### ⚽ Tab 1 — Match Predictor
- Select any 2 confirmed teams + venue
- Get Win / Draw / Loss probabilities
- Visual probability bar chart
- H2H stats, form data, FIFA rankings

### 🏆 Tab 2 — Tournament Simulation
- Slider: 500 to 5,000 simulations
- Full Monte Carlo bracket simulation
- Ranked winner probabilities with chart

### 📊 Tab 3 — Group Stage Predictions
- All 72 group stage match predictions
- Filter by group (A through L)
- Download predictions as CSV

### 🗺️ Tab 4 — Tournament Info
- Host cities and match counts
- Matches per stage breakdown
- All 42 confirmed teams by group with rankings

### 📈 Tab 5 — Model Performance
- Training data breakdown by tournament
- Model improvements applied
- Feature importance chart
- Accuracy metrics and limitations

---

## 📉 Model Limitations

- No player-level data (injuries, suspensions, squad depth)
- Draws remain hard to predict — 28% recall
- Knockout rounds use ranking proxy only
- Tournament dynamics (morale, fatigue) are unmodeled
- ~35% of football outcomes are inherently unpredictable

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| Python 3.8+ | Core language |
| Pandas & NumPy | Data processing |
| Scikit-learn | ML modelling |
| Matplotlib | Visualizations |
| Streamlit | Web application |
| Joblib | Model serialization |
| Jupyter Notebook | Development & EDA |

---

## 📁 Notebook Structure

The Jupyter notebook (`Fiffa_WC2026_Project_Final.ipynb`) covers all 9 phases:

1. **Problem Statement** — 4 defined ML objectives
2. **Data Loading** — Load & merge all 7 datasets
3. **Data Mining** — Key findings & patterns
4. **EDA** — 9 visualizations
5. **Data Cleaning** — Duplicates, nulls, placeholders
6. **Feature Engineering** — 17 predictive features
7. **ML Modelling** — 3 models trained & compared
8. **Prediction** — Group stage + tournament simulation
9. **Deployment** — Streamlit app

---

## 🤝 Contributing

Pull requests are welcome. For major changes, please open an issue first.

---

## 👤 Author

**Nagarjun Upadhayayula**
- GitHub: [@NagarjunUpadhayayulaProjects](https://github.com/NagarjunUpadhayayulaProjects)

---

## 📄 License

This project is licensed under the MIT License.

---

*FIFA World Cup 2026 runs June 11 – July 19, 2026 across USA, Canada & Mexico*
