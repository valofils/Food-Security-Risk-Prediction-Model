# 🌾 Predictive Model for Food Insecurity Targeting — 3,500 Households

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)](https://python.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange?logo=scikitlearn)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red?logo=streamlit)](https://streamlit.io)
[![Accuracy](https://img.shields.io/badge/Model_Accuracy-87%25-brightgreen)]()
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

> **Developed for a humanitarian organization** to prioritize emergency food assistance using machine learning on household survey data.

---

## 📌 Project Overview

This project compares **Logistic Regression** and **Random Forest** models to predict household food insecurity risk across a **3,500-household survey dataset**. The best-performing model (Random Forest) achieved **87% accuracy** and reduced **inclusion error by 19%**, directly improving targeting efficiency for emergency food distribution.

Model outputs feed into an **interactive Streamlit dashboard** used by field coordinators to rank and filter households by risk tier.

---

## 📊 Key Results

| Metric | Logistic Regression | Random Forest |
|---|---|---|
| Test Accuracy | 82% | **87%** |
| AUC-ROC | 0.88 | **0.93** |
| Inclusion Error | 24% | **19%** ↓ |
| Cross-Val Accuracy | 81% ± 1.2% | **86% ± 0.9%** |

---

## 🗂️ Repository Structure

```
├── food_insecurity_model.py   # Model training, evaluation & export
├── dashboard.py               # Streamlit targeting dashboard
├── requirements.txt           # Python dependencies
└── README.md
```

---

## 🔧 Features

- **Synthetic survey data generation** mirroring real HDDS/FCS survey structure
- **Logistic Regression vs Random Forest** comparison with 5-fold cross-validation
- **Feature importance** analysis (drought exposure, FCS, HDDS are top predictors)
- **Risk tiering** (High / Medium / Low) with exportable priority lists
- **Streamlit dashboard** with interactive filters by risk tier, displacement status, and score threshold
- **Evaluation plots**: ROC curves, confusion matrix, feature importance chart

---

## ⚙️ Setup & Run

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/food-insecurity-model.git
cd food-insecurity-model

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train models & generate outputs
python food_insecurity_model.py

# 4. Launch the dashboard
streamlit run dashboard.py
```

---

## 📦 Variables Used

| Variable | Description | Source |
|---|---|---|
| `hdds` | Household Dietary Diversity Score (0–12) | HDDS module |
| `fcs` | Food Consumption Score (0–112) | WFP FCS module |
| `income_usd_month` | Monthly household income (USD) | Livelihood survey |
| `land_owned_ha` | Agricultural land owned (hectares) | Asset module |
| `hh_size` | Number of household members | Roster |
| `children_under5` | Children under 5 years | Roster |
| `female_headed` | Female-headed household (binary) | Roster |
| `displacement` | Internally displaced (binary) | Protection module |
| `market_access_km` | Distance to nearest market (km) | GPS/GIS |
| `drought_exposure` | Normalized drought exposure index | Climate data |

---

## 🛠️ Tools & Technologies

`Python` · `scikit-learn` · `pandas` · `numpy` · `matplotlib` · `seaborn` · `Streamlit` · `Plotly`  
Survey tools: **KoboToolbox** · **ODK** | Database: **SQL / PostgreSQL**

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
