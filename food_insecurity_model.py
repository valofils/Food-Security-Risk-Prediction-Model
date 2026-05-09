"""
Predictive Model for Food Insecurity Targeting — 3,500 Households
================================================================
Compares Logistic Regression vs Random Forest to predict household
food insecurity risk using HDDS, FCS, and livelihood indicators.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)

# ─────────────────────────────────────────────
# 1. SYNTHETIC DATA GENERATION (mirrors survey)
# ─────────────────────────────────────────────
def generate_survey_data(n=3500):
    """Generate synthetic 3,500-household survey dataset."""
    n_insecure = int(n * 0.45)          # ~45 % food-insecure
    n_secure   = n - n_insecure

    def make_household(n_hh, insecure):
        base_hdds = np.random.normal(4.2 if insecure else 7.8, 1.5, n_hh)
        base_fcs  = np.random.normal(28  if insecure else 53,  10,  n_hh)
        return pd.DataFrame({
            "hdds":              np.clip(base_hdds, 0, 12),
            "fcs":               np.clip(base_fcs,  0, 112),
            "income_usd_month":  np.random.exponential(40 if insecure else 120, n_hh),
            "land_owned_ha":     np.random.exponential(0.3 if insecure else 1.2, n_hh),
            "hh_size":           np.random.randint(3, 10, n_hh),
            "children_under5":   np.random.randint(0, 4, n_hh),
            "female_headed":     np.random.binomial(1, 0.55 if insecure else 0.30, n_hh),
            "displacement":      np.random.binomial(1, 0.40 if insecure else 0.10, n_hh),
            "market_access_km":  np.random.exponential(15 if insecure else 5,  n_hh),
            "drought_exposure":  np.random.uniform(0.4, 1.0, n_hh) if insecure else np.random.uniform(0, 0.6, n_hh),
            "food_insecure":     insecure,
        })

    df = pd.concat([make_household(n_insecure, True),
                    make_household(n_secure,   False)], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    return df

# ─────────────────────────────────────────────
# 2. LOAD & SPLIT
# ─────────────────────────────────────────────
df = generate_survey_data()
features = [c for c in df.columns if c != "food_insecure"]
X, y = df[features], df["food_insecure"].astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"Dataset: {len(df):,} households | "
      f"Food-insecure: {y.mean()*100:.1f}% | "
      f"Train: {len(X_train):,} | Test: {len(X_test):,}")

# ─────────────────────────────────────────────
# 3. MODELS
# ─────────────────────────────────────────────
lr_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf",    LogisticRegression(max_iter=1000, C=0.1, class_weight="balanced", random_state=42))
])
rf_pipe = Pipeline([
    ("clf", RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=5,
        class_weight="balanced", random_state=42, n_jobs=-1
    ))
])

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for name, pipe in [("Logistic Regression", lr_pipe), ("Random Forest", rf_pipe)]:
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
    pipe.fit(X_train, y_train)
    y_pred  = pipe.predict(X_test)
    y_prob  = pipe.predict_proba(X_test)[:, 1]
    acc     = accuracy_score(y_test, y_pred)
    auc     = roc_auc_score(y_test, y_prob)
    cm      = confusion_matrix(y_test, y_pred)
    # Inclusion error = FP / (FP + TN)  — non-insecure wrongly included
    tn, fp, fn, tp = cm.ravel()
    incl_err = fp / (fp + tn) if (fp + tn) > 0 else 0
    print(f"\n{'─'*45}")
    print(f"  {name}")
    print(f"  CV Accuracy : {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")
    print(f"  Test Acc    : {acc*100:.1f}%   AUC: {auc:.3f}")
    print(f"  Inclusion ε : {incl_err*100:.1f}%")
    print(classification_report(y_test, y_pred,
          target_names=["Food-Secure","Food-Insecure"]))

# ─────────────────────────────────────────────
# 4. EVALUATION PLOTS
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.patch.set_facecolor("#0d1117")
for ax in axes:
    ax.set_facecolor("#161b22")

COLORS = {"lr": "#58a6ff", "rf": "#3fb950", "accent": "#f78166"}

# --- ROC curves ---
ax = axes[0]
for name, pipe, color, lbl in [
    ("LR", lr_pipe, COLORS["lr"], "Logistic Regression"),
    ("RF", rf_pipe, COLORS["rf"], "Random Forest"),
]:
    fpr, tpr, _ = roc_curve(y_test, pipe.predict_proba(X_test)[:, 1])
    auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
    ax.plot(fpr, tpr, color=color, lw=2.5, label=f"{lbl} (AUC={auc:.3f})")
ax.plot([0,1],[0,1],"--", color="#484f58", lw=1.5)
ax.set_title("ROC Curve", color="white", fontsize=13, pad=10)
ax.set_xlabel("False Positive Rate", color="#8b949e")
ax.set_ylabel("True Positive Rate", color="#8b949e")
ax.tick_params(colors="#8b949e")
for sp in ax.spines.values(): sp.set_edgecolor("#30363d")
ax.legend(facecolor="#161b22", edgecolor="#30363d", labelcolor="white")

# --- Feature Importance (RF) ---
ax = axes[1]
imp = pd.Series(rf_pipe.named_steps["clf"].feature_importances_, index=features).sort_values()
bars = ax.barh(imp.index, imp.values, color=COLORS["rf"], alpha=0.85)
ax.set_title("Feature Importance (RF)", color="white", fontsize=13, pad=10)
ax.set_xlabel("Importance", color="#8b949e")
ax.tick_params(colors="#8b949e")
for sp in ax.spines.values(): sp.set_edgecolor("#30363d")

# --- Confusion Matrix (RF, best model) ---
ax = axes[2]
cm = confusion_matrix(y_test, rf_pipe.predict(X_test))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=["Secure","Insecure"],
            yticklabels=["Secure","Insecure"],
            linewidths=1, linecolor="#0d1117",
            annot_kws={"color":"white","size":14})
ax.set_title("Confusion Matrix — Random Forest", color="white", fontsize=13, pad=10)
ax.set_xlabel("Predicted", color="#8b949e")
ax.set_ylabel("Actual", color="#8b949e")
ax.tick_params(colors="#8b949e")

plt.suptitle("Food Insecurity Prediction — Model Evaluation", color="white",
             fontsize=16, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("model_evaluation.png", dpi=150, bbox_inches="tight",
            facecolor="#0d1117")
plt.close()
print("\n✓ model_evaluation.png saved")

# ─────────────────────────────────────────────
# 5. TARGETING DASHBOARD DATA EXPORT
# ─────────────────────────────────────────────
df["risk_score"]    = rf_pipe.predict_proba(X)[:, 1]
df["risk_tier"]     = pd.cut(df["risk_score"],
                             bins=[0, 0.35, 0.65, 1.0],
                             labels=["Low","Medium","High"])
df["priority_flag"] = (df["risk_score"] >= 0.65).astype(int)

summary = df.groupby("risk_tier", observed=True).agg(
    households=("risk_score","count"),
    avg_hdds=("hdds","mean"),
    avg_fcs=("fcs","mean"),
    avg_income=("income_usd_month","mean"),
    pct_displaced=("displacement","mean"),
).round(2)
summary["pct_displaced"] = (summary["pct_displaced"] * 100).round(1)
print("\nTargeting Summary by Risk Tier:")
print(summary.to_string())

df.to_csv("household_risk_scores.csv", index=False)
summary.to_csv("targeting_summary.csv")
print("\n✓ household_risk_scores.csv saved")
print("✓ targeting_summary.csv saved")
