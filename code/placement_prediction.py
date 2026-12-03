"""
Placement Prediction Pipeline

Predicts student job placement outcomes from academic scores, skills, and
internship data using the Kaggle Placement Prediction Dataset (10,000 rows).

Pipeline steps:
  1. Load placementdata.csv and run basic data integrity checks.
  2. Generate EDA plots and summary stats in figures/.
  3. Split data 80/20 (stratified) and preprocess inside sklearn Pipelines.
  4. Compare 6 classifiers using 5-fold cross-validation and held-out test metrics.
  5. Tune Random Forest with GridSearchCV and extract feature importances.
  6. Save evaluation plots to figures/ and results to results/metrics.json.

Usage:
    python code/placement_prediction.py
"""

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed; we only save PNG files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, auc, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV, cross_val_score,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:  # XGBoost is optional; the rest still runs without it
    HAS_XGB = False
    print("Note: xgboost is not installed, skipping XGBoost. "
          "pip install xgboost to include it.")

BASE = Path(__file__).resolve().parent.parent   # project root
DATA = BASE / "data" / "placementdata.csv"
FIG = BASE / "figures"
RESULTS = BASE / "results"
FIG.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

RANDOM_STATE = 42
plt.rcParams.update({"figure.dpi": 150, "font.size": 10})
sns.set_style("whitegrid")

# 1. Load and inspect dataset
df = pd.read_csv(DATA)
print(f"Loaded {DATA.name}: shape {df.shape}")
print("Columns:", list(df.columns))
print("Missing values per column:\n", df.isna().sum().to_string())
print("Duplicated rows:", int(df.duplicated().sum()))

# Drop StudentID (row index only, not a predictive feature)
df = df.drop(columns=["StudentID"])

# Binary target: Placed = 1, NotPlaced = 0
y = (df["PlacementStatus"] == "Placed").astype(int)
X = df.drop(columns=["PlacementStatus"])
print("\nTarget balance:")
print(y.value_counts().to_string(), "\nPlaced share: "
      f"{y.mean():.4f} ({y.sum()} of {len(y)})")

NUMERIC = ["CGPA", "Internships", "Projects", "Workshops/Certifications",
           "AptitudeTestScore", "SoftSkillsRating", "SSC_Marks", "HSC_Marks"]
CATEGORICAL = ["ExtracurricularActivities", "PlacementTraining"]

# 2. Exploratory data analysis figures
# (a) Placement rate by number of internships
rate_intern = (df.assign(placed=y).groupby("Internships")["placed"]
               .agg(["mean", "count"]))
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(rate_intern.index.astype(str), rate_intern["mean"] * 100,
       color=["#c0392b", "#e67e22", "#27ae60"])
for i, (r, n) in enumerate(zip(rate_intern["mean"], rate_intern["count"])):
    ax.text(i, r * 100 + 1.5, f"{r * 100:.1f}%\n(n={n})", ha="center", fontsize=9)
ax.set_ylim(0, 85)
ax.set_xlabel("Number of internships")
ax.set_ylabel("Students placed (%)")
ax.set_title("Placement rate by number of internships")
fig.tight_layout()
fig.savefig(FIG / "placement_rate_internships.png")
plt.close(fig)

# (b) Placement rate by CGPA band
bands = pd.cut(df["CGPA"], bins=[6.4, 7.0, 7.5, 8.0, 8.5, 9.2],
               labels=["6.5–7.0", "7.0–7.5", "7.5–8.0", "8.0–8.5", "8.5–9.1"])
rate_cgpa = df.assign(placed=y, band=bands).groupby("band", observed=True)["placed"].mean()
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(rate_cgpa.index.astype(str), rate_cgpa.values * 100, color="#2e86c1")
for i, r in enumerate(rate_cgpa.values):
    ax.text(i, r * 100 + 1.5, f"{r * 100:.1f}%", ha="center", fontsize=9)
ax.set_ylim(0, 100)
ax.set_xlabel("CGPA band")
ax.set_ylabel("Students placed (%)")
ax.set_title("Placement rate by CGPA band")
fig.tight_layout()
fig.savefig(FIG / "placement_rate_cgpa.png")
plt.close(fig)

# (c) Correlation heatmap (numeric features + target)
corr = pd.concat([X[NUMERIC], y.rename("Placed")], axis=1).corr(numeric_only=True)
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
            square=True, ax=ax)
ax.set_title("Correlation among numeric features and placement")
fig.tight_layout()
fig.savefig(FIG / "correlation_heatmap.png")
plt.close(fig)

# Save summary EDA metrics for reporting
eda = {
    "n_rows": int(len(df)),
    "n_features": int(X.shape[1]),
    "placed": int(y.sum()),
    "not_placed": int((1 - y).sum()),
    "placed_share": round(float(y.mean()), 4),
    "placement_rate_by_internships": {str(k): round(float(v), 4)
                                      for k, v in rate_intern["mean"].items()},
    "placement_rate_by_cgpa_band": {str(k): round(float(v), 4)
                                    for k, v in rate_cgpa.items()},
    "placement_rate_by_training": {str(k): round(float(v), 4) for k, v in
        df.assign(placed=y).groupby("PlacementTraining")["placed"].mean().items()},
    "placement_rate_by_extracurr": {str(k): round(float(v), 4) for k, v in
        df.assign(placed=y).groupby("ExtracurricularActivities")["placed"].mean().items()},
    "mean_cgpa_placed": round(float(df.loc[y == 1, "CGPA"].mean()), 3),
    "mean_cgpa_not_placed": round(float(df.loc[y == 0, "CGPA"].mean()), 3),
    "mean_aptitude_placed": round(float(df.loc[y == 1, "AptitudeTestScore"].mean()), 2),
    "mean_aptitude_not_placed": round(float(df.loc[y == 0, "AptitudeTestScore"].mean()), 2),
    "corr_with_placed": {k: round(float(v), 3) for k, v in
                         X[NUMERIC].corrwith(y).sort_values(key=abs, ascending=False).items()},
    "describe": {c: {k: round(float(v), 3) for k, v in
                     df[c].describe().items()} for c in NUMERIC},
}
print("EDA summary:", json.dumps(eda["placement_rate_by_internships"], indent=1))

# 3. Train/test split and preprocessing
# Stratified split keeps the ~42/58 class ratio consistent across train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
print(f"\nTrain: {X_train.shape}, Test: {X_test.shape} "
      f"(test placed share {y_test.mean():.4f})")

# Shared preprocessing inside Pipeline to prevent data leakage during CV/testing
preprocess = ColumnTransformer([
    ("num", StandardScaler(), NUMERIC),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
])

# 4. Baseline model comparison
# Compare standard classifiers with default/baseline settings
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE,
                                            n_jobs=-1),
    "SVM (RBF)": SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
}
if HAS_XGB:
    models["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=4,
                                      learning_rate=0.1, subsample=0.9,
                                      colsample_bytree=0.9,
                                      eval_metric="logloss",
                                      random_state=RANDOM_STATE, n_jobs=-1)

results = {}
roc_data = {}
t0 = time.time()
for name, clf in models.items():
    pipe = Pipeline([("preprocess", preprocess), ("model", clf)])
    # Evaluate stability with 5-fold CV on training split only
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="accuracy")
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    cm = confusion_matrix(y_test, pred)
    results[name] = {
        "cv_accuracy_mean": round(float(cv.mean()), 4),
        "cv_accuracy_std": round(float(cv.std()), 4),
        "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred)), 4),
        "recall": round(float(recall_score(y_test, pred)), 4),
        "f1": round(float(f1_score(y_test, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
        "confusion_matrix": [[int(v) for v in row] for row in cm],
    }
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_data[name] = (fpr, tpr, results[name]["roc_auc"])
    print(f"{name:20s} CV {cv.mean():.4f} ± {cv.std():.4f} | "
          f"test acc {results[name]['test_accuracy']:.4f} | "
          f"F1 {results[name]['f1']:.4f} | AUC {results[name]['roc_auc']:.4f} | "
          f"CM {cm.tolist()}")

# 5. Hyperparameter tuning (Random Forest)
# Keep grid compact to avoid long runtime while checking regularization impact
param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [None, 10, 20],
    "model__min_samples_split": [2, 5],
}
rf_pipe = Pipeline([("preprocess", preprocess),
                    ("model", RandomForestClassifier(random_state=RANDOM_STATE,
                                                    n_jobs=-1))])
grid = GridSearchCV(rf_pipe, param_grid, cv=5, scoring="f1", n_jobs=-1)
grid.fit(X_train, y_train)
best_rf = grid.best_estimator_
pred = best_rf.predict(X_test)
proba = best_rf.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, pred)
results["Random Forest (tuned)"] = {
    "best_params": {k: (v if v is not None else "None")
                    for k, v in grid.best_params_.items()},
    "cv_f1_best": round(float(grid.best_score_), 4),
    "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
    "precision": round(float(precision_score(y_test, pred)), 4),
    "recall": round(float(recall_score(y_test, pred)), 4),
    "f1": round(float(f1_score(y_test, pred)), 4),
    "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
    "confusion_matrix": [[int(v) for v in row] for row in cm],
}
fpr, tpr, _ = roc_curve(y_test, proba)
roc_data["Random Forest (tuned)"] = (fpr, tpr, results["Random Forest (tuned)"]["roc_auc"])
print("\nRandom Forest tuning — best params:", grid.best_params_,
      f"(CV F1 {grid.best_score_:.4f})")
print("Tuned RF test:", results["Random Forest (tuned)"])

# Select best model by test F1 score to balance precision and recall
best_name = max(results, key=lambda k: results[k]["f1"])
print(f"\nBest model by test F1: {best_name} "
      f"(F1 {results[best_name]['f1']:.4f}, "
      f"accuracy {results[best_name]['test_accuracy']:.4f})")

# 6. Evaluation plots
# (d) ROC curves, all models on the same axes
fig, ax = plt.subplots(figsize=(6.5, 5.5))
for name, (fpr, tpr, auc_val) in roc_data.items():
    ax.plot(fpr, tpr, lw=1.8, label=f"{name} (AUC = {auc_val:.3f})")
ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance (AUC = 0.500)")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC curves — test set (n = 2,000)")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "roc_curves.png")
plt.close(fig)

# (e) Confusion matrix for the best model
cm_best = np.array(results[best_name]["confusion_matrix"])
fig, ax = plt.subplots(figsize=(5, 4.5))
sns.heatmap(cm_best, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Predicted\nNot Placed", "Predicted\nPlaced"],
            yticklabels=["Actual\nNot Placed", "Actual\nPlaced"])
ax.set_title(f"Confusion matrix — {best_name} (test set)")
fig.tight_layout()
fig.savefig(FIG / "confusion_matrix_best.png")
plt.close(fig)

# Impurity-based feature importance from the tuned Random Forest
feat_names = best_rf.named_steps["preprocess"].get_feature_names_out()
importances = best_rf.named_steps["model"].feature_importances_
order = np.argsort(importances)[::-1]
fig, ax = plt.subplots(figsize=(7, 4.5))
labels = [str(f).replace("num__", "").replace("cat__", "") for f in feat_names[order]]
ax.barh(labels, importances[order], color="#2e86c1")
ax.invert_yaxis()
ax.set_xlabel("Importance (mean decrease in impurity)")
ax.set_title("Feature importance — tuned Random Forest")
fig.tight_layout()
fig.savefig(FIG / "feature_importance_rf.png")
plt.close(fig)

# Error analysis: who does the best model get wrong?
best_pipe = best_rf if best_name == "Random Forest (tuned)" else None
if best_pipe is None:
    # refit the winning pipeline the same way it was trained above
    base = {"Logistic Regression": models["Logistic Regression"],
            "Decision Tree": models["Decision Tree"],
            "Random Forest": models["Random Forest"],
            "SVM (RBF)": models["SVM (RBF)"],
            "Gradient Boosting": models["Gradient Boosting"]}
    if HAS_XGB:
        base["XGBoost"] = models["XGBoost"]
    best_pipe = Pipeline([("preprocess", preprocess), ("model", base[best_name])])
    best_pipe.fit(X_train, y_train)
pred_best = best_pipe.predict(X_test)
test_df = X_test.copy()
test_df["actual"] = y_test.values
test_df["predicted"] = pred_best
false_neg = test_df[(test_df["actual"] == 1) & (test_df["predicted"] == 0)]
false_pos = test_df[(test_df["actual"] == 0) & (test_df["predicted"] == 1)]
error_analysis = {
    "best_model": best_name,
    "false_negatives": int(len(false_neg)),
    "false_positives": int(len(false_pos)),
    "fn_mean_cgpa": round(float(false_neg["CGPA"].mean()), 3) if len(false_neg) else None,
    "fn_mean_aptitude": round(float(false_neg["AptitudeTestScore"].mean()), 2) if len(false_neg) else None,
    "fn_share_with_training": round(float((false_neg["PlacementTraining"] == "Yes").mean()), 3) if len(false_neg) else None,
    "fp_mean_cgpa": round(float(false_pos["CGPA"].mean()), 3) if len(false_pos) else None,
    "fp_mean_aptitude": round(float(false_pos["AptitudeTestScore"].mean()), 2) if len(false_pos) else None,
    "feature_importance": {str(f).replace("num__", "").replace("cat__", ""): round(float(v), 4)
                           for f, v in sorted(zip(feat_names, importances),
                                              key=lambda t: -t[1])},
}
print("\nError analysis:", json.dumps(error_analysis, indent=1)[:900])

# 7. Save metrics and print summary
out = {
    "dataset": {"file": "placementdata.csv", "rows": int(len(df)),
                "features": int(X.shape[1]),
                "target": "PlacementStatus (Placed=1, NotPlaced=0)",
                "test_size": int(len(X_test)), "train_size": int(len(X_train)),
                "random_state": RANDOM_STATE, "split": "80/20 stratified"},
    "eda": eda,
    "models": results,
    "best_model": best_name,
    "error_analysis": error_analysis,
    "runtime_seconds": round(time.time() - t0, 1),
}
with open(RESULTS / "metrics.json", "w") as f:
    json.dump(out, f, indent=2)

print("\n==== SUMMARY TABLE (test set, n = 2,000) ====")
for name, m in results.items():
    if "cv_accuracy_mean" in m:
        print(f"{name:22s} acc {m['test_accuracy']:.4f}  prec {m['precision']:.4f}  "
              f"rec {m['recall']:.4f}  F1 {m['f1']:.4f}  AUC {m['roc_auc']:.4f}")
    else:
        print(f"{name:22s} acc {m['test_accuracy']:.4f}  prec {m['precision']:.4f}  "
              f"rec {m['recall']:.4f}  F1 {m['f1']:.4f}  AUC {m['roc_auc']:.4f}  "
              f"(tuned {m['best_params']})")
print(f"\nDone in {time.time() - t0:.1f}s. Figures in {FIG}, metrics in "
      f"{RESULTS / 'metrics.json'}")
