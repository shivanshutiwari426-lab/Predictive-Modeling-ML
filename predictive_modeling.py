"""
Predictive Modeling Using Machine Learning
============================================
Goal: Predict whether a breast tumor is malignant or benign (binary
classification) using patient diagnostic measurements.

Dataset: Wisconsin Breast Cancer Diagnostic dataset (built into scikit-learn,
569 samples, 30 numeric features). No external file needed, fully reproducible.

Models compared:
  1. Logistic Regression  -> the linear model for classification
                              (Linear Regression itself predicts continuous
                              values, not class labels, so its classification
                              counterpart, Logistic Regression, is used here.
                              See regression_bonus.py for a pure Linear
                              Regression example on a continuous target.)
  2. Decision Tree Classifier
  3. Random Forest Classifier

Evaluation:
  - Train/test split (80/20, stratified)
  - Accuracy, Precision, Recall, F1-score
  - Confusion matrices (visualized)
  - ROC curves + AUC (visualized)
  - Feature importance (tree-based models)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)

sns.set_style("whitegrid")
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------------------------
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")  # 0 = malignant, 1 = benign

print("=" * 70)
print("DATASET OVERVIEW")
print("=" * 70)
print(f"Samples: {X.shape[0]}, Features: {X.shape[1]}")
print(f"Class balance:\n{y.value_counts().rename({0:'malignant',1:'benign'})}\n")

# ---------------------------------------------------------------------------
# 2. TRAIN/TEST SPLIT
# ---------------------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)

# Scale features (important for Logistic Regression; harmless for trees)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------------------
# 3. DEFINE MODELS
# ---------------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=6, random_state=RANDOM_STATE),
}

# ---------------------------------------------------------------------------
# 4. TRAIN, PREDICT, EVALUATE
# ---------------------------------------------------------------------------
results = {}

for name, model in models.items():
    if name == "Logistic Regression":
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        y_proba = model.predict_proba(X_test_scaled)[:, 1]
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

    results[name] = {
        "model": model,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
    }

# ---------------------------------------------------------------------------
# 5. PRINT SUMMARY TABLE
# ---------------------------------------------------------------------------
print("=" * 70)
print("MODEL PERFORMANCE SUMMARY")
print("=" * 70)
summary_df = pd.DataFrame({
    name: {
        "Accuracy": f"{r['accuracy']:.4f}",
        "Precision": f"{r['precision']:.4f}",
        "Recall": f"{r['recall']:.4f}",
        "F1-score": f"{r['f1']:.4f}",
    }
    for name, r in results.items()
}).T
print(summary_df.to_string())
print()

for name, r in results.items():
    print("-" * 70)
    print(f"{name} — Classification Report")
    print("-" * 70)
    print(classification_report(y_test, r["y_pred"], target_names=["malignant", "benign"]))

# ---------------------------------------------------------------------------
# 6. VISUALIZE: CONFUSION MATRICES
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (name, r) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, r["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["malignant", "benign"],
                yticklabels=["malignant", "benign"])
    ax.set_title(f"{name}\nAccuracy: {r['accuracy']:.3f}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
plt.tight_layout()
plt.savefig("/home/claude/confusion_matrices.png", dpi=150)
plt.close()
print("Saved: confusion_matrices.png")

# ---------------------------------------------------------------------------
# 7. VISUALIZE: ROC CURVES
# ---------------------------------------------------------------------------
plt.figure(figsize=(7, 6))
for name, r in results.items():
    fpr, tpr, _ = roc_curve(y_test, r["y_proba"])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {roc_auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Model Comparison")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("/home/claude/roc_curves.png", dpi=150)
plt.close()
print("Saved: roc_curves.png")

# ---------------------------------------------------------------------------
# 8. VISUALIZE: FEATURE IMPORTANCE (Random Forest)
# ---------------------------------------------------------------------------
rf_model = results["Random Forest"]["model"]
importances = pd.Series(rf_model.feature_importances_, index=X.columns)
top_features = importances.sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 6))
sns.barplot(x=top_features.values, y=top_features.index, palette="viridis")
plt.title("Top 10 Feature Importances (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("/home/claude/feature_importance.png", dpi=150)
plt.close()
print("Saved: feature_importance.png")

# ---------------------------------------------------------------------------
# 9. VISUALIZE: MODEL ACCURACY COMPARISON BAR CHART
# ---------------------------------------------------------------------------
plt.figure(figsize=(7, 5))
metrics_df = pd.DataFrame({
    name: [r["accuracy"], r["precision"], r["recall"], r["f1"]]
    for name, r in results.items()
}, index=["Accuracy", "Precision", "Recall", "F1"])
metrics_df.T.plot(kind="bar", figsize=(8, 5))
plt.title("Model Comparison Across Metrics")
plt.ylabel("Score")
plt.ylim(0.8, 1.0)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("/home/claude/metrics_comparison.png", dpi=150)
plt.close()
print("Saved: metrics_comparison.png")

print("\nAll done. Best model by accuracy:",
      max(results, key=lambda k: results[k]["accuracy"]))
