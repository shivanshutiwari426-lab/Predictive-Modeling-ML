"""
Bonus: Linear Regression on a continuous target
================================================
The main project (predictive_modeling.py) solves a CLASSIFICATION problem
(malignant vs benign), where accuracy/confusion matrix/ROC curve apply.

Linear Regression instead predicts a continuous number, so it doesn't have
a confusion matrix or ROC curve. This script shows it in its proper setting:
predicting disease progression from the Diabetes dataset (built into
scikit-learn, no download required).
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

sns.set_style("whitegrid")
RANDOM_STATE = 42

data = load_diabetes(as_frame=True)
X = data.data
y = data.target  # quantitative measure of disease progression one year after baseline

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("=" * 60)
print("LINEAR REGRESSION — Diabetes Disease Progression")
print("=" * 60)
print(f"RMSE: {rmse:.4f}")
print(f"MAE:  {mae:.4f}")
print(f"R^2:  {r2:.4f}")

plt.figure(figsize=(7, 6))
plt.scatter(y_test, y_pred, alpha=0.3, s=15)
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
plt.plot(lims, lims, "r--", label="Perfect prediction")
plt.xlabel("Actual disease progression score")
plt.ylabel("Predicted disease progression score")
plt.title(f"Linear Regression: Actual vs Predicted (R² = {r2:.3f})")
plt.legend()
plt.tight_layout()
plt.savefig("/home/claude/linear_regression_actual_vs_predicted.png", dpi=150)
plt.close()
print("Saved: linear_regression_actual_vs_predicted.png")
