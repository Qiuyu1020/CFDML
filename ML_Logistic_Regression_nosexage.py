import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    accuracy_score, f1_score, confusion_matrix, classification_report
)

# -------------------- Create output folder --------------------
output_path = r"D:\DESKTOP\CFD_ML\LogRegplot"
os.makedirs(output_path, exist_ok=True)

# -------------------- Load Data --------------------
train_df = pd.read_csv(r'D:\DESKTOP\CFD_ML\carotid_noagetrain.csv')
test_df = pd.read_csv(r'D:\DESKTOP\CFD_ML\carotid_noagetest.csv')

X_train = train_df.drop(columns=["StrokeLabel"])
y_train = train_df["StrokeLabel"]
X_test = test_df.drop(columns=["StrokeLabel"])
y_test = test_df["StrokeLabel"]

# -------------------- Logistic Regression + GridSearchCV --------------------
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("logreg", LogisticRegression(solver="liblinear", max_iter=1))
])

param_grid = {
    "logreg__C": [0.01],
    "logreg__penalty": ["l1", "l2"]
}

grid = GridSearchCV(pipe, param_grid, scoring="roc_auc", cv=5, verbose=1, n_jobs=-1)
grid.fit(X_train, y_train)
model = grid.best_estimator_

print("\nBest parameters from GridSearchCV:", grid.best_params_)

# -------------------- Predict --------------------
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

# -------------------- Threshold Sensitivity --------------------
thresholds = np.arange(0.0, 0.1, 0.01)
precision_list, recall_list, f1_list = [], [], []
for t in thresholds:
    pred = (y_prob >= t).astype(int)
    tp = np.sum((pred == 1) & (y_test == 1))
    precision_list.append(tp / max(np.sum(pred == 1), 1))
    recall_list.append(tp / max(np.sum(y_test == 1), 1))
    f1_list.append(f1_score(y_test, pred))

plt.figure(figsize=(8, 5))
plt.plot(thresholds, precision_list, label='Precision')
plt.plot(thresholds, recall_list, label='Recall')
plt.plot(thresholds, f1_list, label='F1 Score')
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Threshold Sensitivity")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'threshold_sensitivity.png'))
plt.show()

# -------------------- ROC Curve --------------------
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = roc_auc_score(y_test, y_prob)

plt.figure()
plt.plot(fpr, tpr, label=f'ROC Curve')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'roc_curve.png'))
plt.show()

# -------------------- Precision-Recall Curve --------------------
precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
plt.figure()
plt.plot(recall_vals, precision_vals, label="PR Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'pr_curve.png'))
plt.show()

# -------------------- Confusion Matrix --------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4, 3))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'confusion_matrix.png'))
plt.show()

# -------------------- Probability Distribution --------------------
plt.figure()
plt.hist(y_prob[y_test == 0], bins=20, alpha=0.6, label="Non-Stroke")
plt.hist(y_prob[y_test == 1], bins=20, alpha=0.6, label="Stroke")
plt.xlabel("Predicted Stroke Probability")
plt.ylabel("Count")
plt.title("Prediction Probability Distribution")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'probability_distribution.png'))
plt.show()

# -------------------- Evaluation --------------------
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("AUC:", roc_auc)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------- Logistic Coefficients Plot --------------------
coefs = model.named_steps['logreg'].coef_[0]
coef_df = pd.DataFrame({
    "Feature": X_train.columns,
    "Coefficient": coefs
}).sort_values(by="Coefficient", ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(data=coef_df, x="Coefficient", y="Feature", palette="coolwarm")
plt.title("Feature Influence (Logistic Regression Coefficients)")
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'logreg_coefficients.png'))
plt.show()

# -------------------- SHAP --------------------
explainer = shap.Explainer(model.named_steps["logreg"], X_train, feature_names=X_train.columns)
shap_values = explainer(X_test)

# SHAP Bar Plot
plt.figure()
shap.summary_plot(shap_values, X_test, plot_type="bar", max_display=20, show=False)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'shap_barplot.png'))
plt.close()

# SHAP Beeswarm Plot
plt.figure()
shap.summary_plot(shap_values, X_test, max_display=20, show=False)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'shap_beeswarm.png'))
plt.close()

# SHAP Force Plot (first sample)
shap.plots.force(shap_values[0], matplotlib=True)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'shap_force_sample0.png'))
plt.close()

# -------------------- Manual Input --------------------
print("\nReady for manual prediction. Please enter patient data:")
feature_names = X_train.columns.tolist()
user_input = []
for feat in feature_names:
    value = float(input(f"Enter value for '{feat}': "))
    user_input.append(value)

user_df = pd.DataFrame([user_input], columns=feature_names)
user_prob = model.predict_proba(user_df)[0, 1]
print(f"\nPredicted stroke probability: {user_prob:.4f}")
