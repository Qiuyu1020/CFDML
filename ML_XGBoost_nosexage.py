import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import shap
import os
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    accuracy_score, f1_score, confusion_matrix, classification_report
)
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
import joblib
# -------------------- Create output folder --------------------
output_path = r'D:\DESKTOP\CFD_ML\XGBoostplot'
os.makedirs(output_path, exist_ok=True)

# -------------------- Load Data --------------------
train_df = pd.read_csv(r'D:\DESKTOP\CFD_ML\carotid_noagetrain.csv')
test_df = pd.read_csv(r'D:\DESKTOP\CFD_ML\carotid_noagetest.csv')

X_train = train_df.drop('StrokeLabel', axis=1)
y_train = train_df['StrokeLabel']
X_test = test_df.drop('StrokeLabel', axis=1)
y_test = test_df['StrokeLabel']

# -------------------- Feature Scaling --------------------
scaler = StandardScaler()
X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X_train.columns)
X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X_test.columns)

# -------------------- Grid Search for Best XGBoost --------------------
param_grid = {
    'max_depth': [2, 3],
    'learning_rate': [0.05, 0.1],
    'n_estimators': [100],
    'subsample': [0.7],
    'colsample_bytree': [0.5, 0.7],
    'reg_alpha': [1, 5],
    'reg_lambda': [1, 5]
}

grid = GridSearchCV(
    estimator=xgb.XGBClassifier(eval_metric='logloss', random_state=42),
    param_grid=param_grid,
    scoring='roc_auc',
    cv=5,
    verbose=1,
    n_jobs=-1
)

grid.fit(X_train_scaled, y_train)
model = grid.best_estimator_
print("\nBest parameters selected by GridSearchCV:", grid.best_params_)

# -------------------- Predictions --------------------
y_prob = model.predict_proba(X_test_scaled)[:, 1]
y_pred = model.predict(X_test_scaled)

# -------------------- Threshold Sensitivity Plot --------------------
thresholds = np.arange(0.0, 1.01, 0.01)
precision_list, recall_list, f1_list = [], [], []

for t in thresholds:
    pred = (y_prob >= t).astype(int)
    precision_list.append(np.sum((pred == 1) & (y_test == 1)) / max(np.sum(pred == 1), 1))
    recall_list.append(np.sum((pred == 1) & (y_test == 1)) / max(np.sum(y_test == 1), 1))
    f1_list.append(f1_score(y_test, pred))

plt.figure(figsize=(8, 5))
plt.plot(thresholds, precision_list, label='Precision')
plt.plot(thresholds, recall_list, label='Recall')
plt.plot(thresholds, f1_list, label='F1 Score')
plt.xlabel("Threshold")
plt.ylabel("Score")
plt.title("Threshold Sensitivity (Precision / Recall / F1)")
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
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Test Set')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'roc_curve.png'))
plt.show()

# -------------------- Precision-Recall Curve --------------------
precision, recall, _ = precision_recall_curve(y_test, y_prob)
plt.figure()
plt.plot(recall, precision, label="PR Curve")
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'pr_curve.png'))
plt.show()

# -------------------- Confusion Matrix --------------------
final_pred = (y_prob >= 0.5).astype(int)
cm = confusion_matrix(y_test, final_pred)
plt.figure(figsize=(4, 3))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix (threshold=0.5)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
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

# -------------------- Classification Report --------------------
print("Accuracy:", accuracy_score(y_test, final_pred))
print("F1 Score:", f1_score(y_test, final_pred))
print("AUC:", roc_auc)
print("\nClassification Report:\n", classification_report(y_test, final_pred))

# -------------------- SHAP Analysis --------------------
explainer = shap.TreeExplainer(model, feature_perturbation='tree_path_dependent')
shap_values = explainer.shap_values(X_test_scaled)

# Apply sqrt transformation to SHAP values
shap_values_sqrt = np.sign(shap_values) * np.sqrt(np.abs(shap_values))

# SHAP Bar Plot
plt.figure()
shap.summary_plot(
    shap_values_sqrt,
    X_test_scaled,
    plot_type="bar",
    max_display=20,
    show=False
)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'shap_barplot.png'))
plt.close()

# SHAP Beeswarm Plot
plt.figure()
shap.summary_plot(
    shap_values_sqrt,
    X_test_scaled,
    max_display=20,
    show=False
)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'shap_beeswarm.png'))
plt.close()


model_path = os.path.join(output_path, "xgboost_model.pkl")
joblib.dump(model, model_path)
print(f"\nModel saved to: {model_path}")


