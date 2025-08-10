# import pandas as pd
# import xgboost as xgb
# import matplotlib.pyplot as plt
# from sklearn.metrics import (
#     roc_auc_score, roc_curve, precision_recall_curve,
#     accuracy_score, f1_score, confusion_matrix, classification_report
# )
# from sklearn.model_selection import StratifiedKFold, cross_val_predict
# import shap
# import seaborn as sns
# import numpy as np
#
# # Load data
# train_df = pd.read_csv(r'D:\DESKTOP\CFD_ML\carotid_train.csv')
# test_df = pd.read_csv(r'D:\DESKTOP\CFD_ML\carotid_test.csv')
#
# X_train = train_df.drop('StrokeLabel', axis=1)
# y_train = train_df['StrokeLabel']
# X_test = test_df.drop('StrokeLabel', axis=1)
# y_test = test_df['StrokeLabel']
#
# # Train model
# model = xgb.XGBClassifier(eval_metric='logloss', random_state=42)
# model.fit(X_train, y_train)
#
# # Predict probabilities & classes
# y_prob = model.predict_proba(X_test)[:, 1]
# y_pred = model.predict(X_test)
#
# # -------------------- Evaluation --------------------
# # ROC Curve
# fpr, tpr, _ = roc_curve(y_test, y_prob)
# roc_auc = roc_auc_score(y_test, y_prob)
#
# plt.figure()
# plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.2f})')
# plt.plot([0, 1], [0, 1], 'k--', label='Random')
# plt.xlabel('False Positive Rate')
# plt.ylabel('True Positive Rate')
# plt.title('ROC Curve - Test Set')
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()
#
# # Precision-Recall
# precision, recall, _ = precision_recall_curve(y_test, y_prob)
# plt.figure()
# plt.plot(recall, precision, label="PR Curve")
# plt.xlabel('Recall')
# plt.ylabel('Precision')
# plt.title('Precision-Recall Curve')
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()
#
# # Confusion Matrix
# cm = confusion_matrix(y_test, y_pred)
# plt.figure(figsize=(4, 3))
# sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
# plt.title("Confusion Matrix")
# plt.xlabel("Predicted Label")
# plt.ylabel("True Label")
# plt.tight_layout()
# plt.show()
#
# # Prediction probability distribution
# plt.figure()
# plt.hist(y_prob[y_test == 0], bins=20, alpha=0.6, label="Non-Stroke")
# plt.hist(y_prob[y_test == 1], bins=20, alpha=0.6, label="Stroke")
# plt.xlabel("Predicted Stroke Probability")
# plt.ylabel("Count")
# plt.title("Prediction Probability Distribution")
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()
#
# # Classification metrics
# print("Accuracy:", accuracy_score(y_test, y_pred))
# print("F1 Score:", f1_score(y_test, y_pred))
# print("AUC:", roc_auc_score(y_test, y_prob))
# print("\nClassification Report:\n", classification_report(y_test, y_pred))
#
# # -------------------- SHAP Visualization --------------------
# explainer = shap.Explainer(model, X_train)
# shap_values = explainer(X_test)
#
# # Beeswarm Plot: fix size so left特征名不会截断
# plt.figure(figsize=(12, 6))  # 宽度增加
# shap.plots.beeswarm(shap_values, max_display=20)
# plt.tight_layout()
# plt.show()
#
# # SHAP bar plot: mean absolute SHAP values
# shap.summary_plot(shap_values, X_test, plot_type="bar", max_display=20)
#
# # -------------------- Interactive Prediction --------------------
# print("\n Ready for manual prediction. Please enter patient data:")
#
# # 用特征名自动生成输入提示
# feature_names = X_train.columns.tolist()
#
# # 接收用户输入
# user_input = []
# for feat in feature_names:
#     value = float(input(f"Enter value for '{feat}': "))
#     user_input.append(value)
#
# # 转换成模型输入格式（DataFrame，1 行）
# user_df = pd.DataFrame([user_input], columns=feature_names)
#
# # 预测概率
# prob = model.predict_proba(user_df)[0, 1]
# print(f"\n⚠️ Predicted stroke probability: {prob:.4f}")


import pandas as pd
import xgboost as xgb
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import shap
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    accuracy_score, f1_score, confusion_matrix, classification_report
)
from sklearn.model_selection import StratifiedKFold, GridSearchCV

# -------------------- Load Data --------------------
train_df = pd.read_csv(r'D:\DESKTOP\CFD_ML\carotid_train.csv')
test_df = pd.read_csv(r'D:\DESKTOP\CFD_ML\carotid_test.csv')

X_train = train_df.drop('StrokeLabel', axis=1)
y_train = train_df['StrokeLabel']
X_test = test_df.drop('StrokeLabel', axis=1)
y_test = test_df['StrokeLabel']

# -------------------- GridSearchCV 自动调参 --------------------
param_grid = {
    'max_depth': [3, 4, 5],
    'learning_rate': [0.05, 0.1],
    'n_estimators': [100, 200],
    'subsample': [0.8, 1],
    'colsample_bytree': [0.8, 1],
}

grid = GridSearchCV(
    estimator=xgb.XGBClassifier(eval_metric='logloss', random_state=42),
    param_grid=param_grid,
    scoring='roc_auc',
    cv=5,
    verbose=1,
    n_jobs=-1
)
grid.fit(X_train, y_train)
model = grid.best_estimator_
print("\n Best parameters from GridSearchCV:", grid.best_params_)

# -------------------- Predict --------------------
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)  # default 0.5

# -------------------- ana--------------------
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
plt.title("Threshold Sensitivity")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------- ROC Curve --------------------
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = roc_auc_score(y_test, y_prob)

plt.figure()
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve - Test Set')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------- Precision-Recall --------------------
precision, recall, _ = precision_recall_curve(y_test, y_prob)
plt.figure()
plt.plot(recall, precision, label="PR Curve")
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# -------------------- Confusion Matrix --------------------
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4, 3))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title("Confusion Matrix (threshold=0.5)")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.tight_layout()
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
plt.show()

# -------------------- Classification Metrics --------------------
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("AUC:", roc_auc)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------- SHAP Visualization --------------------
explainer = shap.Explainer(model, X_train)
shap_values = explainer(X_test)

plt.figure(figsize=(12, 6))
shap.plots.beeswarm(shap_values, max_display=20)
plt.tight_layout()
plt.show()

shap.summary_plot(shap_values, X_test, plot_type="bar", max_display=20)

# -------------------- Interactive Prediction --------------------
print("\n Ready for manual prediction. Please enter patient data:")
feature_names = X_train.columns.tolist()
user_input = []
for feat in feature_names:
    value = float(input(f"Enter value for '{feat}': "))
    user_input.append(value)

user_df = pd.DataFrame([user_input], columns=feature_names)
user_prob = model.predict_proba(user_df)[0, 1]
print(f"\n\u26a0\ufe0f Predicted stroke probability: {user_prob:.4f}")
