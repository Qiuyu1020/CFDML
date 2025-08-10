import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, GlobalAveragePooling1D, Dense, Dropout, Reshape
from tensorflow.keras.optimizers import Adam
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve,
    accuracy_score, f1_score, confusion_matrix, classification_report
)
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# -------------------- Create output folder --------------------
output_path = r"D:\DESKTOP\CFD_ML\CNN1DPlot"
os.makedirs(output_path, exist_ok=True)

# -------------------- Load Data --------------------
df_train = pd.read_csv(r'D:\DESKTOP\CFD_ML\carotid_train.csv')
df_test = pd.read_csv(r'D:\DESKTOP\CFD_ML\carotid_test.csv')

X_train = df_train.drop(columns=["StrokeLabel"])
y_train = df_train["StrokeLabel"]
X_test = df_test.drop(columns=["StrokeLabel"])
y_test = df_test["StrokeLabel"]

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Reshape for 1D CNN [samples, timesteps, features] => [N, D, 1]
X_train_reshaped = X_train_scaled.reshape(X_train_scaled.shape[0], X_train_scaled.shape[1], 1)
X_test_reshaped = X_test_scaled.reshape(X_test_scaled.shape[0], X_test_scaled.shape[1], 1)

# -------------------- Build 1D CNN --------------------
model = Sequential([
    Conv1D(filters=32, kernel_size=3, activation='relu', input_shape=(X_train_reshaped.shape[1], 1)),
    Dropout(0.2),
    Conv1D(filters=16, kernel_size=3, activation='relu'),
    GlobalAveragePooling1D(),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer=Adam(learning_rate=0.001),
              loss='binary_crossentropy',
              metrics=['accuracy'])

model.fit(X_train_reshaped, y_train, epochs=100, batch_size=32,
          validation_data=(X_test_reshaped, y_test), verbose=0)

# -------------------- Predict --------------------
y_prob = model.predict(X_test_reshaped).flatten()
y_pred = (y_prob >= 0.5).astype(int)

# -------------------- Threshold Sensitivity --------------------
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
plt.savefig(os.path.join(output_path, 'threshold_sensitivity.png'))
plt.show()

# -------------------- ROC Curve --------------------
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = roc_auc_score(y_test, y_prob)

plt.figure()
plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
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

# -------------------- Classification Report --------------------
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred))
print("AUC:", roc_auc)
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------- SHAP Explanation --------------------
explainer = shap.Explainer(lambda x: model.predict(x.reshape((x.shape[0], x.shape[1], 1))), X_train_scaled[:100])
shap_values = explainer(X_test_scaled[:50])
X_test_df = pd.DataFrame(X_test_scaled[:50], columns=X_test.columns)

plt.figure()
shap.summary_plot(shap_values.values, X_test_df, plot_type="bar", max_display=20, show=False)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'shap_barplot.png'))
plt.close()

plt.figure()
shap.summary_plot(shap_values.values, X_test_df, max_display=20, show=False)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'shap_beeswarm.png'))
plt.close()

# -------------------- Manual Prediction --------------------
print("\nReady for manual prediction. Please enter patient data:")
feature_names = X_train.columns.tolist()
user_input = []
for feat in feature_names:
    value = float(input(f"Enter value for '{feat}': "))
    user_input.append(value)

user_df = pd.DataFrame([user_input], columns=feature_names)
user_scaled = scaler.transform(user_df)
user_reshaped = user_scaled.reshape((1, X_train_scaled.shape[1], 1))
user_prob = model.predict(user_reshaped)[0][0]
print(f"\nPredicted stroke probability: {user_prob:.4f}")