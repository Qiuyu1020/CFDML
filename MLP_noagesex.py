import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import os
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve
)
import numpy as np
# -------------------- Create output folder --------------------
output_path = r"D:\DESKTOP\CFD_ML\MLPplot"
os.makedirs(output_path, exist_ok=True)

# -------------------- Load Data --------------------
train_df = pd.read_csv(r"D:\DESKTOP\CFD_ML\carotid_noagetrain.csv")
test_df = pd.read_csv(r"D:\DESKTOP\CFD_ML\carotid_noagetest.csv")

X_train = train_df.drop(columns=["StrokeLabel"])
y_train = train_df["StrokeLabel"]
X_test = test_df.drop(columns=["StrokeLabel"])
y_test = test_df["StrokeLabel"]

# -------------------- Scaling --------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------- Train MLP --------------------
mlp = MLPClassifier(hidden_layer_sizes=(16, 8),
                    activation='relu',
                    solver='adam',
                    max_iter=100,
                    random_state=42)
mlp.fit(X_train_scaled, y_train)

# -------------------- Prediction --------------------
y_pred = mlp.predict(X_test_scaled)
y_prob = mlp.predict_proba(X_test_scaled)[:, 1]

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

# -------------------- ROC Curve --------------------
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {roc_auc:.2f})")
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
precision, recall, _ = precision_recall_curve(y_test, y_prob)
plt.figure()
plt.plot(recall, precision, label="Precision-Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve")
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'pr_curve.png'))
plt.show()

# -------------------- Classification Report --------------------
acc = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("Accuracy:", acc)
print("F1 Score:", f1)
print("\nClassification Report:\n", report)

# -------------------- SHAP --------------------
explainer = shap.KernelExplainer(mlp.predict_proba, X_train_scaled[:100])
shap_values = explainer.shap_values(X_test_scaled[:50])

# Square root transform of SHAP values (class 1 only)
shap_values_class1 = shap_values[1]
shap_values_sqrt = np.sign(shap_values_class1) * np.sqrt(np.abs(shap_values_class1))

# Convert X_test to DataFrame for feature names
X_test_scaled_df = pd.DataFrame(X_test_scaled[:50], columns=X_test.columns)

# SHAP Bar Plot
plt.figure()
shap.summary_plot(
    shap_values_sqrt,
    X_test_scaled_df,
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
    X_test_scaled_df,
    max_display=20,
    show=False
)
plt.tight_layout()
plt.savefig(os.path.join(output_path, 'shap_beeswarm.png'))
plt.close()


