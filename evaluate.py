import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path

# -----------------------------------------------
# 0. DYNAMIC DIRECTORY CONFIGURATION
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

# -----------------------------------------------
# 1. COMPONENT LOADING
# -----------------------------------------------
print("[STATUS] Loading system resources...")

try:
    X = np.load(DATA_DIR / "X_pencereli.npy")
    y = np.load(DATA_DIR / "y_pencereli.npy")
    model = joblib.load(MODELS_DIR / "best_model.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
except Exception as e:
    print(f"❌ Error: Could not locate data or models. Details: {e}")
    exit()

# Split test data
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_test_scaled = scaler.transform(X_test)

# -----------------------------------------------
# 2. ANALYSIS
# -----------------------------------------------
print("[STATUS] Performing AI diagnostic tests...")
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]

# -----------------------------------------------
# 3. DASHBOARD GENERATION
# -----------------------------------------------
fig = plt.figure(figsize=(18, 12))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)

# Subplot: ROC Curve
ax1 = fig.add_subplot(gs[0, 0])
fpr, tpr, _ = roc_curve(y_test, y_prob)
ax1.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC: {auc(fpr, tpr):.3f}')
ax1.plot([0, 1], [0, 1], color='navy', linestyle='--')
ax1.set(title='System Diagnostic (ROC)', xlabel='False Positive Rate', ylabel='True Positive Rate')
ax1.legend(loc="lower right")

# Subplot: Precision-Recall
ax2 = fig.add_subplot(gs[0, 1])
p, r, _ = precision_recall_curve(y_test, y_prob)
ax2.plot(r, p, color='seagreen', lw=2)
ax2.set(title='Precision-Recall Trade-off', xlabel='Recall', ylabel='Precision')

# Subplot: Confusion Matrix
ax3 = fig.add_subplot(gs[0, 2])
cm = confusion_matrix(y_test, y_pred)
ConfusionMatrixDisplay(cm, display_labels=['Normal', 'Fall']).plot(cmap='Blues', ax=ax3, colorbar=False)
ax3.set_title('Prediction Error Matrix')

# Subplot: Explainable AI (Feature Importance)
ax4 = fig.add_subplot(gs[1, :])
features = [
    'Mean', 'Std Dev', 'Max', 'Min', 'Range', 'IQR', 'Mean Abs', 'Energy',
    'Skewness', 'Kurtosis', 'Zero Cross', 'RMS', 'P25', 'P75', 'P95',
    'Seg1_Max', 'Seg2_Max', 'Seg3_Max', 'Acc_Diff', 'Jerk_Rate',
    'Dom_Freq', 'Spec_Entropy', 'Freq_Low', 'Freq_High',
    'Peak_Amp', 'Peak_Time', 'Rise_Time', 'Fall_Time'
]
importance = model.feature_importances_
top_idx = np.argsort(importance)[-15:]

ax4.barh([features[i] for i in top_idx], importance[top_idx], color='steelblue')
ax4.set_title('Primary AI Decision Drivers (Top 15 Features)', fontsize=14)
ax4.grid(axis='x', linestyle=':', alpha=0.6)

fig.suptitle('SMART VEST: ADVANCED ANALYTICS DASHBOARD', fontsize=20, fontweight='bold')

# Dynamic Export
final_path = REPORTS_DIR / "AI_Performance_Analytics.png"
plt.savefig(final_path, dpi=300, bbox_inches='tight')
print(f"✅ Success! Detailed analytics report saved at: {final_path}")
plt.show()