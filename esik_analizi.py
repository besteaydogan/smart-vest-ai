import os
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import train_test_split

# -----------------------------------------------
# 0. DYNAMIC PATH CONFIGURATION
# -----------------------------------------------
# Automatically detects the project root folder
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Create directories if they don't exist
for folder in [DATA_DIR, MODELS_DIR, REPORTS_DIR]:
    folder.mkdir(exist_ok=True)

# -----------------------------------------------
# 1. DATA AND MODEL LOADING
# -----------------------------------------------
print("[INFO] Loading system components...")

try:
    X = np.load(DATA_DIR / "X_pencereli.npy")
    y = np.load(DATA_DIR / "y_pencereli.npy")
    scaler = joblib.load(MODELS_DIR / 'scaler.pkl')
    model = joblib.load(MODELS_DIR / 'best_model.pkl')
except FileNotFoundError as e:
    print(f"❌ FATAL ERROR: Required files missing in {DATA_DIR} or {MODELS_DIR}!")
    print(f"Details: {e}")
    exit()

# Split test set
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# -----------------------------------------------
# 2. EVALUATION & CALCULATIONS
# -----------------------------------------------
print("[INFO] Calculating AI confidence scores...")
X_test_scaled = scaler.transform(X_test)
y_scores = model.predict_proba(X_test_scaled)[:, 1]

# Calculate metrics across all thresholds
precision, recall, thresholds = precision_recall_curve(y_test, y_scores)

# -----------------------------------------------
# 3. VISUALIZATION AND REPORTING
# -----------------------------------------------
plt.figure(figsize=(12, 7))

plt.plot(thresholds, precision[:-1], color='dodgerblue', linestyle='--',
         label="Precision (False Alarm Prevention)", linewidth=2)
plt.plot(thresholds, recall[:-1], color='seagreen', linestyle='-',
         label="Recall (Safety/Sensitivity)", linewidth=2)

# Mark the operational threshold
DEPLOYMENT_THRESHOLD = 0.70
plt.axvline(x=DEPLOYMENT_THRESHOLD, color='firebrick', linestyle=':',
            label=f'Deployment Threshold ({DEPLOYMENT_THRESHOLD*100}%)', lw=2)

# Professional Formatting
plt.title("SMART VEST: AI DECISION ANALYSIS", fontsize=14, fontweight='bold')
plt.xlabel("Confidence Level", fontsize=11)
plt.ylabel("Metric Score", fontsize=11)
plt.legend(loc="lower left", frameon=True)
plt.grid(True, which='both', linestyle=':', alpha=0.6)
plt.tight_layout()

# Dynamic Saving
report_path = REPORTS_DIR / 'Threshold_Optimization_Report.png'
plt.savefig(report_path, dpi=300)

print(f"\n✅ SUCCESS!")
print(f"📍 Report saved to: {report_path}")
print(f"📍 Deployment Threshold set at: {DEPLOYMENT_THRESHOLD}")

plt.show()