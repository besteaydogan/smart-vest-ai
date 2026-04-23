import numpy as np
import sys
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt  # <-- HATA BURADA DÜZELTİLDİ
import joblib

# -----------------------------------------------
# 1. Central Utilities Import
# -----------------------------------------------
try:
    from utils import read_sisfall, apply_butterworth_filter, calculate_vector_magnitude
except ImportError:
    print("❌ [ERROR] 'utils.py' not found. Ensure it is in the project root directory.")
    sys.exit(1)

# -----------------------------------------------
# 2. Basic Feature Extraction
# -----------------------------------------------
def extract_basic_features(accel_f):
    return [
        np.mean(accel_f),          # Mean
        np.std(accel_f),           # Standard Deviation
        np.max(accel_f),           # Maximum
        np.min(accel_f),           # Minimum
        np.max(accel_f) - np.min(accel_f),  # Range
        np.percentile(accel_f, 75) - np.percentile(accel_f, 25),  # IQR
        np.mean(np.abs(accel_f)),  # Mean Absolute
        np.sum(accel_f**2) / len(accel_f),  # Energy
    ]

# -----------------------------------------------
# 3. Dynamic Path Configuration
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "veri"
MODELS_DIR = BASE_DIR / "models"

# Auto-create models directory if missing
MODELS_DIR.mkdir(exist_ok=True)

if not DATA_DIR.exists():
    print(f"❌ [ERROR] Data directory not found at: {DATA_DIR}")
    sys.exit(1)

FS = 200

X = []  # Feature Matrix
y = []  # Labels

print(f"[INFO] Scanning data directory: {DATA_DIR.name}...")

# rglob finds all .txt files regardless of subfolder depth
for file_path in DATA_DIR.rglob("*.txt"):
    file_name = file_path.name
    data = read_sisfall(str(file_path))

    if len(data) == 0:
        continue

    # Signal Processing
    accel   = calculate_vector_magnitude(data)
    accel_f = apply_butterworth_filter(accel, fs=FS)
    features = extract_basic_features(accel_f)

    # Assign labels
    if file_name.startswith('F'):
        X.append(features)
        y.append(1)   # Fall
    elif file_name.startswith('D'):
        X.append(features)
        y.append(0)   # Normal/ADL

X = np.array(X)
y = np.array(y)

print(f"✅ Data processing complete!")
print(f"Total instances:  {len(X)}")
print(f"Fall instances:   {sum(y == 1)}")
print(f"Normal instances: {sum(y == 0)}")
print(f"Feature count:    {X.shape[1]}")

# -----------------------------------------------
# 4. Train / Test Split
# -----------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n[INFO] Training set: {len(X_train)} | Testing set: {len(X_test)}")

# -----------------------------------------------
# 5. Model Training
# -----------------------------------------------
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=10
)

print("[INFO] Training Random Forest Classifier...")
model.fit(X_train, y_train)

# -----------------------------------------------
# 6. Evaluation & Results
# -----------------------------------------------
y_pred = model.predict(X_test)

print("\n========== MODEL PERFORMANCE ==========")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Fall']))

# -----------------------------------------------
# 7. Visualizations
# -----------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.canvas.manager.set_window_title('Basic Model Diagnostics')

# Subplot 1: Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
im = ax1.imshow(cm, cmap='Blues')
ax1.set_xticks([0, 1]); ax1.set_yticks([0, 1])
ax1.set_xticklabels(['Normal', 'Fall']); ax1.set_yticklabels(['Normal', 'Fall'])
ax1.set_xlabel('Predicted Label')
ax1.set_ylabel('True Label')
ax1.set_title('Confusion Matrix')

for i in range(2):
    for j in range(2):
        ax1.text(j, i, str(cm[i, j]), ha='center', va='center',
                 fontsize=16, fontweight='bold',
                 color='white' if cm[i, j] > cm.max()/2 else 'black')
plt.colorbar(im, ax=ax1)

# Subplot 2: Feature Importance
feature_names = ['Mean', 'Std Dev', 'Max', 'Min', 'Range', 'IQR', 'Mean Abs', 'Energy']
importances = model.feature_importances_
colors = ['steelblue' if val < max(importances) else 'darkred' for val in importances]

ax2.barh(feature_names, importances, color=colors)
ax2.set_title('Feature Importance Ranking')
ax2.set_xlabel('Importance Score')
ax2.grid(True, axis='x', linestyle=':', alpha=0.6)

plt.tight_layout()
plt.show()

# -----------------------------------------------
# 8. Save the Model
# -----------------------------------------------
model_export_path = MODELS_DIR / 'basic_fall_model.pkl'
joblib.dump(model, model_export_path)

print(f"\n✅ Pipeline Complete!")
print(f"Model saved to: {model_export_path}")

# Sanity Check
loaded_model = joblib.load(model_export_path)
sanity_predictions = loaded_model.predict(X_test)
print(f"Sanity Check (Correct Predictions): {sum(sanity_predictions == y_test)}/{len(y_test)}")