import numpy as np
import os
import sys
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib

# -----------------------------------------------
# 1. Central Utilities Import
# -----------------------------------------------
try:
    from utils import read_sisfall, apply_butterworth_filter, calculate_vector_magnitude
except ImportError:
    print("❌ [ERROR] 'utils.py' not found. Please ensure it is in the project root.")
    sys.exit(1)

# -----------------------------------------------
# 1.5. Dynamic Directory Setup
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "veri"
MODELS_DIR = BASE_DIR / "models"

# Create models folder if it doesn't exist
MODELS_DIR.mkdir(exist_ok=True)

if not DATA_DIR.exists():
    print(f"❌ [ERROR] Data directory not found at: {DATA_DIR}")
    sys.exit(1)

# -----------------------------------------------
# 2. Advanced Feature Extraction (19 Features)
# -----------------------------------------------
def extract_features_v2(accel_f):
    """Extracts 19 statistical and structural features for the ML models."""
    mean_val = float(np.mean(accel_f))
    std_val  = float(np.std(accel_f)) + 1e-10  # Prevent division by zero
    max_val  = float(np.max(accel_f))
    min_val  = float(np.min(accel_f))
    range_val= max_val - min_val
    iqr_val  = float(np.percentile(accel_f, 75) - np.percentile(accel_f, 25))
    mean_abs = float(np.mean(np.abs(accel_f)))
    energy   = float(np.sum(accel_f**2) / len(accel_f))

    skewness = float(np.mean((accel_f - mean_val)**3) / (std_val**3))
    kurtosis = float(np.mean((accel_f - mean_val)**4) / (std_val**4))
    zero_crossings = float(np.sum(np.diff(np.sign(accel_f)) != 0))
    rms_val  = float(np.sqrt(np.mean(accel_f**2)))
    p25      = float(np.percentile(accel_f, 25))
    p75      = float(np.percentile(accel_f, 75))
    p95      = float(np.percentile(accel_f, 95))

    segment = len(accel_f) // 3
    max1 = float(np.max(np.abs(accel_f[:segment])))
    max2 = float(np.max(np.abs(accel_f[segment:2*segment])))
    max3 = float(np.max(np.abs(accel_f[2*segment:])))

    diff_std = float(np.std(np.diff(accel_f)))

    return [
        mean_val, std_val, max_val, min_val, range_val, iqr_val, mean_abs, energy,
        skewness, kurtosis, zero_crossings, rms_val,
        p25, p75, p95,
        max1, max2, max3,
        diff_std
    ]

# -----------------------------------------------
# 3. Read All Subjects and Build Dataset
# -----------------------------------------------
print("[INFO] Reading files and extracting features. This may take a moment...")
fs = 200
X, y = [], []
subject_set = set()

# Recursively find all .txt files
all_files = list(DATA_DIR.rglob("*.txt"))

for file_path in all_files:
    file_name = file_path.name

    # Process only Fall (F) and ADL/Normal (D) files
    if not (file_name.startswith('F') or file_name.startswith('D')):
        continue

    # Extract subject ID (e.g., SA01)
    if "_SA" in file_name:
        subject_id = file_name.split('_')[1]
        subject_set.add(subject_id)

    data = read_sisfall(str(file_path))
    if len(data) < 50:
        continue

    # Signal Processing Pipeline
    accel   = calculate_vector_magnitude(data)
    accel_f = apply_butterworth_filter(accel, fs=fs)
    features = extract_features_v2(accel_f)

    # Label assignment: Fall -> 1, Normal -> 0
    if file_name.startswith('F'):
        X.append(features)
        y.append(1)
    elif file_name.startswith('D'):
        X.append(features)
        y.append(0)

X = np.array(X)
y = np.array(y)

print(f"\n✅ Dataset successfully built!")
print(f"Total subjects processed: {len(subject_set)}")
print(f"Total samples:            {len(X)}")
print(f"Fall instances:           {sum(y == 1)}")
print(f"Normal instances:         {sum(y == 0)}")
print(f"Number of features:       {X.shape[1]}")

# -----------------------------------------------
# 4. Train / Test Split & Scaling
# -----------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Standardize features (crucial for SVM)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

# -----------------------------------------------
# 5. Train and Compare Models
# -----------------------------------------------
models = {
    'Random Forest':     RandomForestClassifier(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM':               SVC(kernel='rbf', probability=True, random_state=42)
}

print("\n========== MODEL COMPARISON ==========")
results = {}

for name, model in models.items():
    if name == 'SVM':
        model.fit(X_train_s, y_train)
        score = model.score(X_test_s, y_test) * 100
        cv_score = cross_val_score(model, X_train_s, y_train, cv=5).mean() * 100
    else:
        model.fit(X_train, y_train)
        score = model.score(X_test, y_test) * 100
        cv_score = cross_val_score(model, X_train, y_train, cv=5).mean() * 100

    results[name] = {'test': score, 'cv': cv_score}
    print(f"{name:25} Test Acc: {score:.1f}%   CV Acc: {cv_score:.1f}%")

# -----------------------------------------------
# 6. Hardware Lock: Random Forest Selection
# -----------------------------------------------
# We intentionally bypass automatic selection to lock in Random Forest.
# RF is optimal for edge devices (ESP32) due to low inference latency and C++ porting ease.
hardware_model_name = 'Random Forest'
final_model = models[hardware_model_name]

y_pred = final_model.predict(X_test)

print(f"\n========== HARDWARE MODEL EXPORT ({hardware_model_name.upper()}) ==========")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Fall']))

# -----------------------------------------------
# 7. Visualization
# -----------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.canvas.manager.set_window_title('AI Model Evaluation')

names = list(results.keys())
test_scores = [results[i]['test'] for i in names]
cv_scores   = [results[i]['cv']   for i in names]

x = np.arange(len(names))
width = 0.35

ax1.bar(x - width/2, test_scores, width, label='Test Accuracy', color='steelblue')
ax1.bar(x + width/2, cv_scores,   width, label='CV Accuracy',   color='darkorange')
ax1.set_xticks(x)
ax1.set_xticklabels(names, rotation=10, fontweight='bold')
ax1.set_ylabel('Accuracy (%)')
ax1.set_title('Cross-Validation Performance')
ax1.set_ylim([80, 100])
ax1.legend()
ax1.grid(True, axis='y', linestyle=':', alpha=0.7)

for i, (t, c) in enumerate(zip(test_scores, cv_scores)):
    ax1.text(i - width/2, t + 0.3, f'{t:.1f}%', ha='center', fontsize=9, fontweight='bold')
    ax1.text(i + width/2, c + 0.3, f'{c:.1f}%', ha='center', fontsize=9, fontweight='bold')

cm = confusion_matrix(y_test, y_pred)
im = ax2.imshow(cm, cmap='Blues')
ax2.set_xticks([0, 1])
ax2.set_yticks([0, 1])
ax2.set_xticklabels(['Normal', 'Fall'])
ax2.set_yticklabels(['Normal', 'Fall'])
ax2.set_xlabel('Predicted Event')
ax2.set_ylabel('Actual Event')
ax2.set_title(f'Hardware Model Matrix ({hardware_model_name})')

for i in range(2):
    for j in range(2):
        ax2.text(j, i, str(cm[i, j]), ha='center', va='center',
                 fontsize=16, fontweight='bold',
                 color='white' if cm[i, j] > cm.max()/2 else 'black')
plt.colorbar(im, ax=ax2)

plt.tight_layout()

# Save the plot
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)
plt.savefig(REPORTS_DIR / "model_comparison_report.png", dpi=300)
plt.show()

# -----------------------------------------------
# 8. Save the Edge-Ready Model
# -----------------------------------------------
model_export_path  = MODELS_DIR / 'best_model.pkl'
scaler_export_path = MODELS_DIR / 'scaler.pkl'

joblib.dump(final_model, model_export_path)
joblib.dump(scaler, scaler_export_path)

print(f"\n✅ Deployment Ready!")
print(f"Edge Model saved to: {model_export_path.name}")
print(f"Scaler saved to:     {scaler_export_path.name}")