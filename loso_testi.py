import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score
import time
import sys
from pathlib import Path

# -----------------------------------------------
# 0. DYNAMIC DIRECTORY CONFIGURATION
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

print("[INFO] Initiating LOSO-CV (Leave-One-Subject-Out) Academic Validation...")
print("This process evaluates the system's ability to generalize to completely unseen users.")
print("Training 23 separate models. This may take a few minutes...\n")

# -----------------------------------------------
# 1. LOAD DATASET AND SUBJECT IDs
# -----------------------------------------------
try:
    X = np.load(DATA_DIR / "X_pencereli.npy")
    y = np.load(DATA_DIR / "y_pencereli.npy")
    groups = np.load(DATA_DIR / "kisi_id_pencereli.npy")
    print(f"✅ Dataset Loaded: {len(X)} windows across {len(np.unique(groups))} subjects.")
except FileNotFoundError as e:
    print(f"❌ [ERROR] Required .npy files not found in '{DATA_DIR}'.")
    print(f"Details: {e}")
    sys.exit(1)

# -----------------------------------------------
# 2. LOSO SETUP & MODEL INITIALIZATION
# -----------------------------------------------
logo = LeaveOneGroupOut()
scaler = StandardScaler()

# Utilizing Random Forest (consistent with our edge hardware selection)
# n_jobs=-1 forces the CPU to use all available cores for parallel processing
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

loso_results = []
start_time = time.time()

# -----------------------------------------------
# 3. STRICT TRAINING & VALIDATION LOOP
# -----------------------------------------------
# The loop isolates one subject as 'Test' and uses the rest for 'Train'
for i, (train_index, test_index) in enumerate(logo.split(X, y, groups)):
    subject_id = groups[test_index[0]]
    print(f"[{i + 1}/{len(np.unique(groups))}] Isolating Subject {subject_id} as unseen test data...")

    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # CRITICAL: Prevent Data Leakage
    # The scaler must ONLY be fitted on the training data.
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train model on the 22 known subjects
    model.fit(X_train_scaled, y_train)

    # Test on the 1 unseen subject
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred) * 100
    f1 = f1_score(y_test, y_pred) * 100

    loso_results.append({
        "Subject_ID": subject_id,
        "Accuracy": acc,
        "F1_Score": f1
    })

    print(f"   -> Result | Accuracy: {acc:.2f}% | F1-Score: {f1:.2f}%")

# -----------------------------------------------
# 4. REPORTING & CSV EXPORT
# -----------------------------------------------
total_duration = time.time() - start_time
df_results = pd.DataFrame(loso_results)

# Save results for external plotting and documentation
csv_path = REPORTS_DIR / "loso_cv_results.csv"
df_results.to_csv(csv_path, index=False)

print("\n" + "=" * 50)
print(f"🏆 LOSO-CV VALIDATION COMPLETED! (Duration: {total_duration / 60:.1f} min)")
print(f"📊 GENERALIZED (SUBJECT-INDEPENDENT) ACCURACY: {df_results['Accuracy'].mean():.2f}%")
print(f"🎯 GENERALIZED F1-SCORE AVERAGE:               {df_results['F1_Score'].mean():.2f}%")
print(f"📄 Detailed subject-by-subject metrics saved to: {csv_path.name}")
print("=" * 50)