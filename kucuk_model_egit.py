import numpy as np
import joblib
import sys
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# -----------------------------------------------
# 1. Central Utilities Import
# -----------------------------------------------
try:
    from utils import read_sisfall, calculate_vector_magnitude, apply_butterworth_filter
except ImportError:
    print("❌ [ERROR] 'utils.py' not found. Ensure it is in the project root.")
    sys.exit(1)

# -----------------------------------------------
# 2. Dynamic Directory & Constants Configuration
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "veri" / "sisfall" / "SisFall_dataset"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

FS = 200
MAX_DEPTH = 5  # Critical limit for Arduino UNO SRAM/Flash
MIN_SAMPLES = 50  # Minimum required data points per file


# -----------------------------------------------
# 3. Lightweight Feature Extraction (19 Features)
# -----------------------------------------------
def extract_lite_features(accel_f: np.ndarray) -> list:
    """
    Extracts a reduced set of 19 features optimized for microcontrollers.
    Bypasses heavy frequency-domain (FFT) calculations to save C++ memory.
    """
    mean_val = float(np.mean(accel_f))
    std_val = float(np.std(accel_f)) + 1e-10
    max_val = float(np.max(accel_f))
    min_val = float(np.min(accel_f))

    iqr_val = float(np.percentile(accel_f, 75) - np.percentile(accel_f, 25))
    abs_mean = float(np.mean(np.abs(accel_f)))
    energy = float(np.sum(accel_f ** 2) / len(accel_f))

    skewness = float(np.mean((accel_f - mean_val) ** 3) / (std_val ** 3))
    kurtosis = float(np.mean((accel_f - mean_val) ** 4) / (std_val ** 4))
    zero_crs = float(np.sum(np.diff(np.sign(accel_f)) != 0))
    rms_val = float(np.sqrt(np.mean(accel_f ** 2)))

    p25, p75, p95 = [float(np.percentile(accel_f, p)) for p in [25, 75, 95]]

    segment = len(accel_f) // 3
    max1 = float(np.max(np.abs(accel_f[:segment])))
    max2 = float(np.max(np.abs(accel_f[segment:2 * segment])))
    max3 = float(np.max(np.abs(accel_f[2 * segment:])))

    diff_std = float(np.std(np.diff(accel_f)))

    return [
        mean_val, std_val, max_val, min_val, max_val - min_val, iqr_val, abs_mean, energy,
        skewness, kurtosis, zero_crs, rms_val, p25, p75, p95, max1, max2, max3, diff_std
    ]


# -----------------------------------------------
# 4. Dataset Loading
# -----------------------------------------------
print(f"[INFO] Scanning dataset at: {DATA_DIR.name}")
X, y = [], []

if not DATA_DIR.exists():
    print(f"❌ [ERROR] Directory not found: {DATA_DIR}")
    sys.exit(1)

for folder in DATA_DIR.glob("SA*"):
    print(f"  > Indexing subject: {folder.name}")
    for file_path in folder.glob("*.txt"):
        raw_data = read_sisfall(str(file_path))
        if len(raw_data) < MIN_SAMPLES:
            continue

        # Pipeline: Magnitude -> Filter -> Lite Features
        accel_f = apply_butterworth_filter(calculate_vector_magnitude(raw_data), fs=FS)
        X.append(extract_lite_features(accel_f))
        y.append(1 if file_path.name.startswith('F') else 0)

X, y = np.array(X), np.array(y)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\n✅ Data Loaded | Total: {len(X)} | Falls: {sum(y == 1)} | ADL: {sum(y == 0)}")

# -----------------------------------------------
# 5. Train Lightweight Decision Tree
# -----------------------------------------------
print("\n[INFO] Training memory-optimized Decision Tree...")
edge_model = DecisionTreeClassifier(max_depth=MAX_DEPTH, min_samples_leaf=10, class_weight='balanced')
edge_model.fit(X_train, y_train)


# -----------------------------------------------
# 6. C++ Code Generator (The Transpiler)
# -----------------------------------------------
def convert_tree_to_cpp(tree_model, feature_names: list) -> str:
    """Transpiles the trained Decision Tree into a C++ header file for Arduino."""
    tree_ = tree_model.tree_
    lines = [
        "// ==========================================",
        "// Auto-Generated Edge AI Model for Smart Vest",
        f"// Model: Decision Tree | Max Depth: {tree_model.get_depth()} | Leaves: {tree_model.get_n_leaves()}",
        "// Target Hardware: Arduino UNO / ESP32",
        "// ==========================================",
        "#ifndef EDGE_MODEL_H",
        "#define EDGE_MODEL_H",
        "",
        "int predict_fall(float* f) {"
    ]

    def recurse_nodes(node_idx, depth):
        indent = "  " * depth
        if tree_.feature[node_idx] < 0:
            # Leaf node
            prediction = np.argmax(tree_.value[node_idx])
            label = "FALL DETECTED" if prediction == 1 else "NORMAL ACTIVITY"
            lines.append(f"{indent}return {prediction}; // {label}")
        else:
            # Decision node
            feat_idx = tree_.feature[node_idx]
            threshold = tree_.threshold[node_idx]
            feat_name = feature_names[feat_idx]
            lines.append(f"{indent}if (f[{feat_idx}] <= {threshold:.4f}f) {{ // Feature: {feat_name}")
            recurse_nodes(tree_.children_left[node_idx], depth + 1)
            lines.append(f"{indent}}} else {{")
            recurse_nodes(tree_.children_right[node_idx], depth + 1)
            lines.append(f"{indent}}}")

    recurse_nodes(0, 1)
    lines.extend(["}", "", "#endif // EDGE_MODEL_H"])
    return '\n'.join(lines)


feature_labels = [
    'mean', 'std', 'max', 'min', 'range', 'iqr', 'mean_abs', 'energy',
    'skewness', 'kurtosis', 'zero_crossings', 'rms', 'p25', 'p75', 'p95',
    'seg1_max', 'seg2_max', 'seg3_max', 'diff_std'
]

cpp_code = convert_tree_to_cpp(edge_model, feature_labels)
line_count = cpp_code.count('\n')

# Export C++ Header
cpp_file_path = BASE_DIR / 'edge_model.h'
with open(cpp_file_path, 'w', encoding='utf-8') as f:
    f.write(cpp_code)

print("\n" + "=" * 50)
print(f"✅ HARDWARE MODEL EXPORTED SUCCESSFULLY")
print(f"📄 File: {cpp_file_path.name}")
print(f"📊 Lines of Code: {line_count}")
print("=" * 50)

# -----------------------------------------------
# 7. Diagnostics & Visualization
# -----------------------------------------------
y_pred = edge_model.predict(X_test)
print("\n========== EDGE MODEL PERFORMANCE ==========")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Fall']))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.canvas.manager.set_window_title('Edge AI Memory vs Performance')

# Matrix Plot
cm = confusion_matrix(y_test, y_pred)
im = ax1.imshow(cm, cmap='Greens')
ax1.set_xticks([0, 1]);
ax1.set_yticks([0, 1])
ax1.set_xticklabels(['Normal', 'Fall']);
ax1.set_yticklabels(['Normal', 'Fall'])
ax1.set_title(f'Decision Tree Accuracy (Depth={MAX_DEPTH})')

for i in range(2):
    for j in range(2):
        ax1.text(j, i, str(cm[i, j]), ha='center', va='center', fontsize=16, fontweight='bold',
                 color='white' if cm[i, j] > cm.max() / 2 else 'black')

# Memory Estimation Plot
est_size_kb = (line_count * 20) / 1024  # Approx 20 bytes per line
ax2.barh(['Random Forest\n(Unsupported)', 'Edge Decision Tree\n(Arduino Ready)'],
         [400, est_size_kb], color=['#E24B4A', '#1D9E75'])
ax2.axvline(x=32, color='black', linestyle='--', linewidth=2, label='Arduino UNO Flash Limit (32 KB)')
ax2.set_xlabel('Estimated Flash Usage (KB)')
ax2.set_title('Hardware Memory Constraints')
ax2.legend()

plt.tight_layout()
plt.show()

# Export Python Model
joblib.dump(edge_model, MODELS_DIR / 'edge_decision_tree.pkl')