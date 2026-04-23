import numpy as np
import itertools
import time
from pathlib import Path

# Import central utilities (Ensure your utils.py is also in English)
try:
    from utils import read_sisfall, calculate_vector_magnitude, apply_butterworth_filter
except ImportError:
    print("❌ ERROR: 'utils.py' not found. Please ensure it is in the project root.")
    exit()

# -----------------------------------------------
# 0. DYNAMIC PATH CONFIGURATION
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
# Specifically adjusted for your folder structure
DATASET_PATH = BASE_DIR / "veri" / "sisfall" / "SisFall_dataset"

print(f"[STATUS] Target Directory: {DATASET_PATH}")


# -----------------------------------------------
# 1. CORE FSM DETECTION LOGIC
# -----------------------------------------------
def run_fsm_detection(signal, threshold, duration):
    """
    Checks if signal magnitude exceeds 'threshold' for 'duration' consecutive samples.
    """
    state = 0
    counter = 0
    for val in signal:
        if abs(val) > threshold:
            if state == 0:
                state = 1
                counter = 1
            elif state == 1:
                counter += 1
                if counter >= duration:
                    return True
        else:
            state = 0
            counter = 0
    return False


# -----------------------------------------------
# 2. DATA PRE-LOADING (Memory Optimization)
# -----------------------------------------------
def preload_signals(dataset_path):
    print(f"🚀 Step 1: Pre-processing files from {dataset_path}...")
    start_time = time.time()

    # Using rglob to find all .txt files in subdirectories (SA01, SE01, etc.)
    fall_files = list(dataset_path.rglob("F*.txt"))
    normal_files = list(dataset_path.rglob("D*.txt"))

    if not fall_files or not normal_files:
        return None, None

    processed_falls = []
    for p in fall_files:
        raw = read_sisfall(str(p))
        if len(raw) > 0:
            # Processed signal: Magnitude calculation + Filtering
            signal = apply_butterworth_filter(calculate_vector_magnitude(raw))
            processed_falls.append(signal)

    processed_normals = []
    for p in normal_files:
        raw = read_sisfall(str(p))
        if len(raw) > 0:
            signal = apply_butterworth_filter(calculate_vector_magnitude(raw))
            processed_normals.append(signal)

    print(f"✅ Pre-loading finished in {time.time() - start_time:.1f}s")
    print(f"📊 Dataset: {len(processed_falls)} Falls | {len(processed_normals)} ADLs")
    return processed_falls, processed_normals


# -----------------------------------------------
# 3. GRID SEARCH EXECUTION
# -----------------------------------------------
falls, normals = preload_signals(DATASET_PATH)

if falls is None:
    print("❌ FATAL ERROR: No data found! Verify your folder structure.")
    exit()

THRESHOLD_GRID = np.arange(5.0, 20.0, 1.0)  # Acc. thresholds (m/s²)
DURATION_GRID = range(1, 6)  # Samples (1/200s each)

best_f1 = 0.0
best_config = {}

print("\n⚡ Step 2: Running Grid Search on pre-loaded data...")
start_grid = time.time()

for thresh, dur in itertools.product(THRESHOLD_GRID, DURATION_GRID):
    tp = sum(1 for s in falls if run_fsm_detection(s, thresh, dur))
    fn = len(falls) - tp

    fp = sum(1 for s in normals if run_fsm_detection(s, thresh, dur))
    tn = len(normals) - fp

    # Statistical Metrics
    precision = tp / (tp + fp + 1e-10)
    recall = tp / (tp + fn + 1e-10)
    f1_score = 2 * precision * recall / (precision + recall + 1e-10)

    if f1_score > best_f1:
        best_f1 = f1_score
        best_config = {'threshold': thresh, 'duration': dur}
        print(f"🔥 Improved Result! -> Thresh: {thresh} | Dur: {dur} | F1: {f1_score:.4f}")

# -----------------------------------------------
# 4. FINAL REPORT
# -----------------------------------------------
if 'threshold' in best_config:
    print(f"\n{'=' * 45}")
    print(f"       OPTIMAL FSM CONFIGURATION FOUND")
    print(f"{'=' * 45}")
    print(f"Best Impact Threshold:   {best_config['threshold']} m/s²")
    print(f"Best Stability Duration: {best_config['duration']} samples")
    print(f"Achieved F1-Score:       {best_f1:.2%}")
    print(f"Optimization Time:       {time.time() - start_grid:.2f}s")
    print(f"{'=' * 45}")
else:
    print("\n⚠️ Optimization failed to improve the initial score.")