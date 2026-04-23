import numpy as np
import sys
from pathlib import Path

# -----------------------------------------------
# 1. Central Utilities Import
# -----------------------------------------------
try:
    from utils import read_sisfall, calculate_vector_magnitude, apply_butterworth_filter, extract_signal_features
except ImportError:
    print("❌ [ERROR] 'utils.py' not found. Ensure it is in the project root directory.")
    sys.exit(1)

# -----------------------------------------------
# 2. Dynamic Directory Setup
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
VERI_DIR = BASE_DIR / "veri"  # Raw SisFall .txt files
DATA_DIR = BASE_DIR / "data"  # Extracted .npy matrices output

# Create output directory if it doesn't exist
DATA_DIR.mkdir(exist_ok=True)

if not VERI_DIR.exists():
    print(f"❌ [ERROR] Raw data directory not found at: {VERI_DIR}")
    sys.exit(1)

# -----------------------------------------------
# 3. Sliding Window Hyperparameters
# -----------------------------------------------
WINDOW_SIZE = 200  # 1 second of data (@ 200Hz sampling rate)
WINDOW_STEP = 100  # 0.5 seconds of shift (50% overlap for smoother detection)
MIN_SAMPLES = 300  # Threshold to skip corrupted/incomplete files


# -----------------------------------------------
# 4. Core Logic: Dynamic Time-Stamped Labeling
# -----------------------------------------------
def extract_windows_from_file(file_path: str, is_fall_file: bool, subject_id: int):
    """
    Slices a continuous raw signal into 1-second overlapping windows.
    Applies dynamic labeling: Only the exact moment of impact is labeled as a Fall (1).
    Pre-impact walking and post-impact lying down are labeled as Normal (0).
    """
    raw_data = read_sisfall(file_path)
    if len(raw_data) < MIN_SAMPLES:
        return [], [], []

    # Pipeline: Vector Magnitude -> Filter
    accel = calculate_vector_magnitude(raw_data)
    accel_f = apply_butterworth_filter(accel)

    # DETECT REAL IMPACT MOMENT (Peak G-force)
    # If it's a fall file, find the peak. If ADL, set to -1 (no impact).
    impact_index = int(np.argmax(np.abs(accel_f))) if is_fall_file else -1

    x_windows, y_labels, subject_ids = [], [], []

    # Slide the 1-second window through the entire signal
    for start in range(0, len(accel_f) - WINDOW_SIZE, WINDOW_STEP):
        end = start + WINDOW_SIZE
        window_data = accel_f[start:end]

        # Extract the 28 advanced features from utils.py
        features = extract_signal_features(window_data)

        # --- DYNAMIC TIME-STAMPED LABELING ---
        dynamic_label = 0

        if is_fall_file:
            # Check if the real impact moment falls INSIDE this specific 1-second window.
            # We allow a +- 50 sample (~0.25s) buffer around the peak.
            if (start - 50) <= impact_index <= (end + 50):
                dynamic_label = 1  # DANGER: Impact detected in this window
            else:
                dynamic_label = 0  # SAFE: Person is falling but hasn't hit the ground yet, or is lying still
        else:
            dynamic_label = 0  # SAFE: Completely normal ADL file

        x_windows.append(features)
        y_labels.append(dynamic_label)
        subject_ids.append(subject_id)

    return x_windows, y_labels, subject_ids


# -----------------------------------------------
# 5. Batch Processing
# -----------------------------------------------
def process_sisfall_dataset(raw_dir: Path):
    """
    Iterates through all subjects, applies the sliding window,
    and returns unified feature, label, and subject ID arrays.
    """
    x_total, y_total, subjects_total = [], [], []

    print("[INFO] Processing dataset with Time-Stamped Dynamic Labeling...")

    # Use rglob to find all .txt files recursively
    all_files = list(raw_dir.rglob("*.txt"))

    for file_path in all_files:
        file_name = file_path.name

        # Process only Fall (F) and ADL (D) files
        if not (file_name.startswith('F') or file_name.startswith('D')):
            continue

        # Extract Subject ID (e.g., 'F01_SA01_R01.txt' -> '01' -> 1)
        try:
            subject_code = file_name.split('_')[1]
            current_subject = int(subject_code[2:])
        except Exception:
            continue

        is_fall_file = file_name.startswith('F')

        # Extract windows and append to the master lists
        x_win, y_lab, sub_id = extract_windows_from_file(str(file_path), is_fall_file, current_subject)
        x_total.extend(x_win)
        y_total.extend(y_lab)
        subjects_total.extend(sub_id)

    return np.array(x_total), np.array(y_total), np.array(subjects_total)


# -----------------------------------------------
# 6. Execution & Export
# -----------------------------------------------
if __name__ == '__main__':
    X, y, subject_groups = process_sisfall_dataset(VERI_DIR)

    print(f"\n" + "=" * 40)
    print("      SLIDING WINDOW PROCESSING COMPLETE")
    print("=" * 40)
    print(f"Total windows generated:       {len(X)}")
    print(f"TRUE IMPACT (Fall) Windows:    {sum(y == 1)}")
    print(f"NORMAL/ADL (Safe) Windows:     {sum(y == 0)}")

    # Export matrices to the /data directory for ML training & LOSO-CV
    np.save(DATA_DIR / "X_pencereli.npy", X)
    np.save(DATA_DIR / "y_pencereli.npy", y)
    np.save(DATA_DIR / "kisi_id_pencereli.npy", subject_groups)

    print(f"\n✅ High-fidelity data and LOSO Subject IDs successfully saved to: {DATA_DIR.name}/")