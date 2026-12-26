import re
from pathlib import Path

import numpy as np

from utils import apply_butterworth_filter, calculate_vector_magnitude, extract_signal_features, read_sisfall

# -----------------------------------------------
# 2. Dynamic Directory Setup
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
VERI_DIR = BASE_DIR / "veri"  # Raw SisFall .txt files
DATA_DIR = BASE_DIR / "data"  # Extracted .npy matrices output

# -----------------------------------------------
# 3. Sliding Window Hyperparameters
# -----------------------------------------------
WINDOW_SIZE = 200  # 1 second of data (@ 200Hz sampling rate)
WINDOW_STEP = 100  # 0.5 seconds of shift (50% overlap for smoother detection)
MIN_SAMPLES = 300  # Threshold to skip corrupted/incomplete files
IMPACT_MARGIN = 50  # 0.25 seconds on either side of a window
RECORDING_NAME = re.compile(r"(?P<activity>[DF]\d{2})_(?P<subject>S[AE]\d{2})_R\d{2}\.txt")
SUBJECT_NAME = re.compile(r"S[AE]\d{2}")


# -----------------------------------------------
# 4. Core Logic: Dynamic Time-Stamped Labeling
# -----------------------------------------------
def extract_windows_from_file(file_path: Path, is_fall_file: bool, subject_id: str):
    """
    Slices a continuous raw signal into 1-second overlapping windows.
    Labels a fall window when the recording's peak is inside it or within the impact margin.
    Other windows receive the normal label.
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
            if (start - IMPACT_MARGIN) <= impact_index <= (end + IMPACT_MARGIN):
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
def sisfall_recordings(raw_dir: Path) -> tuple[list[tuple[Path, bool, str]], list[Path]]:
    if not raw_dir.is_dir():
        raise ValueError(f"SisFall directory not found: {raw_dir}")

    recordings = []
    ambiguous = []
    for path in sorted(raw_dir.rglob("*.txt")):
        match = RECORDING_NAME.fullmatch(path.name)
        if not match or not path.is_file():
            continue
        subject = match["subject"]
        if SUBJECT_NAME.fullmatch(path.parent.name) and path.parent.name != subject:
            ambiguous.append(path)
            continue
        recordings.append((path, match["activity"].startswith("F"), subject))
    if not recordings:
        raise ValueError(f"No SisFall recordings found under {raw_dir}. Expected names like F01_SA01_R01.txt.")
    return recordings, ambiguous


def process_recordings(recordings: list[tuple[Path, bool, str]]):
    """Return features, labels, and full participant IDs for a set of raw files."""
    x_total, y_total, subjects_total = [], [], []

    for file_path, is_fall, subject in recordings:
        x_win, y_lab, sub_id = extract_windows_from_file(file_path, is_fall, subject)
        x_total.extend(x_win)
        y_total.extend(y_lab)
        subjects_total.extend(sub_id)

    if not x_total:
        raise ValueError("No windows could be extracted from the SisFall recordings.")
    return np.array(x_total), np.array(y_total), np.array(subjects_total)


def process_sisfall_dataset(raw_dir: Path):
    recordings, ambiguous = sisfall_recordings(raw_dir)
    if ambiguous:
        print(f"Excluded {len(ambiguous)} files whose folder and filename identify different participants.")
    return process_recordings(recordings)


# -----------------------------------------------
# 6. Execution & Export
# -----------------------------------------------
if __name__ == '__main__':
    try:
        X, y, subject_groups = process_sisfall_dataset(VERI_DIR)
    except ValueError as error:
        raise SystemExit(str(error)) from error

    print(f"\n" + "=" * 40)
    print("      SLIDING WINDOW PROCESSING COMPLETE")
    print("=" * 40)
    print(f"Total windows generated:       {len(X)}")
    print(f"TRUE IMPACT (Fall) Windows:    {sum(y == 1)}")
    print(f"NORMAL/ADL (Safe) Windows:     {sum(y == 0)}")

    # Export matrices to the /data directory for ML training & LOSO-CV
    DATA_DIR.mkdir(exist_ok=True)
    np.save(DATA_DIR / "X_pencereli.npy", X)
    np.save(DATA_DIR / "y_pencereli.npy", y)
    np.save(DATA_DIR / "kisi_id_pencereli.npy", subject_groups)

    print(f"\n✅ High-fidelity data and LOSO Subject IDs successfully saved to: {DATA_DIR.name}/")
