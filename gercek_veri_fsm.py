import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from pathlib import Path

# -----------------------------------------------
# DYNAMIC DIRECTORY SETUP
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "veri"

if not DATA_DIR.exists():
    print(f"❌ ERROR: 'veri' folder not found at: {DATA_DIR}")
    exit()


# -----------------------------------------------
# DATA PROCESSING FUNCTIONS
# -----------------------------------------------
def load_sisfall_data(path):
    data = []
    try:
        with open(path, 'r', encoding='latin-1') as f:
            for line in f:
                line = line.strip().replace(';', '')
                if not line: continue
                vals = [float(x) for x in line.split(',')]
                if len(vals) == 9: data.append(vals)
    except Exception as e:
        print(f"Read error ({path.name}): {e}")
    return np.array(data)


def process_acceleration(raw_data):
    # Convert ADXL345 axes (3, 4, 5) to m/s2
    accel = (raw_data[:, 3:6] / 4096.0) * 9.81
    magnitude = np.sqrt(np.sum(accel ** 2, axis=1))
    return magnitude - np.mean(magnitude)


def lowpass_filter(signal, fs=200):
    b, a = butter(4, 10 / (fs / 2), btype='low')
    return filtfilt(b, a, signal)


# -----------------------------------------------
# PERFORMANCE ANALYZER
# -----------------------------------------------
def validate_algorithm(files, fs=200, threshold=10.0):
    positives, negatives = 0, 0
    for f in files:
        raw = load_sisfall_data(f)
        if len(raw) == 0: continue
        sig = lowpass_filter(process_acceleration(raw))

        # Simple FSM Logic
        triggered = False
        count = 0
        for v in abs(sig):
            if v > threshold:
                count += 1
                if count >= 3:
                    triggered = True
                    break
            else:
                count = 0

        if triggered:
            positives += 1
        else:
            negatives += 1
    return positives, negatives


# -----------------------------------------------
# EXECUTION
# -----------------------------------------------
fs, threshold = 200, 10.0

# Recursively find all files starting with F (Falls) and D (ADLs)
fall_list = list(DATA_DIR.rglob("F*.txt"))
adl_list = list(DATA_DIR.rglob("D*.txt"))

print(f"📁 Files Indexed: {len(fall_list)} Falls, {len(adl_list)} ADLs")

if not fall_list:
    print("⚠️ No data found. Please check your directory structure.")
    exit()

print("Validating system performance...")
tp, fn = validate_algorithm(fall_list, threshold=threshold)
fp, tn = validate_algorithm(adl_list, threshold=threshold)

# Final Results Output
print("\n" + "=" * 30)
print("   SMART VEST FSM REPORT")
print("=" * 30)
print(f"Total Files:   {len(fall_list) + len(adl_list)}")
print(f"Sensitivity:   {(tp / (tp + fn)) * 100:.1f}%")
print(f"Specificity:   {(tn / (tn + fp)) * 100:.1f}%")
print(f"Overall Acc:   {((tp + tn) / (tp + tn + fp + fn)) * 100:.1f}%")
print("=" * 30)