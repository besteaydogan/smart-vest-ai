import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from pathlib import Path

# -----------------------------------------------
# DYNAMIC PATH CONFIGURATION
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)

# -----------------------------------------------
# SIGNAL GENERATION
# -----------------------------------------------
FS = 100
t = np.arange(0, 10, 1 / FS)


def create_sample_signal():
    walking = np.sin(2 * np.pi * 2 * t) * 1.5
    sitting = np.random.normal(0, 0.1, len(t))
    falling = np.zeros(len(t))
    falling[int(7 * FS):int(7.5 * FS)] = 8.0

    clean = np.concatenate([walking[:int(4 * FS)], sitting[:int(3 * FS)], falling[int(7 * FS):]])
    noise = np.random.normal(0, 0.2, len(t))
    return clean + noise


raw_data = create_sample_signal()


# -----------------------------------------------
# FILTER LOGIC
# -----------------------------------------------
def apply_butterworth(data, cutoff=10, fs=100):
    nyq = 0.5 * fs
    low = cutoff / nyq
    b, a = butter(4, low, btype='low')
    return filtfilt(b, a, data)


filtered_data = apply_butterworth(raw_data, fs=FS)

# -----------------------------------------------
# EXPORTING VISUAL ANALYSIS
# -----------------------------------------------
plt.figure(figsize=(10, 6))
plt.plot(t, raw_data, alpha=0.5, label='Raw', color='gray')
plt.plot(t, filtered_data, label='Filtered', color='crimson', linewidth=1.5)
plt.title("Signal Processing: Butterworth Filter Performance")
plt.xlabel("Time (s)")
plt.ylabel("Amplitude")
plt.legend()
plt.grid(True, alpha=0.3)

# SAVE TO REPORTS
output_path = REPORTS_DIR / "signal_filter_analysis.png"
plt.savefig(output_path, dpi=300)

print(f"✅ Filter analysis report saved to: {output_path}")
plt.show()