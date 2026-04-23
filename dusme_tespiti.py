import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt

# -----------------------------------------------
# DYNAMIC PATH CONFIGURATION (PyCharm Ready)
# -----------------------------------------------
# Automatically gets the directory where this script is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "results")

# Create results folder if it doesn't exist
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)
    print(f"[INFO] Created directory: {OUTPUT_DIR}")

# -----------------------------------------------
# PARAMETERS & DATA GENERATION
# -----------------------------------------------
FS = 100
T_STOP = 10
time_axis = np.arange(0, T_STOP, 1 / FS)


# Replicating signals for local environment
def generate_synthetic_data(t, fs):
    walking = np.sin(2 * np.pi * 2 * t) * 1.5
    sitting = np.random.normal(0, 0.1, len(t))
    fall = np.zeros(len(t))
    fall[int(7 * fs):int(7.5 * fs)] = 8.0

    combined = np.zeros(len(t))
    combined[:int(4 * fs)] = walking[:int(4 * fs)]
    combined[int(4 * fs):int(7 * fs)] = sitting[int(4 * fs):int(7 * fs)]
    combined[int(7 * fs):] = fall[int(7 * fs):]

    noise = np.random.normal(0, 0.2, len(t))
    return combined + noise


raw_acc = generate_synthetic_data(time_axis, FS)


# -----------------------------------------------
# SIGNAL PROCESSING & FSM LOGIC
# -----------------------------------------------
def low_pass_filter(data, cutoff=10, fs=100):
    nyq = 0.5 * fs
    low = cutoff / nyq
    b, a = butter(4, low, btype='low')
    return filtfilt(b, a, data)


filtered_acc = low_pass_filter(raw_acc, fs=FS)

# FSM Configuration
ACC_LIMIT = 4.0
DURATION_LIMIT = 5  # samples
STATE_NORM, STATE_SUSP, STATE_FALL = 0, 1, 2

curr_state = STATE_NORM
cnt = 0
detections = []
history = []

for i in range(len(time_axis)):
    acc_val = abs(filtered_acc[i])

    if curr_state == STATE_NORM:
        if acc_val > ACC_LIMIT:
            curr_state = STATE_SUSP
            cnt = 1
        history.append(STATE_NORM)

    elif curr_state == STATE_SUSP:
        if acc_val > ACC_LIMIT:
            cnt += 1
            if cnt >= DURATION_LIMIT:
                curr_state = STATE_FALL
                detections.append(time_axis[i])
        else:
            curr_state = STATE_NORM
        history.append(STATE_SUSP)

    elif curr_state == STATE_FALL:
        history.append(STATE_FALL)
        if acc_val < ACC_LIMIT:
            curr_state = STATE_NORM

# -----------------------------------------------
# EXPORTING RESULTS
# -----------------------------------------------
plt.figure(figsize=(10, 6))
plt.plot(time_axis, filtered_acc, label='Filtered Signal')
plt.axhline(y=ACC_LIMIT, color='r', linestyle='--', label='Threshold')
plt.title("Smart Vest Local Testing - FSM Results")
plt.xlabel("Time (s)")
plt.ylabel("Acc (m/s²)")
plt.legend()

# SAVE PLOT DYNAMICALLY
plot_path = os.path.join(OUTPUT_DIR, "fall_analysis_plot.png")
plt.savefig(plot_path)
print(f"✅ Analysis plot saved to: {plot_path}")

plt.show()

# Export numeric summary
summary_path = os.path.join(OUTPUT_DIR, "summary.txt")
with open(summary_path, "w") as f:
    f.write("--- FALL DETECTION SUMMARY ---\n")
    f.write(f"Total detections: {len(detections)}\n")
    for d in detections:
        f.write(f"Fall timestamp: {d:.2f}s\n")

print(f"✅ Summary report saved to: {summary_path}")