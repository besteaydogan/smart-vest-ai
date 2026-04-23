import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

# Import central utilities
try:
    from utils import read_sisfall, apply_butterworth_filter, calculate_vector_magnitude
except ImportError:
    print("❌ ERROR: 'utils.py' not found. Ensure it is in the project root directory.")
    sys.exit(1)

# -----------------------------------------------
# 0. DYNAMIC PATH CONFIGURATION
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "veri" / "sisfall" / "SisFall_dataset"

# Attempt to locate specific test files dynamically
fall_path = next(DATASET_DIR.rglob("F01_SA01_R01.txt"), None)
adl_path  = next(DATASET_DIR.rglob("D01_SA01_R01.txt"), None)

if not fall_path or not adl_path:
    print(f"❌ ERROR: Sample files not found in {DATASET_DIR}")
    print("Please check your dataset directory structure.")
    sys.exit(1)

# -----------------------------------------------
# 1. DATA ACQUISITION & PROCESSING
# -----------------------------------------------
print(f"[INFO] Processing Fall Data: {fall_path.name}")
fall_raw = read_sisfall(str(fall_path))
fall_filtered = apply_butterworth_filter(calculate_vector_magnitude(fall_raw))

print(f"[INFO] Processing ADL Data:  {adl_path.name}")
adl_raw = read_sisfall(str(adl_path))
adl_filtered = apply_butterworth_filter(calculate_vector_magnitude(adl_raw))

# Set Time Vectors (fs = 200Hz)
fs = 200
t_fall = np.arange(len(fall_filtered)) / fs
t_adl  = np.arange(len(adl_filtered)) / fs

# -----------------------------------------------
# 2. COMPARATIVE VISUALIZATION
# -----------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=False)

# Plot: Fall Data
ax1.plot(t_fall, fall_filtered, color='crimson', linewidth=1.5)
ax1.set_title(f'REAL Fall Impact Analysis ({fall_path.name})', fontsize=12, fontweight='bold')
ax1.set_ylabel('Acc Magnitude (m/s²)')
ax1.axhline(y=10.0,  color='darkslategray', linestyle='--', label='Trigger Threshold (10.0)')
ax1.axhline(y=-10.0, color='darkslategray', linestyle='--')
ax1.legend(loc='upper right')
ax1.grid(True, linestyle=':', alpha=0.7)

# Plot: Normal Data (ADL)
ax2.plot(t_adl, adl_filtered, color='teal', linewidth=1.5)
ax2.set_title(f'REAL Daily Activity Analysis ({adl_path.name})', fontsize=12, fontweight='bold')
ax2.set_xlabel('Time (seconds)')
ax2.set_ylabel('Acc Magnitude (m/s²)')
ax2.axhline(y=10.0,  color='darkslategray', linestyle='--', label='Trigger Threshold (10.0)')
ax2.axhline(y=-10.0, color='darkslategray', linestyle='--')
ax2.legend(loc='upper right')
ax2.grid(True, linestyle=':', alpha=0.7)

plt.tight_layout()

# Optional: Save the plot to a reports folder
REPORTS_DIR = BASE_DIR / "reports"
REPORTS_DIR.mkdir(exist_ok=True)
plot_path = REPORTS_DIR / "fall_vs_adl_comparison.png"
plt.savefig(plot_path, dpi=300)
print(f"[INFO] Plot saved successfully to: {plot_path.name}")

plt.show()

# -----------------------------------------------
# 3. PEAK ANALYSIS SUMMARY
# --------------------------------