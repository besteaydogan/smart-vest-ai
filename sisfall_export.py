import numpy as np
import scipy.io as sio
import sys
from pathlib import Path

# -----------------------------------------------
# 1. Central Utilities Import
# -----------------------------------------------
try:
    from utils import read_sisfall, calculate_vector_magnitude, apply_butterworth_filter
except ImportError:
    print("❌ [ERROR] 'utils.py' not found. Ensure it is in the project root directory.")
    sys.exit(1)

# -----------------------------------------------
# 2. Dynamic Directory Configuration
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
VERI_DIR = BASE_DIR / "veri"
DATA_DIR = BASE_DIR / "data"

# Auto-create output directory if missing
DATA_DIR.mkdir(exist_ok=True)

if not VERI_DIR.exists():
    print(f"❌ [ERROR] Raw data directory not found at: {VERI_DIR}")
    sys.exit(1)

# -----------------------------------------------
# 3. Dynamic File Selection
# -----------------------------------------------
print("[INFO] Indexing dataset for Simulink export...")

# Dynamically locate the first available Fall (F) and ADL (D) test files
fall_files = list(VERI_DIR.rglob("F*.txt"))
adl_files  = list(VERI_DIR.rglob("D*.txt"))

if not fall_files or not adl_files:
    print(f"❌ [ERROR] Missing required test files (Fall or ADL) in: {VERI_DIR}")
    sys.exit(1)

target_fall_file = fall_files[0]
target_adl_file  = adl_files[0]

print(f"[INFO] Selected Fall Event: {target_fall_file.name}")
print(f"[INFO] Selected ADL Event:  {target_adl_file.name}")

fall_raw = read_sisfall(str(target_fall_file))
adl_raw  = read_sisfall(str(target_adl_file))

# -----------------------------------------------
# 4. Signal Processing Pipeline
# -----------------------------------------------
fall_filtered = apply_butterworth_filter(calculate_vector_magnitude(fall_raw))
adl_filtered  = apply_butterworth_filter(calculate_vector_magnitude(adl_raw))

# -----------------------------------------------
# 5. Time-Series Construction for Simulink
# -----------------------------------------------
FS = 200 # Sampling frequency
t_fall = np.arange(len(fall_filtered)) / FS
t_adl  = np.arange(len(adl_filtered)) / FS

# Stack into Nx2 matrices for the Simulink "From Workspace" block
fall_timeseries = np.column_stack([t_fall, fall_filtered])
adl_timeseries  = np.column_stack([t_adl, adl_filtered])

# -----------------------------------------------
# 6. Export to MATLAB Format
# -----------------------------------------------
export_payload = {
    'fall_signal':    fall_timeseries,
    'adl_signal':     adl_timeseries,
    'sample_rate':    FS,
    'fsm_threshold':  6.0,  # Golden parameters from previous optimizations
    'fsm_duration':   5
}

export_path = DATA_DIR / 'sisfall_simulink_feed.mat'
sio.savemat(export_path, export_payload)

print("\n" + "="*50)
print("✅ SIMULINK EXPORT SUCCESSFUL!")
print(f"📍 Saved to: {export_path}")
print("="*50)
print("1. Open MATLAB and navigate to this folder.")
print("2. Type: load('data/sisfall_simulink_feed.mat')")
print("3. In Simulink, set your 'From Workspace' blocks to read 'fall_signal' or 'adl_signal'.")