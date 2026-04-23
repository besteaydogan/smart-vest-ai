import numpy as np
import joblib
from collections import deque
import time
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
MODELS_DIR = BASE_DIR / "models"
DATA_DIR = BASE_DIR / "veri"


# -----------------------------------------------
# 3. Lightweight Feature Extraction (19 Features)
# -----------------------------------------------
def extract_lite_features(accel_f: np.ndarray) -> list:
    """
    Extracts exactly 19 features to match the ESP32/Arduino optimized model.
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
# 4. Edge AI Decision Engine
# -----------------------------------------------
class EdgeDecisionEngine:
    def __init__(self):
        print("[SYSTEM] Initializing Edge AI Inference Engine...")

        # We trained 'best_model.pkl' with 19 features in the previous step
        model_path = MODELS_DIR / 'best_model.pkl'
        scaler_path = MODELS_DIR / 'scaler.pkl'

        if not model_path.exists() or not scaler_path.exists():
            print(f"❌ [FATAL ERROR] AI Model or Scaler missing in: {MODELS_DIR}")
            sys.exit(1)

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

        self.buffer = deque(maxlen=200)
        self.step_counter = 0

    def feed_sensor_data(self, accel_value):
        self.buffer.append(accel_value)
        self.step_counter += 1

        if len(self.buffer) < 200 or self.step_counter % 50 != 0:
            return "IDLE_BUFFERING"

        window_array = np.array(self.buffer)

        filtered_signal = apply_butterworth_filter(window_array)

        # CRITICAL FIX: Use the 19-feature extraction function!
        features = extract_lite_features(filtered_signal)

        scaled_features = self.scaler.transform([features])
        prediction = self.model.predict(scaled_features)[0]

        return "IMPACT_DETECTED" if prediction == 1 else "NOMINAL_ADL"


# -----------------------------------------------
# 5. Live Simulation Stream
# -----------------------------------------------
if __name__ == '__main__':
    engine = EdgeDecisionEngine()

    fall_files = list(DATA_DIR.rglob("F*.txt"))

    if not fall_files:
        print(f"❌ [ERROR] No test files (Fall data) found in: {DATA_DIR}")
        sys.exit(1)

    test_file = fall_files[0]

    print(f"\n[SIMULATION] Streaming '{test_file.name}' as live IMU input...\n")

    raw_data = read_sisfall(str(test_file))
    dynamic_accel_stream = calculate_vector_magnitude(raw_data)

    start_time = time.time()

    for current_tick, acc_val in enumerate(dynamic_accel_stream):
        system_status = engine.feed_sensor_data(acc_val)

        if system_status == "IMPACT_DETECTED":
            elapsed_time_sec = current_tick / 200.0
            print(f"🚨 [CRITICAL] FALL IMPACT CAPTURED!")
            print(f"⏱️ Event Timestamp: {elapsed_time_sec:.2f} seconds")
            print("💥 INFLATING AIRBAG SYSTEM 💥")
            break
    else:
        print("✅ Simulation completed. No fall events detected (Safe).")

    print(f"[METRICS] Total execution time: {time.time() - start_time:.4f} seconds")