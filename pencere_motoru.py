import numpy as np
import joblib
from collections import deque
from pathlib import Path
import time
import sys

# Sadece filtreyi utils'den alıyoruz. Özellik çıkarımını artık içeride (19 özellik) yapacağız.
try:
    from utils import apply_butterworth_filter
except ImportError:
    print("❌ [ERROR] 'utils.py' not found. Ensure it is in the same directory.")
    sys.exit(1)

# -----------------------------------------------
# 0. DYNAMIC DIRECTORY CONFIGURATION
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


# -----------------------------------------------
# 1. LIGHTWEIGHT FEATURE EXTRACTION (19 FEATURES)
# -----------------------------------------------
def extract_lite_features(accel_f: np.ndarray) -> list:
    """
    Extracts exactly 19 features to match the ESP32/Arduino optimized model.
    Bypasses heavy frequency-domain calculations to prevent dimension mismatch.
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
# 2. DECISION ENGINE CORE
# -----------------------------------------------
class SmartVestEngine:
    """
    Python simulation of the real-time decision engine running on the ESP32.
    """

    def __init__(self, model_path=MODELS_DIR / 'best_model.pkl',
                 scaler_path=MODELS_DIR / 'scaler.pkl',
                 window_size=200, decision_interval=10):

        print("[ENGINE] Initializing Smart Vest Decision Engine...")

        try:
            self.model = joblib.load(model_path)
            self.scaler = joblib.load(scaler_path)
            print("[ENGINE] AI Model and Scaler loaded successfully.")
        except Exception as e:
            print(f"❌ [FATAL] Failed to load models from '{MODELS_DIR}'.\nDetails: {e}")
            sys.exit(1)

        self.window_size = window_size
        self.decision_interval = decision_interval

        # Circular buffer simulating ESP32 RAM
        self.buffer = deque(maxlen=self.window_size)
        self.step_count = 0
        self.last_execution_time_ms = 0.0

    def add_data_and_check(self, accel_value):
        """
        Receives a single acceleration value (1/200th of a second).
        Returns: 0 (Buffering), 1 (Normal Activity), 2 (FALL DETECTED)
        """
        self.buffer.append(accel_value)
        self.step_count += 1

        if len(self.buffer) < self.window_size:
            return 0

        if self.step_count % self.decision_interval != 0:
            return 0

        start_time = time.time()

        raw_window = np.array(self.buffer)
        filtered_window = apply_butterworth_filter(raw_window)

        # --- HYBRID PROTECTION (Battery Saver) ---
        max_accel = np.max(np.abs(filtered_window))
        if max_accel < 4.0:
            self.last_execution_time_ms = (time.time() - start_time) * 1000
            return 1

        # DÜZELTME: Artık 19 özellik çıkaran fonksiyonu kullanıyoruz!
        features = extract_lite_features(filtered_window)

        # Scale features using the 19-parameter scaler
        features_scaled = self.scaler.transform([features])

        # Query the AI for Fall Probability
        probabilities = self.model.predict_proba(features_scaled)[0]
        fall_probability = probabilities[1]

        self.last_execution_time_ms = (time.time() - start_time) * 1000

        # THRESHOLD CHECK (Operational Deployment Threshold: 75%)
        if fall_probability > 0.75:
            return 2  # DANGER: FALL DETECTED
        else:
            return 1  # SAFE: Normal Activity