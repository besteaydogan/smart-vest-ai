import numpy as np
import joblib
from collections import deque
from pathlib import Path
import time
import sys

# Import synced utility functions
try:
    from utils import apply_butterworth_filter, extract_signal_features
except ImportError:
    print("❌ [ERROR] 'utils.py' not found. Ensure it is in the same directory.")
    sys.exit(1)

# -----------------------------------------------
# 0. DYNAMIC DIRECTORY CONFIGURATION
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


class SmartVestEngine:
    """
    Python simulation of the real-time decision engine running on the ESP32.
    It buffers incoming sensor data, applies hybrid-sleep logic to save battery,
    and queries the Machine Learning (Random Forest) model to produce instant decisions.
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
            print(f"❌ [FATAL] Failed to load models from '{MODELS_DIR}'.")
            print(f"Details: {e}")
            sys.exit(1)

        self.window_size = window_size
        self.decision_interval = decision_interval

        # Circular buffer simulating ESP32 RAM (e.g., 1 second of data at 200Hz)
        self.buffer = deque(maxlen=self.window_size)
        self.step_count = 0
        self.last_execution_time_ms = 0.0

    def add_data_and_check(self, accel_value):
        """
        Receives a single acceleration value (1/200th of a second).
        Returns:
            0: Accumulating data (No decision yet)
            1: Normal Activity
            2: FALL DETECTED (Critical Alert)
        """
        self.buffer.append(accel_value)
        self.step_count += 1

        # Wait until the buffer is full (e.g., first 1 second of data)
        if len(self.buffer) < self.window_size:
            return 0

        # Only run the AI check every N steps (decision_interval)
        if self.step_count % self.decision_interval != 0:
            return 0

        start_time = time.time()

        raw_window = np.array(self.buffer)
        filtered_window = apply_butterworth_filter(raw_window)

        # --- HYBRID PROTECTION (Battery Saver & False Alarm Reducer) ---
        # If the maximum acceleration in the window is below 4.0 m/s², the person is barely moving.
        # Bypass the heavy AI computation and return 'Normal' immediately.
        max_accel = np.max(np.abs(filtered_window))
        if max_accel < 4.0:
            self.last_execution_time_ms = (time.time() - start_time) * 1000
            return 1

        # Extract the 28 statistical/spectral features
        features = extract_signal_features(filtered_window)

        # Scale features using the pre-trained standard scaler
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


# ===============================================
# DIAGNOSTICS & TESTING BLOCK
# ===============================================
if __name__ == "__main__":
    print("[TEST] Running Engine Diagnostics...")
    engine = SmartVestEngine()

    print("\n[TEST] Simulating sensor data stream...")
    for i in range(250):
        # Generate fake resting sensor noise
        mock_accel = np.random.normal(0, 0.5)
        status = engine.add_data_and_check(mock_accel)

        if status != 0:
            decision_str = 'FALL DETECTED!' if status == 2 else 'Normal'
            print(f"Step {i:03d}: AI Decision -> {decision_str} (Calc Time: {engine.last_execution_time_ms:.2f} ms)")

    print("\n✅ [TEST] Engine diagnostics completed successfully.")