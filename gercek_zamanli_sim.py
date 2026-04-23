import numpy as np
import matplotlib.pyplot as plt
import time
import sys
from pathlib import Path

# Import the engine and centralized utilities
try:
    from pencere_motoru import SmartVestEngine  # Make sure your engine file is named this
    from utils import read_sisfall, calculate_vector_magnitude
except ImportError as e:
    print(f"❌ [ERROR] Import failed: {e}")
    print("Ensure 'smart_vest_engine.py' and 'utils.py' are in the same directory.")
    sys.exit(1)

# -----------------------------------------------
# 0. DYNAMIC FILE SELECTION
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "veri"

# Automatically find the first available fall file (F*.txt)
fall_files = list(DATA_DIR.rglob("F*.txt"))

if fall_files:
    FILE_PATH = fall_files[0]
    print(f"[INFO] Real SisFall file located: {FILE_PATH.name}")
    REAL_DATA_AVAILABLE = True
else:
    print(f"⚠️ [WARNING] No fall files found in '{DATA_DIR}'!")
    print("Simulation will start using SYNTHETIC fallback data...")
    REAL_DATA_AVAILABLE = False
    FILE_PATH = None

FS = 200


# -----------------------------------------------
# 1. IoT CLOUD CONNECTION (MOCK)
# -----------------------------------------------
class MockMQTTClient:
    """Simulates an IoT Cloud connection via MQTT protocol."""

    def __init__(self):
        self.connected = False

    def connect(self):
        print("[MQTT] Initializing connection to cloud server...")
        time.sleep(0.5)  # Simulate network delay
        self.connected = True
        print("[MQTT] ✅ Connection established successfully!")

    def publish(self, topic, message):
        if self.connected:
            print(f"\n🚨 >>>> [MQTT PUBLISH] Topic: {topic} | Payload: {message} <<<< 🚨\n")


# -----------------------------------------------
# 2. SYSTEM INITIALIZATION
# -----------------------------------------------
# decision_interval=20 means the AI runs a check every 0.1s (at 200Hz)
engine = SmartVestEngine(decision_interval=20)
mqtt = MockMQTTClient()
mqtt.connect()

if REAL_DATA_AVAILABLE:
    raw_data = read_sisfall(str(FILE_PATH))
    accel_stream = calculate_vector_magnitude(raw_data)
else:
    # SYNTHETIC FALLBACK (If no files are found)
    t_mock = np.arange(0, 15, 1 / FS)
    accel_stream = np.random.normal(0, 0.5, len(t_mock))
    accel_stream[int(7.0 * FS):int(7.2 * FS)] = 8.5  # Simulate impact at 7s

total_samples = len(accel_stream)
time_axis = np.arange(total_samples) / FS

# -----------------------------------------------
# 3. REAL-TIME ENGINE EXECUTION
# -----------------------------------------------
print("\n[ENGINE] Processing real-time sensor stream...")
start_exec = time.time()

state_history = []
fall_captured = False
detection_timestamp = None

for i, accel_val in enumerate(accel_stream):
    # Feed data to the engine byte-by-byte
    status = engine.add_data_and_check(accel_val)

    # Track AI state history for plotting
    if status == 0 and len(state_history) > 0:
        state_history.append(state_history[-1])
    elif status == 0:
        state_history.append(1)  # Default to Normal
    else:
        state_history.append(status)

    # Trigger IoT Alarm on the VERY FIRST fall detection
    if status == 2 and not fall_captured:
        fall_captured = True
        detection_timestamp = i / FS
        mqtt.publish("smart_vest/alarm", f'{{"status": "CRITICAL_FALL", "timestamp_sec": {detection_timestamp:.2f}}}')

end_exec = time.time()
print(f"[ENGINE] Stream processing complete. (Execution time: {(end_exec - start_exec):.3f} seconds)")

# -----------------------------------------------
# 4. VISUALIZATION DASHBOARD
# -----------------------------------------------
fig, (ax_sig, ax_state) = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
fig.canvas.manager.set_window_title('Smart Vest IoT Engine Simulation')

# Plot 1: Sensor Stream
ax_sig.plot(time_axis, accel_stream, color='steelblue', lw=1.5, label='Dynamic Vector Acceleration')
ax_sig.axhline(4.0, color='darkorange', linestyle=':', alpha=0.8, label='Hybrid Sleep Wake-up (4.0)')
ax_sig.axhline(6.0, color='firebrick', linestyle='--', alpha=0.5, label='Critical FSM Threshold (6.0)')

if fall_captured:
    ax_sig.axvline(detection_timestamp, color='darkred', lw=2.5, label=f'Alarm Triggered @ {detection_timestamp:.2f}s')
    ax_sig.set_facecolor('#fff0f0')  # Danger tint

title_suffix = FILE_PATH.name if REAL_DATA_AVAILABLE else "SYNTHETIC FALLBACK"
ax_sig.set_title(f"Real-Time Sensor Stream ({title_suffix})", fontweight='bold')
ax_sig.set_ylabel("Acceleration (m/s²)")
ax_sig.legend(loc='upper right')
ax_sig.grid(True, linestyle=':', alpha=0.6)

# Plot 2: AI Decision Timeline
ax_state.step(time_axis, state_history, color='firebrick' if fall_captured else 'seagreen', lw=2)
ax_state.set_ylim(0.5, 2.5)
ax_state.set_yticks([1, 2])
ax_state.set_yticklabels(['Normal (1)', 'FALL DETECTED (2)'], fontweight='bold')
ax_state.set_title("Edge AI Decision Timeline")
ax_state.set_xlabel("Time (seconds)")
ax_state.grid(True, axis='y', linestyle=':', alpha=0.6)

plt.tight_layout()
plt.show()