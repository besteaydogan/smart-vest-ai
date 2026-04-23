import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------------------------
# 0. DYNAMIC DIRECTORY CONFIGURATION
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"

# Create the reports directory if it does not exist
REPORTS_DIR.mkdir(exist_ok=True)

# -----------------------------------------------
# 1. TIME AXIS CONFIGURATION
# -----------------------------------------------
sampling_rate = 100  # Sampling frequency (Fs = 100 Hz)
duration = 10        # Total duration in seconds
time = np.arange(0, duration, 1/sampling_rate)  # 10s time vector sampled every 0.01s

# -----------------------------------------------
# 2. WALKING ACTIVITY SIMULATION (0-4 seconds)
# -----------------------------------------------
# Accelerometers show rhythmic oscillations during human gait
walking_frequency = 2.0  # 2 Hz gait rhythm
walking_amplitude = 1.5  # 1.5 m/s² amplitude
walking_signal = np.sin(2 * np.pi * walking_frequency * time) * walking_amplitude

# -----------------------------------------------
# 3. SITTING ACTIVITY SIMULATION (4-7 seconds)
# -----------------------------------------------
# Minimal movement, only base sensor noise is present
sitting_signal = np.random.normal(0, 0.1, len(time))

# -----------------------------------------------
# 4. FALL EVENT SIMULATION (7-10 seconds)
# -----------------------------------------------
# A fall is characterized by a high-G impact spike
fall_impact_signal = np.zeros(len(time))
impact_start = int(7.0 * sampling_rate)  # Start of impact at 7.0s
impact_end   = int(7.5 * sampling_rate)  # End of impact at 7.5s
fall_impact_signal[impact_start:impact_end] = 8.0  # High acceleration impact spike

# -----------------------------------------------
# 5. SIGNAL COMPOSITION
# -----------------------------------------------
# Combine all activities into a single continuous stream
accel_data = np.zeros(len(time))
accel_data[:int(4*sampling_rate)] = walking_signal[:int(4*sampling_rate)]
accel_data[int(4*sampling_rate):int(7*sampling_rate)] = sitting_signal[int(4*sampling_rate):int(7*sampling_rate)]
accel_data[int(7*sampling_rate):] = fall_impact_signal[int(7*sampling_rate):]

# Add realistic IMU sensor noise (Gaussian distribution)
sensor_noise = np.random.normal(0, 0.2, len(time))
noisy_acceleration = accel_data + sensor_noise

# -----------------------------------------------
# 6. VISUALIZATION AND REPORTING
# -----------------------------------------------
plt.figure(figsize=(12, 5))
plt.plot(time, noisy_acceleration, color='steelblue', linewidth=1.2, label='Z-Axis Acceleration')

# Highlight activity zones for visual validation
plt.axvspan(0, 4, alpha=0.15, color='forestgreen', label='Walking (ADL)')
plt.axvspan(4, 7, alpha=0.15, color='royalblue', label='Sitting (ADL)')
plt.axvspan(7, 10, alpha=0.15, color='firebrick', label='Falling (Impact)')

plt.title('Synthetic IMU Data — Accelerometer Simulation', fontsize=14, fontweight='bold')
plt.xlabel('Time (seconds)', fontsize=12)
plt.ylabel('Acceleration (m/s²)', fontsize=12)
plt.legend(loc='upper left')
plt.grid(True, linestyle=':', alpha=0.7)
plt.tight_layout()

# Save the visualization to the reports folder
output_plot_path = REPORTS_DIR / 'synthetic_imu_simulation.png'
plt.savefig(output_plot_path, dpi=300)

plt.show()

# Print execution summary
print("\n" + "="*40)
print("✅ Synthetic data generation complete!")
print(f"📊 Total Data Points : {len(time)}")
print(f"⏱️ Sampling Rate    : {sampling_rate} Hz")
print(f"📍 Plot Exported to  : {output_plot_path.name}")
print("="*40)