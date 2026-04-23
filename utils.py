import numpy as np
from scipy.signal import butter, filtfilt
from scipy.fft import rfft, rfftfreq
from scipy.stats import kurtosis, skew

# -----------------------------------------------
# GLOBAL CONFIGURATIONS
# -----------------------------------------------
FS_DEFAULT = 200  # SisFall sampling frequency (Hz)
CUTOFF_HZ = 10  # Low-pass filter cutoff frequency
BUTTER_ORD = 4  # Butterworth filter order


# -----------------------------------------------
# DATA ACQUISITION & CONVERSION
# -----------------------------------------------
def read_sisfall(file_path: str) -> np.ndarray:
    """
    Reads a SisFall dataset .txt file and returns a structured numpy array.
    Handles semicolon removal and potential encoding issues.
    """
    data = []
    try:
        with open(file_path, 'r', encoding='latin-1') as f:
            for line in f:
                # Clean semi-colons and leading/trailing whitespace
                clean_line = line.strip().replace(';', '')
                if not clean_line:
                    continue

                try:
                    vals = [float(x) for x in clean_line.split(',')]
                    if len(vals) == 9:
                        data.append(vals)
                except ValueError:
                    continue
    except Exception as e:
        print(f"[ERROR] Failed to read {file_path}: {e}")
        return np.array([])

    return np.array(data)


def convert_raw_to_ms2(raw_val: np.ndarray) -> np.ndarray:
    """
    Converts ADXL345 LSB values to acceleration in m/s².
    Scaling factor: +/- 8g range with 4096 LSB/g sensitivity.
    """
    return (raw_val / 4096.0) * 9.81


# -----------------------------------------------
# SIGNAL PROCESSING
# -----------------------------------------------
def apply_butterworth_filter(data, cutoff=CUTOFF_HZ, fs=FS_DEFAULT, order=BUTTER_ORD):
    """
    Applies a zero-phase low-pass Butterworth IIR filter.
    """
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    b, a = butter(order, normal_cutoff, btype='low')
    return filtfilt(b, a, data)


def calculate_vector_magnitude(data: np.ndarray) -> np.ndarray:
    """
    Computes 3-axis vector magnitude and extracts dynamic acceleration
    by removing the DC offset (gravity component).
    """
    # Columns 3, 4, 5 represent the X, Y, Z axes of the ADXL345 accelerometer
    ax = convert_raw_to_ms2(data[:, 3])
    ay = convert_raw_to_ms2(data[:, 4])
    az = convert_raw_to_ms2(data[:, 5])

    magnitude = np.sqrt(ax ** 2 + ay ** 2 + az ** 2)
    return magnitude - np.mean(magnitude)  # Return dynamic acceleration


# -----------------------------------------------
# FEATURE ENGINEERING
# -----------------------------------------------
def extract_signal_features(accel_f, fs=200):
    """
    Extracts 28 statistical and spectral features from a filtered acceleration window.
    These features serve as the input vector for the Machine Learning model.
    """
    n = len(accel_f)
    if n == 0: return [0.0] * 28

    mean_val = np.mean(accel_f)
    std_val = np.std(accel_f) + 1e-10

    # --- Group 1: Basic Statistics (8) ---
    max_val = float(np.max(accel_f))
    min_val = float(np.min(accel_f))
    range_val = max_val - min_val
    iqr_val = float(np.percentile(accel_f, 75) - np.percentile(accel_f, 25))
    abs_mean = float(np.mean(np.abs(accel_f)))
    energy = float(np.sum(accel_f ** 2) / n)

    # --- Group 2: Shape & Distribution (4) ---
    skewness = float(skew(accel_f))
    kurt = float(kurtosis(accel_f))
    zc = float(np.sum(np.diff(np.sign(accel_f)) != 0))  # Zero-crossings
    rms = float(np.sqrt(np.mean(accel_f ** 2)))

    # --- Group 3: Percentile Distribution (3) ---
    p25, p75, p95 = [float(np.percentile(accel_f, p)) for p in [25, 75, 95]]

    # --- Group 4: Segmented Regional Maximums (3) ---
    # Divides the window into 3 equal parts to capture transient changes
    seg = n // 3
    m1 = float(np.max(np.abs(accel_f[:seg])))
    m2 = float(np.max(np.abs(accel_f[seg:2 * seg])))
    m3 = float(np.max(np.abs(accel_f[2 * seg:])))

    # --- Group 5: First & Second Order Dynamics (2) ---
    velocity_proxy = float(np.std(np.diff(accel_f)))
    jerk_proxy = float(np.std(np.diff(np.diff(accel_f))))

    # --- Group 6: Frequency Domain - FFT (4) ---
    freqs = rfftfreq(n, d=1.0 / fs)
    magn = np.abs(rfft(accel_f))
    dom_f = float(freqs[np.argmax(magn[1:]) + 1]) if len(freqs) > 1 else 0.0

    psd = magn ** 2 / (n * fs)
    psd_n = psd / (psd.sum() + 1e-10)
    entropy = float(-np.sum(psd_n * np.log(psd_n + 1e-10)))  # Spectral Entropy

    # Power in specific frequency bands
    band_0_5hz = float(psd[(freqs >= 0) & (freqs < 5)].sum())
    band_5_10hz = float(psd[(freqs >= 5) & (freqs < 10)].sum())

    # --- Group 7: Morphological Properties (4) ---
    abs_signal = np.abs(accel_f)
    peak_idx = int(np.argmax(abs_signal))
    peak_amp = float(abs_signal[peak_idx])
    peak_time = float(peak_idx / fs)
    rise_time = float(peak_idx / fs)
    fall_time = float((n - peak_idx) / fs)

    return [mean_val, std_val, max_val, min_val, range_val, iqr_val, abs_mean, energy,
            skewness, kurt, zc, rms,
            p25, p75, p95,
            m1, m2, m3,
            velocity_proxy, jerk_proxy,
            dom_f, entropy, band_0_5hz, band_5_10hz,
            peak_amp, peak_time, rise_time, fall_time]