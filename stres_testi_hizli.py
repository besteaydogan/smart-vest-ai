import time
import numpy as np
import pandas as pd
import joblib
import sys
from pathlib import Path

# Merkezi yardımcı fonksiyonları içeri aktar
try:
    from utils import read_sisfall, calculate_vector_magnitude, apply_butterworth_filter
except ImportError:
    print("❌ [HATA] 'utils.py' bulunamadı. Lütfen proje ana dizininde olduğundan emin ol.")
    sys.exit(1)

# -----------------------------------------------
# 0. DİNAMİK YOL YAPILANDIRMASI
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "veri" / "sisfall" / "SisFall_dataset"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

if not DATA_DIR.exists():
    print(f"❌ [HATA] Veri seti klasörü bulunamadı: {DATA_DIR}")
    sys.exit(1)


# -----------------------------------------------
# 1. DONANIMA ÖZEL HAFİF ÖZELLİK ÇIKARIMI (19 Özellik)
# -----------------------------------------------
def extract_lite_features(accel_f: np.ndarray) -> list:
    """
    ESP32'deki boyutla eşleşmesi ve hata vermemesi için (Dimension Mismatch)
    sadece 19 temel özelliği çıkaran donanım uyumlu fonksiyon.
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
# 2. TEST AYARLARI VE MODEL YÜKLEME
# -----------------------------------------------
FS = 200
WINDOW_SIZE = 200  # 1 saniyelik pencere
STEP_SIZE = 20  # Kayan pencere adımı (Her 100ms'de bir kontrol)

print("==================================================")
print("🚀 AKILLI YELEK - HIZLANDIRILMIŞ STRES TESTİ BAŞLIYOR 🚀")
print("==================================================\n")

try:
    model = joblib.load(MODELS_DIR / 'best_model.pkl')
    scaler = joblib.load(MODELS_DIR / 'scaler.pkl')
    print("[BİLGİ] Yapay Zeka modeli ve Ölçekleyici (Scaler) başarıyla yüklendi.")
except Exception as e:
    print(f"❌ [HATA] Model dosyaları bulunamadı! Detay: {e}")
    sys.exit(1)

test_results = []
true_positives, false_negatives, false_positives, true_negatives = 0, 0, 0, 0

# Denek klasörlerini tara (SA01, SA02...)
subject_folders = sorted([k for k in DATA_DIR.iterdir() if k.is_dir() and k.name.startswith('SA')])
total_subjects = len(subject_folders)

start_time = time.time()

# -----------------------------------------------
# 3. YIĞIN (BATCH) İŞLEME DÖNGÜSÜ
# -----------------------------------------------
for idx, folder_path in enumerate(subject_folders):
    subject_name = folder_path.name
    print(f"[{idx + 1}/{total_subjects}] {subject_name} kişisinin verileri işleniyor (Batch Modu)...")

    files = sorted([d for d in folder_path.glob('*.txt')])

    for file_path in files:
        file_name = file_path.name
        true_label = "FALL" if file_name.startswith('F') else "NORMAL"

        try:
            raw_data = read_sisfall(str(file_path))
            if len(raw_data) < WINDOW_SIZE: continue
            accel_stream = calculate_vector_magnitude(raw_data)
        except Exception:
            continue

        # --- Kayan Pencereleri Toplu Halde Oluşturma ---
        windows = []
        for i in range(0, len(accel_stream) - WINDOW_SIZE, STEP_SIZE):
            windows.append(accel_stream[i:i + WINDOW_SIZE])

        if not windows: continue

        # 1. Hibrit Kapı (Güç Tasarrufu): Maksimum ivmesi 4.0 m/s^2'den küçük pencereleri tamamen atla [Alıntı: 1888]
        valid_windows = [w for w in windows if np.max(np.abs(apply_butterworth_filter(w))) >= 4.0]

        detection_triggered = False

        if len(valid_windows) > 0:
            # 2. Sadece şüpheli pencereler için 19 özellik çıkar
            feature_matrix = [extract_lite_features(apply_butterworth_filter(w)) for w in valid_windows]
            features_scaled = scaler.transform(feature_matrix)

            # 3. Yapay zekadan sınıflandırma olasılıklarını iste [Alıntı: 1890]
            probabilities = model.predict_proba(features_scaled)[:, 1]  # "DÜŞME" sınıfının olasılığı

            # 4. Yüksek Güven (High Confidence) Eşiği Uygula (0.85) [Alıntı: 2243]
            if np.any(probabilities > 0.85):
                detection_triggered = True

        # --- SONUÇ DEĞERLENDİRME ---
        result_code = ""
        if true_label == "FALL" and detection_triggered:
            true_positives += 1;
            result_code = "TP"
        elif true_label == "FALL" and not detection_triggered:
            false_negatives += 1;
            result_code = "FN"
        elif true_label == "NORMAL" and detection_triggered:
            false_positives += 1;
            result_code = "FP"
        elif true_label == "NORMAL" and not detection_triggered:
            true_negatives += 1;
            result_code = "TN"

        test_results.append({
            "Subject": subject_name,
            "File": file_name,
            "True_Label": true_label,
            "Classification": result_code
        })

end_time = time.time()

# -----------------------------------------------
# 4. RAPORLAMA VE CSV ÇIKTISI
# -----------------------------------------------
csv_export_path = REPORTS_DIR / "stress_test_results_v2.csv"
df = pd.DataFrame(test_results)
df.to_csv(csv_export_path, index=False)

total_files = true_positives + false_negatives + false_positives + true_negatives
sensitivity = (true_positives / (true_positives + false_negatives)) * 100 if (
                                                                                         true_positives + false_negatives) > 0 else 0
specificity = (true_negatives / (true_negatives + false_positives)) * 100 if (
                                                                                         true_negatives + false_positives) > 0 else 0

print("\n==================================================")
print("📊 HIZLANDIRILMIŞ STRES TESTİ TAMAMLANDI!")
print(f"⏱️ Toplam Süre: {(end_time - start_time):.1f} saniye")
print(f"📁 İncelenen Toplam Dosya: {total_files}")
print("==================================================")
print(f"✅ Doğru Yakalanan Düşme (TP): {true_positives}")
print(f"❌ Kaçırılan Düşme (FN)      : {false_negatives}")
print(f"✅ Doğru Normal Hareket (TN) : {true_negatives}")
print(f"⚠️ Yanlış Alarm (FP)         : {false_positives}")
print("--------------------------------------------------")
print(f"🎯 Duyarlılık (Güvenlik Oranı)   : %{sensitivity:.1f}")
print(f"🛡️ Özgüllük (Güvenilirlik Oranı) : %{specificity:.1f}")
print("==================================================")
print(f"📄 Detaylı sonuçlar '{csv_export_path.name}' adlı dosyaya kaydedildi.")