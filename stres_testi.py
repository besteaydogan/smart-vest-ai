import os
import time
import numpy as np
import pandas as pd
from pathlib import Path
import sys

# Merkezi fonksiyonları ve Motoru (Engine) içeri aktar
try:
    from pencere_motoru import SmartVestEngine
    from utils import read_sisfall, calculate_vector_magnitude
except ImportError as e:
    print(f"❌ [ERROR] Missing dependencies: {e}")
    print("Ensure 'smart_vest_engine.py' and 'utils.py' are in the project root.")
    sys.exit(1)

# --- 0. DİNAMİK YOL YAPILANDIRMASI ---
BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "veri" / "sisfall" / "SisFall_dataset"
REPORTS_DIR = BASE_DIR / "reports"

# Rapor klasörü yoksa oluştur
REPORTS_DIR.mkdir(exist_ok=True)

if not DATASET_DIR.exists():
    print(f"❌ [ERROR] Dataset directory not found: {DATASET_DIR}")
    sys.exit(1)

# --- AYARLAR ---
FS = 200  # Örnekleme frekansı

print("==================================================")
print("🚀 SMART VEST - AUTOMATED STRESS TEST STARTING 🚀")
print("==================================================\n")

# Motoru sadece bir kez başlatıyoruz
engine = SmartVestEngine(decision_interval=20)

test_logs = []
true_positives = 0  # TP
false_negatives = 0  # FN
false_positives = 0  # FP
true_negatives = 0  # TN

# Denek klasörlerini tara (SA01, SA02...)
subject_folders = sorted([k for k in DATASET_DIR.iterdir() if k.is_dir() and k.name.startswith('SA')])
total_subjects = len(subject_folders)

start_time_total = time.time()

for idx, folder_path in enumerate(subject_folders):
    subject_name = folder_path.name
    print(f"[{idx + 1}/{total_subjects}] Testing data for subject: {subject_name}...")

    files = sorted([d for d in folder_path.glob('*.txt')])

    for file_path in files:
        file_name = file_path.name
        ground_truth = "FALL" if file_name.startswith('F') else "NORMAL"

        # 1. Dosyayı oku
        try:
            raw_data = read_sisfall(str(file_path))
            if len(raw_data) < 500:
                continue
            accel_stream = calculate_vector_magnitude(raw_data)
        except Exception:
            continue

        # 2. MOTORU SIFIRLA! (Önceki dosyanın verisi tamponda kalmasın)
        engine.buffer.clear()
        engine.step_count = 0

        # 3. Dosyayı saniye saniye motora yedir
        is_detected = False
        detection_step = 0

        for step, accel_val in enumerate(accel_stream):
            decision = engine.add_data_and_check(accel_val)

            if decision == 2:  # DÜŞME TESPİT EDİLDİ
                is_detected = True
                detection_step = step
                break

        # 4. Sonuçları Değerlendir
        status_code = ""
        latency_ms = 0.0

        if ground_truth == "FALL" and is_detected:
            true_positives += 1
            status_code = "TP"

            # Gecikme (Latency) hesaplaması
            impact_step = 0
            for i, val in enumerate(engine.buffer):
                if abs(val) > 6.0:
                    impact_step = step - len(engine.buffer) + i
                    break
            latency_ms = ((step - impact_step) / FS) * 1000 if impact_step > 0 else 0

        elif ground_truth == "FALL" and not is_detected:
            false_negatives += 1
            status_code = "FN"

        elif ground_truth == "NORMAL" and is_detected:
            false_positives += 1
            status_code = "FP"

        elif ground_truth == "NORMAL" and not is_detected:
            true_negatives += 1
            status_code = "TN"

        # Rapor için günlüklere ekle
        test_logs.append({
            "Subject": subject_name,
            "File": file_name,
            "Ground_Truth": ground_truth,
            "AI_Decision": "FALL" if is_detected else "NORMAL",
            "Result": status_code,
            "Detection_Time_sec": detection_step / FS if is_detected else None,
            "Latency_ms": latency_ms if is_detected else None
        })

end_time_total = time.time()

# --- RAPORLAMA ---
csv_path = REPORTS_DIR / "stress_test_results.csv"
results_df = pd.DataFrame(test_logs)
results_df.to_csv(csv_path, index=False)

total_files = true_positives + false_negatives + false_positives + true_negatives
sensitivity = (true_positives / (true_positives + false_negatives)) * 100 if (
                                                                                         true_positives + false_negatives) > 0 else 0
specificity = (true_negatives / (true_negatives + false_positives)) * 100 if (
                                                                                         true_negatives + false_positives) > 0 else 0

print("\n==================================================")
print("📊 STRESS TEST COMPLETED!")
print(f"⏱️ Total Duration: {(end_time_total - start_time_total):.1f} seconds")
print(f"📁 Total Files Analyzed: {total_files}")
print("==================================================")
print(f"✅ True Positives (TP): {true_positives}")
print(f"❌ False Negatives (FN): {false_negatives}  <-- Missed Falls!")
print(f"✅ True Negatives (TN) : {true_negatives}")
print(f"⚠️ False Positives (FP): {false_positives}  <-- False Alarms!")
print("--------------------------------------------------")
print(f"🎯 Sensitivity (Fall Detection) : {sensitivity:.1f}%")
print(f"🛡️ Specificity (ADL Discrimination): {specificity:.1f}%")
print("==================================================")
print(f"📄 Detailed results saved to: {csv_path}")