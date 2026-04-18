import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import accuracy_score, f1_score
import time
from pathlib import Path

# -----------------------------------------------
# 0. Dinamik Klasör Yapılandırması
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"

REPORTS_DIR.mkdir(exist_ok=True)

print("🧪 LOSO-CV (Leave-One-Subject-Out) Akademik Doğrulama Başlıyor...")
print("Bu işlem 23 farklı denek için ayrı ayrı eğitim yapacağından biraz zaman alabilir.\n")

# -----------------------------------------------
# 1. Verileri ve Kişi Kimliklerini Yükle
# -----------------------------------------------
try:
    X = np.load(DATA_DIR / "X_pencereli.npy")
    y = np.load(DATA_DIR / "y_pencereli.npy")
    groups = np.load(DATA_DIR / "kisi_id_pencereli.npy")
    print(f"✅ Veri seti başarıyla yüklendi: {len(X)} pencere, {len(np.unique(groups))} denek.")
except FileNotFoundError:
    print(f"❌ HATA: Veri dosyaları '{DATA_DIR}' klasöründe bulunamadı!")
    exit()

# -----------------------------------------------
# 2. LOSO Kurulumu
# -----------------------------------------------
logo = LeaveOneGroupOut()
scaler = StandardScaler()

# Bilgisayarının tüm çekirdeklerini kullanması için n_jobs=-1
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=15,
    random_state=42,
    class_weight='balanced',
    n_jobs=-1
)

loso_sonuclari = []
basla_zaman = time.time()

# -----------------------------------------------
# 3. Zorlu Eğitim Döngüsü
# -----------------------------------------------
# Denek sayısı kadar (23) döngü dönecek
for i, (train_index, test_index) in enumerate(logo.split(X, y, groups)):
    kisi_id = groups[test_index[0]]
    print(f"[{i + 1}/{len(np.unique(groups))}] Kişi {kisi_id} teste ayrıldı. Diğerleriyle eğitim yapılıyor...")

    X_train, X_test = X[train_index], X[test_index]
    y_train, y_test = y[train_index], y[test_index]

    # Her döngüde kişiden bağımsız ölçeklendirme
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Modeli Eğit
    model.fit(X_train_scaled, y_train)

    # Hiç görmediği o 1 kişiyi test et
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred) * 100
    f1 = f1_score(y_test, y_pred) * 100

    loso_sonuclari.append({
        "Denek_ID": int(kisi_id),
        "Dogruluk": acc,
        "F1_Skor": f1
    })

    print(f"   -> Sonuç: Accuracy: %{acc:.2f} | F1: %{f1:.2f}")

# -----------------------------------------------
# 4. Raporlama ve Kaydetme
# -----------------------------------------------
toplam_sure = time.time() - basla_zaman
df_loso = pd.DataFrame(loso_sonuclari)

# Sonuçları reports klasörüne kaydet (Plotting scriptleri için)
df_loso.to_csv(REPORTS_DIR / "loso_cv_sonuclari.csv", index=False)

print("\n" + "=" * 50)
print(f"🏆 LOSO-CV TAMAMLANDI! (Süre: {toplam_sure / 60:.1f} dakika)")
print(f"📊 GERÇEK DÜNYA (KİŞİ BAĞIMSIZ) GENEL BAŞARI: %{df_loso['Dogruluk'].mean():.2f}")
print(f"🎯 GENEL F1-SKOR ORTALAMASI: %{df_loso['F1_Skor'].mean():.2f}")
print(f"📄 Detaylı rapor '{REPORTS_DIR}/loso_cv_sonuclari.csv' dosyasına kaydedildi.")
print("=" * 50)