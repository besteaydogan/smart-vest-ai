import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib
import time
import sys
from pathlib import Path

# -----------------------------------------------
# 0. Dinamik Klasör Yapılandırması
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Çıktı klasörlerini güvence altına al
MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

# -----------------------------------------------
# 1. Dengeli Veri Setini Yükle
# -----------------------------------------------
print("[1/7] Dengeli veri seti (Balanced Dataset) yükleniyor...")
try:
    X = np.load(DATA_DIR / "X_balanced.npy")
    y = np.load(DATA_DIR / "y_balanced.npy")
    print(f"   -> Veri Boyutu: {X.shape} (Örneklem, Özellik)")
except FileNotFoundError:
    print(f"❌ [HATA] Dengeli veri setleri '{DATA_DIR.name}/' klasöründe bulunamadı.")
    sys.exit(1)

# -----------------------------------------------
# 2. Eğitim ve Test Ayrımı
# -----------------------------------------------
print("\n[2/7] Veriler Eğitim (Train) ve Test setlerine ayrılıyor...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   -> Eğitim Seti : {len(X_train)} pencere")
print(f"   -> Test Seti   : {len(X_test)} pencere")

# -----------------------------------------------
# 3. Özellik Ölçeklendirme (Feature Scaling)
# -----------------------------------------------
print("\n[3/7] Özellikler donanım uyumluluğu için ölçeklendiriliyor (StandardScaler)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# -----------------------------------------------
# 4. Yapay Zeka Model Eğitimi (Random Forest)
# -----------------------------------------------
print("\n[4/7] Uçta Yapay Zeka (Edge AI) Modeli Eğitiliyor. Lütfen bekleyin...")
start_time = time.time()

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=15,
    random_state=42,
    n_jobs=-1,
    class_weight='balanced'
)
model.fit(X_train_scaled, y_train)

end_time = time.time()
print(f"   -> Eğitim başarıyla tamamlandı! (Geçen Süre: {end_time - start_time:.1f} saniye)")

# -----------------------------------------------
# 5. Performans Değerlendirmesi
# -----------------------------------------------
print("\n[5/7] Model test verileri üzerinde değerlendiriliyor...")
y_pred = model.predict(X_test_scaled)

print("\n========== MODEL PERFORMANS RAPORU ==========")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Fall']))

# -----------------------------------------------
# 6. Karmaşıklık Matrisi (Confusion Matrix)
# -----------------------------------------------
print("\n[6/7] Karmaşıklık matrisi görselleştiriliyor ve kaydediliyor...")
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm, cmap='Blues')

ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(['Normal', 'Fall'], fontsize=11)
ax.set_yticklabels(['Normal', 'Fall'], fontsize=11)
ax.set_xlabel('AI Prediction', fontsize=12, fontweight='bold')
ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
ax.set_title('Real-Time (Windowed) Fall Detection Matrix', fontsize=14, pad=15)

# Matris içindeki sayıları virgüllü (ör: 1,500) formatta yazdır
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}",
                ha='center', va='center',
                fontsize=16, fontweight='bold',
                color='white' if cm[i, j] > cm.max()/2 else 'black')

plt.colorbar(im)
plt.tight_layout()

plot_path = REPORTS_DIR / "balanced_confusion_matrix.png"
plt.savefig(plot_path, dpi=300)
print(f"   -> Grafik şuraya kaydedildi: {plot_path.name}")
plt.show()

# -----------------------------------------------
# 7. Model ve Ölçekleyiciyi Dışa Aktar (Export)
# -----------------------------------------------
print("\n[7/7] Model ve Ölçekleyici donanım simülasyonu için kaydediliyor...")

model_path = MODELS_DIR / 'best_model.pkl'
scaler_path = MODELS_DIR / 'scaler.pkl'

joblib.dump(model, model_path)
joblib.dump(scaler, scaler_path)

print(f"\n✅ [BAŞARILI] Modeller '{MODELS_DIR.name}/' klasörüne başarıyla kilitlendi!")
print("Bu modeller artık gerçek zamanlı test (Stres Testi) ve C++ dönüştürme için hazırdır.")