import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import joblib
import time
from pathlib import Path

# -----------------------------------------------
# 0. Dinamik Klasör Yapılandırması
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"     # Verilerin okunacağı klasör
MODELS_DIR = BASE_DIR / "models" # Modelin kaydedileceği klasör

# Modeller klasörü yoksa otomatik oluştur
MODELS_DIR.mkdir(exist_ok=True)

# -----------------------------------------------
# 1. Devasa Veri Setini Yükle
# -----------------------------------------------
print("1. Veri seti yükleniyor...")

try:
    # Verileri data klasöründen çekiyoruz
    X = np.load(DATA_DIR / "X_pencereli.npy")
    y = np.load(DATA_DIR / "y_pencereli.npy")
    print(f"   -> Veri boyutu: {X.shape} (Örnek Sayısı, Özellik Sayısı)")
except FileNotFoundError:
    print(f"\n❌ HATA: Veri dosyaları bulunamadı!")
    print(f"Lütfen 'X_pencereli.npy' ve 'y_pencereli.npy' dosyalarının '{DATA_DIR}' içinde olduğundan emin ol.")
    print("Önce veri hazırlama (pencereleme) scriptini çalıştırman gerekebilir.")
    exit()

# -----------------------------------------------
# 2. Eğitim ve Test Ayrımı (%80 Eğitim, %20 Test)
# -----------------------------------------------
print("\n2. Veriler Eğitim ve Test olarak ikiye ayrılıyor...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"   -> Eğitim Seti: {len(X_train)} pencere")
print(f"   -> Test Seti:   {len(X_test)} pencere")

# -----------------------------------------------
# 3. Ölçeklendirme (Çok Önemli!)
# 28 özelliğin (frekans, ivme vb.) boyutları farklıdır.
# Hepsini aynı matematiksel dile çeviriyoruz.
# -----------------------------------------------
print("\n3. Özellikler ölçeklendiriliyor (StandardScaler)...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# -----------------------------------------------
# 4. Model Eğitimi (Random Forest)
# -----------------------------------------------
print("\n4. Yapay Zeka Modeli Eğitiliyor (Bu işlem bilgisayarının hızına göre biraz sürebilir)...")
basla = time.time()

# n_jobs=-1 parametresi bilgisayarının tüm işlemci çekirdeklerini kullanıp eğitimi hızlandırır
model = RandomForestClassifier(n_estimators=150, max_depth=15, random_state=42, n_jobs=-1, class_weight='balanced')
model.fit(X_train_scaled, y_train)

bitis = time.time()
print(f"   -> Eğitim başarıyla tamamlandı! (Süre: {bitis - basla:.1f} saniye)")

# -----------------------------------------------
# 5. Test ve Değerlendirme
# -----------------------------------------------
print("\n5. Model test verileri üzerinde sınava sokuluyor...")
y_pred = model.predict(X_test_scaled)

print("\n========== MODEL PERFORMANSI ==========")
print(classification_report(y_test, y_pred, target_names=['Normal', 'Düşme']))

# -----------------------------------------------
# 6. Karmaşıklık Matrisi (Confusion Matrix) Çizimi
# -----------------------------------------------
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(cm, cmap='Blues')

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Normal', 'Düşme'])
ax.set_yticklabels(['Normal', 'Düşme'])
ax.set_xlabel('Yapay Zekanın Tahmini', fontsize=12)
ax.set_ylabel('Gerçek Durum', fontsize=12)
ax.set_title('Gerçek Zamanlı (Pencereli) Düşme Tespiti Matrisi', fontsize=14)

# Matris içindeki sayıları okunaklı formatta yazdır
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{cm[i, j]:,}",
                ha='center', va='center',
                fontsize=14, fontweight='bold',
                color='white' if cm[i, j] > cm.max()/2 else 'black')

plt.colorbar(im)
plt.tight_layout()
plt.show()

# -----------------------------------------------
# 7. Modelin ve Ölçekleyicinin Kaydedilmesi (DİNAMİK YOL)
# -----------------------------------------------
model_yolu = MODELS_DIR / 'best_model.pkl'
scaler_yolu = MODELS_DIR / 'scaler.pkl'

joblib.dump(model, model_yolu)
joblib.dump(scaler, scaler_yolu)

print(f"\n[BAŞARILI] Modeller kaydedildi!")
print(f"   -> {model_yolu}")
print(f"   -> {scaler_yolu}")
print("Bu iki dosya, yeleğin beynini Simulink/ESP32 ortamına taşımak için kullanılacak.")