import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.metrics import roc_curve, auc, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
import joblib
from pathlib import Path

# -----------------------------------------------
# 0. Dinamik Klasör Yapılandırması
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

# Raporlar için klasör yoksa otomatik oluştur
REPORTS_DIR.mkdir(exist_ok=True)

# -----------------------------------------------
# 1. Model ve Verilerin Yüklenmesi
# -----------------------------------------------
print("Test verileri ve Yapay Zeka modeli yükleniyor...")

try:
    X = np.load(DATA_DIR / "X_pencereli.npy")
    y = np.load(DATA_DIR / "y_pencereli.npy")

    model = joblib.load(MODELS_DIR / "best_model.pkl")
    scaler = joblib.load(MODELS_DIR / "scaler.pkl")
except FileNotFoundError as e:
    print(f"❌ HATA: Gerekli veri veya model dosyaları bulunamadı!")
    print(f"Lütfen 'data' ve 'models' klasörlerinin tam olduğundan emin ol.\nDetay: {e}")
    exit()

# Modeli eğitirken kullandığımız aynı kurallarla test setini ayırıyoruz
_, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Test verisini ölçeklendir
X_test_scaled = scaler.transform(X_test)

# -----------------------------------------------
# 2. Tahminlerin Yapılması
# -----------------------------------------------
print("Yapay Zeka test ediliyor...")
y_pred = model.predict(X_test_scaled)
y_prob = model.predict_proba(X_test_scaled)[:, 1]  # ROC eğrisi için olasılık değerleri

# -----------------------------------------------
# 3. Kapsamlı Dashboard Çizimi
# -----------------------------------------------
fig = plt.figure(figsize=(18, 12))
gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)

# --- GRAFİK 1: ROC Eğrisi ---
ax1 = fig.add_subplot(gs[0, 0])
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
ax1.plot(fpr, tpr, color='darkorange', lw=2, label=f'AUC = {roc_auc:.3f}')
ax1.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
ax1.set(title='ROC Eğrisi (Genel Başarı)', xlabel='False Positive Rate (Yanlış Alarm)',
        ylabel='True Positive Rate (Yakalanan Düşme)')
ax1.legend(loc="lower right")
ax1.grid(True, linestyle='--', alpha=0.7)

# --- GRAFİK 2: Precision-Recall Eğrisi ---
ax2 = fig.add_subplot(gs[0, 1])
prec, rec, _ = precision_recall_curve(y_test, y_prob)
ax2.plot(rec, prec, color='green', lw=2)
ax2.set(title='Precision-Recall Eğrisi (Denge)', xlabel='Recall (Duyarlılık)', ylabel='Precision (Kesinlik)')
ax2.grid(True, linestyle='--', alpha=0.7)

# --- GRAFİK 3: Karmaşıklık Matrisi ---
ax3 = fig.add_subplot(gs[0, 2])
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Düşme'])
disp.plot(cmap='Blues', ax=ax3, colorbar=False)
ax3.set_title('Test Seti Karmaşıklık Matrisi')

# --- GRAFİK 4: Özellik Önemi (Yapay Zeka Hangi Sensör Verisine Bakıyor?) ---
ax4 = fig.add_subplot(gs[1, :])  # Alt satırı tamamen kaplasın

# utils.py içindeki 28 özelliğin isimleri
ozellik_isimleri = [
    'Ortalama', 'Std Sapma', 'Maksimum', 'Minimum', 'Aralık', 'IQR', 'Ort Mutlak', 'Enerji',
    'Çarpıklık', 'Basıklık', 'Sıfır Geçiş', 'RMS', 'Yüzdelik 25', 'Yüzdelik 75', 'Yüzdelik 95',
    'Maks Bölge 1', 'Maks Bölge 2', 'Maks Bölge 3', 'Ani Fark (İvme)', 'İvmenin İvmesi (Jerk)',
    'Dominant Frekans', 'Spektral Entropi', '0-5Hz Enerji', '5-10Hz Enerji',
    'Tepe Genliği', 'Tepe Zamanı', 'Yükselme Süresi', 'Düşüş Süresi'
]

onem_skorlari = model.feature_importances_
# En önemli ilk 15 özelliği sıralayalım
sirali_idx = np.argsort(onem_skorlari)[-15:]

renkler = ['steelblue' if i != sirali_idx[-1] else 'darkred' for i in sirali_idx]
ax4.barh([ozellik_isimleri[i] for i in sirali_idx], onem_skorlari[sirali_idx], color=renkler)
ax4.set_title('Yapay Zekanın Karar Verirken En Çok Kullandığı 15 Özellik', fontsize=14)
ax4.set_xlabel('Önem Skoru')
ax4.grid(True, axis='x', linestyle='--', alpha=0.7)

fig.suptitle('AKILLI YELEK - YAPAY ZEKA PERFORMANS RAPORU', fontsize=20, fontweight='bold', color='midnightblue')

# Raporu reports klasörüne yüksek çözünürlükte kaydet
rapor_yolu = REPORTS_DIR / "Tubitak_AI_Raporu.png"
plt.savefig(rapor_yolu, dpi=300, bbox_inches='tight')
plt.show()

print(f"\n✅ Rapor başarıyla oluşturuldu ve şuraya kaydedildi: {rapor_yolu}")