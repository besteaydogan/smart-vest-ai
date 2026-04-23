import numpy as np
import sys
from pathlib import Path
from collections import Counter

# imbalanced-learn kütüphanesi yoksa uyar
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.pipeline import Pipeline
except ImportError:
    print("❌ [FATAL ERROR] 'imbalanced-learn' library is missing.")
    print("👉 Lütfen terminali açıp şu komutu çalıştırın: pip install imbalanced-learn")
    sys.exit(1)

# -----------------------------------------------
# 0. DYNAMIC DIRECTORY CONFIGURATION
# -----------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

if not DATA_DIR.exists():
    print(f"❌ [ERROR] Data directory not found at: {DATA_DIR}")
    sys.exit(1)

# -----------------------------------------------
# 1. LOAD IMBALANCED DATA
# -----------------------------------------------
print("[1/4] Loading raw windowed data...")
try:
    X_imbalanced = np.load(DATA_DIR / "X_pencereli.npy")
    y_imbalanced = np.load(DATA_DIR / "y_pencereli.npy")
except FileNotFoundError:
    print("❌ [ERROR] 'X_pencereli.npy' or 'y_pencereli.npy' not found!")
    print("Lütfen önce Kayan Pencere (Sliding Window) scriptini çalıştırın.")
    sys.exit(1)

print(f"   -> Original Shape: {X_imbalanced.shape}")
counter_before = Counter(y_imbalanced)
print(f"   -> Class Distribution Before: Normal(0): {counter_before[0]} | Fall(1): {counter_before[1]}")

# -----------------------------------------------
# 2. CONFIGURE BALANCING PIPELINE (SMOTE + UNDERSAMPLING)
# -----------------------------------------------
print("\n[2/4] Initializing SMOTE and RandomUnderSampler pipeline...")
# Çok fazla "Normal" verisi varsa RAM'i şişirmemek için önce onları biraz azaltıyoruz,
# sonra az olan "Düşme" verilerini SMOTE (Sentetik Veri Üretimi) ile çoğaltıyoruz.

# 1. Adım: Normal (0) sınıfını 10.000 veya düşme sayısının 5 katına indir (hangisi büyükse)
target_majority = max(10000, counter_before[1] * 5)
if counter_before[0] > target_majority:
    under_sampler = RandomUnderSampler(sampling_strategy={0: target_majority}, random_state=42)
else:
    # Eğer zaten azsa hiç dokunma
    under_sampler = RandomUnderSampler(sampling_strategy='auto', random_state=42)

# 2. Adım: Düşme (1) sınıfını, Normal (0) sınıfının sayısına eşitleyecek kadar Sentetik Veri üret
smote = SMOTE(sampling_strategy='minority', random_state=42)

# Boru hattını birleştir
balancing_pipeline = Pipeline(steps=[('u', under_sampler), ('s', smote)])

# -----------------------------------------------
# 3. APPLY BALANCING
# -----------------------------------------------
print("[3/4] Applying data balancing (This may take a moment)...")
X_balanced, y_balanced = balancing_pipeline.fit_resample(X_imbalanced, y_imbalanced)

counter_after = Counter(y_balanced)
print(f"   -> New Shape: {X_balanced.shape}")
print(f"   -> Class Distribution After: Normal(0): {counter_after[0]} | Fall(1): {counter_after[1]}")

# -----------------------------------------------
# 4. EXPORT BALANCED DATA
# -----------------------------------------------
print("\n[4/4] Saving balanced dataset...")
x_out_path = DATA_DIR / "X_balanced.npy"
y_out_path = DATA_DIR / "y_balanced.npy"

np.save(x_out_path, X_balanced)
np.save(y_out_path, y_balanced)

print("\n" + "="*50)
print("✅ DATA BALANCING COMPLETE!")
print(f"📍 Saved to: {DATA_DIR.name}/")
print("="*50)
print("Artık 'train_model.py' dosyanı hatasız bir şekilde çalıştırabilirsin!")