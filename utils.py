# utils.py — Merkezi Yardımcı Kütüphanesi

import numpy as np
from scipy.signal import butter, filtfilt

from scipy.fft import rfft, rfftfreq
from scipy.stats import kurtosis, skew

FS_DEFAULT = 200  # SisFall örnekleme frekansı
CUTOFF_HZ = 10  # Butterworth kesim frekansı
BUTTER_ORD = 4  # Filtre mertebesi


def sisfall_oku(dosya_yolu: str) -> np.ndarray:
    '''SisFall .txt dosyasını okur, 9 sütunlu numpy dizisi döner.'''
    veriler = []
    with open(dosya_yolu, 'r', encoding='latin-1') as f:  # Az önce çözdüğümüz zırhlı versiyonu ekledim!
        for satir in f:
            satir = satir.strip().replace(';', '')
            if not satir: continue

            try:
                vals = [float(x) for x in satir.split(',')]
                if len(vals) == 9:
                    veriler.append(vals)
            except ValueError:
                continue
    return np.array(veriler)


def ham_cevir(ham: np.ndarray) -> np.ndarray:
    '''LSB değerini m/s2 cinsine çevir. (+/-8g, 4096 LSB/g)'''
    return (ham / 4096.0) * 9.81


def butterworth_filtre(veri, cutoff=CUTOFF_HZ, fs=FS_DEFAULT, order=BUTTER_ORD):
    '''Alçak geçiren Butterworth IIR filtresi.'''
    nyq = fs / 2.0
    b, a = butter(order, cutoff / nyq, btype='low')
    return filtfilt(b, a, veri)


def vektor_ivme(veri: np.ndarray) -> np.ndarray:
    '''3 eksen vektörü büyüklüğünden yerçekimini çıkar.'''
    x = ham_cevir(veri[:, 3])
    y = ham_cevir(veri[:, 4])
    z = ham_cevir(veri[:, 5])
    mag = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    return mag - np.mean(mag)  # Dinamik ivme


def ozellik_cikar(ivme_f, fs=200):
    '''28 farklı özellik çıkarır. ML modelinin beyni bu verilerle beslenir.'''
    n = len(ivme_f)
    ort = np.mean(ivme_f)
    std = np.std(ivme_f) + 1e-10

    # ── Grup 1: Temel istatistik (8) ──
    maks = float(np.max(ivme_f))
    mini = float(np.min(ivme_f))
    aralik = maks - mini
    iqr = float(np.percentile(ivme_f, 75) - np.percentile(ivme_f, 25))
    ort_m = float(np.mean(np.abs(ivme_f)))
    enerji = float(np.sum(ivme_f ** 2) / n)

    # ── Grup 2: Şekil istatistikleri (4) ──
    carp = float(skew(ivme_f))
    bask = float(kurtosis(ivme_f))
    sg = float(np.sum(np.diff(np.sign(ivme_f)) != 0))
    rms = float(np.sqrt(np.mean(ivme_f ** 2)))

    # ── Grup 3: Yüzdelikler (3) ──
    p25, p75, p95 = [float(np.percentile(ivme_f, p)) for p in [25, 75, 95]]

    # ── Grup 4: Bölgesel maks (3) (Pencerenin 3'te 1'lik dilimleri) ──
    b = n // 3
    m1 = float(np.max(np.abs(ivme_f[:b])))
    m2 = float(np.max(np.abs(ivme_f[b:2 * b])))
    m3 = float(np.max(np.abs(ivme_f[2 * b:])))

    # ── Grup 5: Dinamik (2) (İvmenin ivmesi) ──
    fark_std = float(np.std(np.diff(ivme_f)))
    fark2_std = float(np.std(np.diff(np.diff(ivme_f))))

    # ── Grup 6: Frekans - FFT (4) ──
    freqs = rfftfreq(n, d=1.0 / fs)
    magn = np.abs(rfft(ivme_f))
    dom_f = float(freqs[np.argmax(magn[1:]) + 1]) if len(freqs) > 1 else 0.0
    psd = magn ** 2 / (n * fs)
    psd_n = psd / (psd.sum() + 1e-10)
    sp_ent = float(-np.sum(psd_n * np.log(psd_n + 1e-10)))
    b05 = float(psd[(freqs >= 0) & (freqs < 5)].sum())
    b510 = float(psd[(freqs >= 5) & (freqs < 10)].sum())

    # ── Grup 7: Geçiş morfolojisi (4) ──
    abs_v = np.abs(ivme_f)
    tepe_idx = int(np.argmax(abs_v))
    tepe_genl = float(abs_v[tepe_idx])
    tepe_zaman = float(tepe_idx / fs)
    yuks_sure = float(tepe_idx / fs)
    dus_sure = float((n - tepe_idx) / fs)

    return [ort, std, maks, mini, aralik, iqr, ort_m, enerji,
            carp, bask, sg, rms,
            p25, p75, p95,
            m1, m2, m3,
            fark_std, fark2_std,
            dom_f, sp_ent, b05, b510,
            tepe_genl, tepe_zaman, yuks_sure, dus_sure]