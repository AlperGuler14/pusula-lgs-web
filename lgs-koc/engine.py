# Milestone 4: XGBoost sınıflandırıcılar + 5-katlı CV ile seçilen regresör + dinamik planlayıcı
import json, math, warnings
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import classification_report, mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

SEED = 42
dosya_adi = Path('temizlenmis_lgs_verisi.csv')
if not dosya_adi.exists():
    raise FileNotFoundError('temizlenmis_lgs_verisi.csv bulunamadı; önce veri seti hücresini çalıştırın.')
df = pd.read_csv(dosya_adi)

NET_MAX = {'matematik': 20, 'turkce': 20, 'fen': 20, 'inkilap': 10, 'din': 10, 'ingilizce': 10}
DERSLER = list(NET_MAX)
NET_KOLONLARI = [f'{d}_net' for d in DERSLER]
ZAYIF_ESIGI = {d: 0.60 * m for d, m in NET_MAX.items()}      # %60 -> 12 / 6 net
ETIKET_KOLONLARI = [f'{d}_zayif_mi' for d in DERSLER]
KIMLIK = [c for c in ['ogrenci_id', 'ad', 'soyad', 'ad_soyad', 'il', 'ilce', 'sinif'] if c in df.columns]

# --- ders netlerini geçerli aralığa kırp, eksik net satırlarını at ---
once = len(df)
df = df.dropna(subset=NET_KOLONLARI).copy()
for d in DERSLER:
    df[f'{d}_net'] = df[f'{d}_net'].clip(0, NET_MAX[d])
print(f"Eksik ders neti nedeniyle atılan satır: {once - len(df)}")

# --- toplam neti ders netlerinden yeniden hesapla (clip sonrası tutarsızlık) ---
eski_toplam = df['lgs_toplam_net'].copy()
df['lgs_toplam_net'] = df[NET_KOLONLARI].sum(axis=1)
fark = (eski_toplam - df['lgs_toplam_net']).abs()
print(f"Toplam net yeniden hesaplandı. Eski değerden farklı satır: {(fark > 0.01).sum()} "
      f"(ortalama mutlak fark: {fark.mean():.2f})")

# --- geçersiz çalışma saati ---
df = df[df['haftalik_calisma_saati'].isna() | (df['haftalik_calisma_saati'] >= 0)].copy()

# --- eğitim / doğrulama / test ---
strat = df['okul_turu'] if df['okul_turu'].notna().all() else None
train_val_df, test_df = train_test_split(df, test_size=0.20, random_state=SEED, stratify=strat)
strat2 = train_val_df['okul_turu'] if strat is not None else None
egitim_df, dogrulama_df = train_test_split(train_val_df, test_size=0.20, random_state=SEED, stratify=strat2)
egitim_df, dogrulama_df, test_df = egitim_df.copy(), dogrulama_df.copy(), test_df.copy()

# --- imputation ---
calisma_medyan = egitim_df['haftalik_calisma_saati'].median()
okul_mod = egitim_df['okul_turu'].mode()[0]
for veri in (egitim_df, dogrulama_df, test_df):
    veri['haftalik_calisma_saati'] = veri['haftalik_calisma_saati'].fillna(calisma_medyan)
    veri['okul_turu'] = veri['okul_turu'].fillna(okul_mod)
    for d in DERSLER:
        veri[f'{d}_zayif_mi'] = (veri[f'{d}_net'] < ZAYIF_ESIGI[d]).astype(int)

print(f"\nEğitim: {len(egitim_df)} | Doğrulama: {len(dogrulama_df)} | Test: {len(test_df)}")
print("\nZayıf oranı (eğitim verisi):")
print(egitim_df[ETIKET_KOLONLARI].mean().round(3).to_string())

def temel_ozellikler(veri):
    return veri.drop(columns=ETIKET_KOLONLARI + ['lgs_toplam_net'] + KIMLIK, errors='ignore')

X_egitim_tum = pd.get_dummies(temel_ozellikler(egitim_df), dtype=float)
CLF_KOLONLAR = list(X_egitim_tum.columns)

def clf_matrisi(veri):
    return (pd.get_dummies(temel_ozellikler(veri), dtype=float)
              .reindex(columns=CLF_KOLONLAR, fill_value=0.0))

def derse_ozel_kolonlar(ders):
    return [c for c in CLF_KOLONLAR if c.startswith(f'{ders}_net') or c.startswith(f'{ders}__')]

def clf_girdi_kolonlari(ders):
    ozel = set(derse_ozel_kolonlar(ders))
    return [c for c in CLF_KOLONLAR if c not in ozel]

def esik_sec(y, p, min_recall=0.80):
    en_iyi, yedek = None, None
    for t in np.arange(0.05, 0.951, 0.01):
        pred = (p >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f2 = 5 * prec * rec / (4 * prec + rec) if (4 * prec + rec) else 0.0
        if rec >= min_recall and (en_iyi is None or prec > en_iyi[1]):
            en_iyi = (t, prec)
        if yedek is None or f2 > yedek[1]:
            yedek = (t, f2)
    return float((en_iyi or yedek)[0])

modeller, esikler, sonuc_satirlari = {}, {}, []

for ders in DERSLER:
    kol = clf_girdi_kolonlari(ders)
    hedef = f'{ders}_zayif_mi'

    Xe = X_egitim_tum[kol];            ye = egitim_df[hedef]
    Xv = clf_matrisi(dogrulama_df)[kol]; yv = dogrulama_df[hedef]
    Xt = clf_matrisi(test_df)[kol];      yt = test_df[hedef]

    model = XGBClassifier(n_estimators=150, learning_rate=0.05, max_depth=4,
                          random_state=SEED, eval_metric='logloss')
    model.fit(Xe, ye)

    esik = esik_sec(yv.values, model.predict_proba(Xv)[:, 1])
    pred = (model.predict_proba(Xt)[:, 1] >= esik).astype(int)
    modeller[ders], esikler[ders] = model, esik

    tp = int(((pred == 1) & (yt == 1)).sum()); fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum()); tn = int(((pred == 0) & (yt == 0)).sum())
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    sonuc_satirlari.append({
        'ders': ders, 'test_zayif_orani': round(float(yt.mean()), 3), 'esik': round(esik, 2),
        'precision': round(prec, 3), 'recall': round(rec, 3), 'f1': round(f1, 3),
        'hep_zayif_precision': round(float(yt.mean()), 3), 'hep_zayif_recall': 1.0,
        'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
        'P>=0.85': prec >= 0.85, 'R>=0.80': rec >= 0.80})

sonuc_clf = pd.DataFrame(sonuc_satirlari)
print("\nÖZET (zayıf sınıf = 1, test seti)")
print(sonuc_clf.to_string(index=False))

REG_ATILACAK = ([c for c in egitim_df.columns if c.endswith('_net') or '__' in c]
                + ETIKET_KOLONLARI + KIMLIK + ['lgs_toplam_net'])

def reg_matrisi(veri, kolonlar=None):
    X = pd.get_dummies(veri.drop(columns=REG_ATILACAK, errors='ignore'), dtype=float)
    return X if kolonlar is None else X.reindex(columns=kolonlar, fill_value=0.0)

X_reg_egitim = reg_matrisi(egitim_df)
REG_KOLONLAR = list(X_reg_egitim.columns)
X_reg_dogrulama = reg_matrisi(dogrulama_df, REG_KOLONLAR)
X_reg_test = reg_matrisi(test_df, REG_KOLONLAR)
y_reg_egitim, y_reg_dogrulama, y_reg_test = (egitim_df['lgs_toplam_net'],
                                              dogrulama_df['lgs_toplam_net'],
                                              test_df['lgs_toplam_net'])

# --- M3 geri bildirimi (4): regresörü 5-katlı çapraz doğrulama ile seç ---
# Seçim yalnızca eğitim verisinde yapılır; test seti seçimde kullanılmaz.
REG_ADAYLARI = {
    'Ridge': make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
    'RandomForest': RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=SEED),
    'XGBoost': XGBRegressor(n_estimators=150, learning_rate=0.05, max_depth=4, random_state=SEED),
}
cv5 = KFold(n_splits=5, shuffle=True, random_state=SEED)
cv_satirlari = []
for ad, aday in REG_ADAYLARI.items():
    skor = -cross_val_score(aday, X_reg_egitim, y_reg_egitim, cv=cv5, scoring='neg_mean_absolute_error')
    cv_satirlari.append({'model': ad, 'CV_MAE_ort': round(float(skor.mean()), 2), 'CV_MAE_std': round(float(skor.std()), 2)})
sonuc_cv = pd.DataFrame(cv_satirlari).sort_values('CV_MAE_ort').reset_index(drop=True)
REG_SECILEN = sonuc_cv.loc[0, 'model']
print("\nREGRESÖR SEÇİMİ (5-katlı CV, eğitim verisi, MAE)")
print(sonuc_cv.to_string(index=False))
print(f"Seçilen regresör: {REG_SECILEN}")

reg_model = REG_ADAYLARI[REG_SECILEN]
reg_model.fit(X_reg_egitim, y_reg_egitim)

def olc(y, tahmin):
    return (mean_absolute_error(y, tahmin),
            float(np.sqrt(mean_squared_error(y, tahmin))),
            r2_score(y, tahmin))

kesim = egitim_df['haftalik_calisma_saati'].median()
yuksek = y_reg_egitim[egitim_df['haftalik_calisma_saati'] >= kesim].mean()
dusuk = y_reg_egitim[egitim_df['haftalik_calisma_saati'] < kesim].mean()

def baseline_tahminleri(veri):
    n = len(veri)
    return {
        'Reg-B1a  egitim ortalamasi': np.full(n, y_reg_egitim.mean()),
        'Reg-B1b  egitim medyani   ': np.full(n, y_reg_egitim.median()),
        'Reg-B2   calisma saati kurali': np.where(veri['haftalik_calisma_saati'] >= kesim, yuksek, dusuk),
    }

satirlar = []
for ad, t in baseline_tahminleri(test_df).items():
    satirlar.append((ad, *olc(y_reg_test, t)))
satirlar.append((f'{REG_SECILEN} regresor (CV secimi)', *olc(y_reg_test, reg_model.predict(X_reg_test))))
sonuc_reg = pd.DataFrame(satirlar, columns=['model', 'MAE', 'RMSE', 'R2']).round(2)
print("\nREGRESYON ÖZETİ (test seti)")
print(sonuc_reg.to_string(index=False))

# --- 4. Planlayıcı (M3 Katsayı + Dinamik Saat Önerisi + Akıllı Çalışma Modu) ---
GUNLER = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
DERS_ADI = {'matematik': 'Matematik', 'turkce': 'Türkçe', 'fen': 'Fen Bilimleri',
            'inkilap': 'İnkılap Tarihi', 'din': 'Din Kültürü', 'ingilizce': 'İngilizce'}
LGS_KATSAYI = {'matematik': 4.0, 'fen': 4.0, 'turkce': 4.0, 'inkilap': 1.0, 'din': 1.0, 'ingilizce': 1.0}

BLOK_DK = 45
UYKU = set([22, 23] + list(range(0, 7)))
OKUL_YOL = set(range(8, 16))
KORUNAN_DINLENME = {20, 21}
UYGUN_SAATLER = {'hafta_ici': [17, 18, 19], 'hafta_sonu': [9, 10, 11, 14, 15, 16, 17, 18, 19]}
GUNLUK_MAX = [3, 3, 3, 3, 3, 3, 2]   # haftalık maksimum 20 blok = 15 saat
ZAYIF_PAY = 0.60
YETERLI_DERS_BASINA_MAX = 2

def onerilen_calisma_saati_hesapla(toplam_net, zayif_ders_sayisi):
    """
    Öğrencinin mevcut toplam netine (0-90) ve zayıf ders sayısına (0-6) göre
    haftalık ve günlük kaç saat çalışması gerektiğini 45 dk'lık (0.75 sa) bloklara
    uyumlu biçimde dinamik hesaplar.
    """
    toplam_net = max(0.0, min(90.0, float(toplam_net)))
    # 90 net üzerinden eksik oran (0.0 -> 90 net, 1.0 -> 0 net)
    eksik_orani = (90.0 - toplam_net) / 90.0
    # Taban blok 6 (4.5 saat), maksimum blok 20 (15.0 saat)
    ham_blok = 6.0 + (eksik_orani * 11.0) + (zayif_ders_sayisi * 0.65)
    n_blok = int(np.clip(round(ham_blok), 6, sum(GUNLUK_MAX)))
    haftalik_saat = round(n_blok * BLOK_DK / 60.0, 2)
    gunluk_ortalama_saat = round(haftalik_saat / 7.0, 2)
    mola_saati = round(n_blok * 0.25, 2)

    if toplam_net < 45:
        seviye_etiketi = "Yoğun Temel & Konu Tamamlama Programı"
    elif toplam_net < 65:
        seviye_etiketi = "Dengeli Artış & Yeni Nesil Soru Programı"
    elif toplam_net < 78:
        seviye_etiketi = "Hedef Yükseltme & Branş Deneme Programı"
    else:
        seviye_etiketi = "Zirve Koruma & Hız/Dikkat Programı"

    return {
        "onerilen_blok": n_blok,
        "onerilen_haftalik_saat": haftalik_saat,
        "onerilen_gunluk_saat": gunluk_ortalama_saat,
        "onerilen_mola_saati": mola_saati,
        "seviye_etiketi": seviye_etiketi
    }

def _calisma_modu_belirle(p, zayif_mi):
    if zayif_mi and p >= 0.70:
        return "Zayıf - Konu Tekrarı + Temel/Orta Soru"
    elif zayif_mi:
        return "Zayıf - Yeni Nesil Soru + Hata Analizi"
    return "Branş Denemesi + Hız Koruma"

def _uygun(gun_no):
    return UYGUN_SAATLER['hafta_sonu'] if gun_no >= 5 else UYGUN_SAATLER['hafta_ici']

def _bos_program():
    program = {}
    for g, gun in enumerate(GUNLER):
        program[gun] = {}
        for s in range(24):
            if s in UYKU:                       etiket = "Uyku"
            elif g < 5 and s in OKUL_YOL:       etiket = "Okul / Yol"
            elif s in KORUNAN_DINLENME:         etiket = "Dinlenme (korunan)"
            else:                               etiket = "Serbest"
            program[gun][f"{s:02}:00"] = etiket
    return program

def _paylastir(dersler, toplam, agirliklar):
    if not dersler or toplam <= 0:
        return {d: 0 for d in dersler}
    w = [max(float(agirliklar.get(d, 1.0)), 1e-6) for d in dersler]
    s = sum(w)
    ham = [toplam * x / s for x in w]
    alt = [int(math.floor(h)) for h in ham]
    for i in sorted(range(len(dersler)), key=lambda i: ham[i] - alt[i], reverse=True)[:toplam - sum(alt)]:
        alt[i] += 1
    sayi = dict(zip(dersler, alt))
    if toplam >= len(dersler):
        for d in dersler:
            if sayi[d] == 0:
                en_cok = max(sayi, key=sayi.get)
                sayi[en_cok] -= 1; sayi[d] += 1
    return sayi

def blok_dagit(zayif, yeterli, n_blok, zayif_olasilik=None):
    zayif_olasilik = zayif_olasilik or {}
    if zayif and yeterli:
        n_y = min(n_blok - math.ceil(n_blok * ZAYIF_PAY), YETERLI_DERS_BASINA_MAX * len(yeterli))
        n_z = n_blok - n_y
    elif zayif:
        n_z, n_y = n_blok, 0
    else:
        n_z, n_y = 0, n_blok

    zayif_agirlik = {d: (float(zayif_olasilik.get(d, 0.5)) + 0.25) * LGS_KATSAYI.get(d, 1.0) for d in zayif}
    yeterli_agirlik = {d: (float(zayif_olasilik.get(d, 0.2)) + 0.15) * LGS_KATSAYI.get(d, 1.0) for d in yeterli}

    sayilar = {}
    for d, k in _paylastir(zayif, n_z, zayif_agirlik).items():
        if k: sayilar[d] = (k, 'zayif')
    for d, k in _paylastir(yeterli, n_y, yeterli_agirlik).items():
        if k: sayilar[d] = (k, 'yeterli')
    return sayilar

def _blok_sirasi(sayilar):
    kalan = {d: k for d, (k, _) in sayilar.items()}
    sira, son = [], None
    while sum(kalan.values()) > 0:
        adaylar = sorted([d for d, k in kalan.items() if k > 0], key=lambda d: -kalan[d])
        secilen = next((d for d in adaylar if d != son), adaylar[0])
        sira.append(secilen); kalan[secilen] -= 1; son = secilen
    return sira

def _gunlere_ata(sira):
    gunluk = [[] for _ in GUNLER]
    for d in sira:
        bos = [g for g in range(7) if len(gunluk[g]) < GUNLUK_MAX[g]]
        tercih = [g for g in bos if d not in gunluk[g]] or bos
        g = min(tercih, key=lambda g: (len(gunluk[g]), g))
        gunluk[g].append(d)
    return gunluk

def _saat_sec(uygun, k):
    if k <= 0: return []
    if k >= len(uygun): return list(uygun)
    if k == 1: return [uygun[len(uygun) // 2]]
    return [uygun[round(i * (len(uygun) - 1) / (k - 1))] for i in range(k)]

def haftalik_program_olustur(zayif_dersler, yeterli_dersler, haftalik_hedef_saat=15, zayif_olasilik=None):
    zayif_olasilik = zayif_olasilik or {}
    program = _bos_program()
    n_blok = min(int(round(haftalik_hedef_saat * 60 / BLOK_DK)), sum(GUNLUK_MAX))
    sayilar = blok_dagit(list(zayif_dersler), list(yeterli_dersler), n_blok, zayif_olasilik)
    if not sayilar:
        return program
    tip = {d: t for d, (_, t) in sayilar.items()}
    gunluk = _gunlere_ata(_blok_sirasi(sayilar))
    for g, dersler in enumerate(gunluk):
        for d, s in zip(dersler, _saat_sec(_uygun(g), len(dersler))):
            p = float(zayif_olasilik.get(d, 0.75 if tip[d] == 'zayif' else 0.25))
            alt = _calisma_modu_belirle(p, tip[d] == 'zayif')
            program[GUNLER[g]][f"{s:02}:00"] = f"Ders: {DERS_ADI[d]} ({alt})"
    return program

def plan_dogrula(program, haftalik_hedef_saat=15):
    ihlal = {'uyku': 0, 'okul': 0, 'dinlenme': 0, 'gunluk_limit': 0}
    toplam = zayif = 0
    for g, gun in enumerate(GUNLER):
        n = 0
        for saat, etiket in program[gun].items():
            if not etiket.startswith("Ders:"): continue
            s = int(saat[:2]); n += 1; toplam += 1
            zayif += "Zayıf" in etiket
            ihlal['uyku'] += s in UYKU
            ihlal['okul'] += (g < 5 and s in OKUL_YOL)
            ihlal['dinlenme'] += s in KORUNAN_DINLENME
        ihlal['gunluk_limit'] += n > GUNLUK_MAX[g]
    hedef_blok = min(int(round(haftalik_hedef_saat * 60 / BLOK_DK)), sum(GUNLUK_MAX))
    return {'toplam_ihlal': int(sum(ihlal.values())), 'ihlaller': {k: int(v) for k, v in ihlal.items()},
            'planlanan_blok': toplam, 'hedef_blok': hedef_blok,
            'toplam_calisma_saati': round(toplam * BLOK_DK / 60, 2),
            'zayif_konu_payi': round(zayif / toplam, 3) if toplam else None}

def ders_saatleri(program):
    sayac = {}
    for gun in GUNLER:
        for etiket in program[gun].values():
            if etiket.startswith("Ders:"):
                ad = etiket[6:].split(" (")[0]
                sayac[ad] = round(sayac.get(ad, 0) + BLOK_DK / 60, 2)
    return sayac

def ogrenci_yapay_zeka_koucu(ogrenci_index_no, haftalik_hedef_saat=None, df_kaynak=None, canli_deneme=False):
    kaynak = test_df if df_kaynak is None else df_kaynak
    ogr = kaynak.iloc[[ogrenci_index_no]].copy()
    X_tek = clf_matrisi(ogr)
    zayif, yeterli, olasilik = [], [], {}

    for ders in DERSLER:
        p_model = float(modeller[ders].predict_proba(X_tek[clf_girdi_kolonlari(ders)])[0, 1])
        gercek_net = float(ogr[f'{ders}_net'].values[0])
        net_orani = gercek_net / NET_MAX[ders]

        if canli_deneme:
            # Yeni deneme girildiğinde model olasılığı ile güncel sınav performansını birleştir
            gozlenen_zayif_p = max(0.0, min(1.0, (0.65 - net_orani) / 0.45))
            p = round(0.45 * p_model + 0.55 * gozlenen_zayif_p, 3)
            zayif_karari = (gercek_net < ZAYIF_ESIGI[ders]) or (p >= esikler[ders] and net_orani < 0.75)
        else:
            p = round(p_model, 3)
            zayif_karari = (p >= esikler[ders]) or (gercek_net < ZAYIF_ESIGI[ders])

        olasilik[ders] = p
        (zayif if zayif_karari else yeterli).append(ders)

    toplam_net = float(ogr['lgs_toplam_net'].values[0])
    saat_onerisi = onerilen_calisma_saati_hesapla(toplam_net, len(zayif))

    # Eğer kullanıcı sabit bir saat seçmediyse ('auto' / None) önerilen dinamik saati uygula
    kullanilan_saat = saat_onerisi["onerilen_haftalik_saat"] if haftalik_hedef_saat is None else float(haftalik_hedef_saat)

    tahmini_net_model = float(reg_model.predict(reg_matrisi(ogr, REG_KOLONLAR))[0])
    # Deneme güncellendiğinde tahmini neti de güncel deneme ortalamasıyla kalibre et
    tahmini_net = round(0.35 * tahmini_net_model + 0.65 * toplam_net, 2) if canli_deneme else round(tahmini_net_model, 2)

    plan = haftalik_program_olustur(zayif, yeterli, kullanilan_saat, olasilik)
    return {
        "ogrenci_index": str(ogr.index[0]),
        "ogrenci_id": str(ogr['ogrenci_id'].values[0]) if 'ogrenci_id' in ogr.columns else str(ogr.index[0]),
        "gercek_netler": {c: round(float(ogr[c].values[0]), 2) for c in NET_KOLONLARI + ['lgs_toplam_net']},
        "saat_onerisi": saat_onerisi,
        "otomatik_saat_modu": haftalik_hedef_saat is None,
        "yapay_zeka_analizi": {
            "tahmini_lgs_neti": tahmini_net,
            "zayif_oldugu_dersler": zayif,
            "yeterli_oldugu_dersler": yeterli,
            "zayiflik_olasiliklari": olasilik},
        "plan_kontrol": plan_dogrula(plan, kullanilan_saat),
        "ders_saatleri": ders_saatleri(plan),
        "haftalik_calisma_plani": plan}

# --- M3 geri bildirimi (3): mevcut süreç baseline'ı = eşit dağıtım, aynı 200 test öğrencisi ---
def esit_dagitim_karsilastirmasi(veri=None):
    """Pusula planı ile aynı toplam süreyi 6 derse eşit bölen mevcut süreci karşılaştırır.
    Ölçüt: haftalık sürenin gerçekten zayıf (net < %60) derslere ayrılan payı."""
    veri = test_df if veri is None else veri
    ad_kod = {v: k for k, v in DERS_ADI.items()}
    satir = []
    for i in range(len(veri)):
        r = ogrenci_yapay_zeka_koucu(i, None, veri)
        ogr = veri.iloc[i]
        zayif = [d for d in DERSLER if ogr[f'{d}_net'] < ZAYIF_ESIGI[d]]
        saat = {ad_kod[k]: v for k, v in r['ders_saatleri'].items()}
        toplam = sum(saat.values())
        satir.append({'zayif_sayisi': len(zayif), 'toplam_saat': toplam,
                      'plan_zayif_saat': sum(saat.get(d, 0) for d in zayif),
                      'esit_zayif_saat': toplam * len(zayif) / len(DERSLER),
                      'ihlal': r['plan_kontrol']['toplam_ihlal']})
    t = pd.DataFrame(satir)
    k = t[t['zayif_sayisi'].between(1, 5)]          # 0 veya 6 zayıf derste iki yöntem aynı payı verir
    return {
        'ogrenci': int(len(t)), 'karsilastirilan': int(len(k)),
        'plan_zayif_payi': round(float((k.plan_zayif_saat / k.toplam_saat).mean()), 3),
        'esit_zayif_payi': round(float((k.esit_zayif_saat / k.toplam_saat).mean()), 3),
        'plan_zayif_saat': round(float(k.plan_zayif_saat.mean()), 2),
        'esit_zayif_saat': round(float(k.esit_zayif_saat.mean()), 2),
        'plan_daha_iyi_oran': round(float((k.plan_zayif_saat > k.esit_zayif_saat + 1e-9).mean()), 3),
        'toplam_ihlal': int(t['ihlal'].sum())}
