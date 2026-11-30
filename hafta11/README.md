# Hafta 11 · Yerel ve Küresel Öznitelik Çıkarımı

| Ödev | İçerik | Çıktı |
|---|---|---|
| [11.1 — n×n Parlaklık Sepeti](11.1-parlaklik-sepeti/) | 8 eşit sepet, kenar kopyalama, küçük ID eşitlik kuralı, referans doğrulama | [parlaklik_sepeti_n5.png](11.1-parlaklik-sepeti/cikti/parlaklik_sepeti_n5.png) · [inceleme](11.1-parlaklik-sepeti/cikti/parlaklik_sepeti_inceleme.png) |
| [11.2 — 3×3 LBP](11.2-lbp/) | Saat yönünde 8-bit 3×3 Yerel İkili Örüntü kod resmi ve uniform analizi | [lbp_kod_3x3.png](11.2-lbp/cikti/lbp_kod_3x3.png) · [inceleme](11.2-lbp/cikti/lbp_inceleme.png) |
| [11.3 — HOG](11.3-hog/) | 8×8 hücre, 2×2 L2-Hys blok, 142.884-B vektör ve yön haritası | [hog_yon_haritasi.png](11.3-hog/cikti/hog_yon_haritasi.png) · [inceleme](11.3-hog/cikti/hog_inceleme.png) |
| [11.4 — SIFT](11.4-sift/) | DoG ölçek uzayı, 791 anahtar nokta ve 128-B float32 tanımlayıcı | [sift_anahtar_noktalar.png](11.4-sift/cikti/sift_anahtar_noktalar.png) · [inceleme](11.4-sift/cikti/sift_tanimlayici_inceleme.png) |
| [11.5 — ORB](11.5-orb/) | oFAST + rBRIEF, 500 anahtar nokta ve 256-bit ikili tanımlayıcı | [orb_anahtar_noktalar.png](11.5-orb/cikti/orb_anahtar_noktalar.png) · [inceleme](11.5-orb/cikti/orb_tanimlayici_inceleme.png) |
| [11.6 — Karşılaştırma Raporu](11.6-karsilastirma-raporu/) | Türkçe kaynaklı FAST, BRIEF, ORB, HOG, SIFT, LBP, Color Histogram raporu | [Markdown raporu](11.6-karsilastirma-raporu/README.md) · [5 sayfalık PDF](11.6-karsilastirma-raporu/cikti/hafta11_raporu.pdf) |

## Ortak Girdi ve Çalıştırma

Varsayılan girdi depodaki [kamera.png](../hafta4/girdi/kamera.png) (`512×512`, 8-bit gri tonlama, [kaynak](../hafta4/girdi/KAYNAK.md)) dosyasıdır. Tüm `11.1–11.5` betikleri `--girdi` (veya `--image`) parametresiyle kullanıcının kendi gri ya da renkli görüntüsünü de kabul eder.

Depo kökünde bağımlılıkları kurup betikleri çalıştırın.

```powershell
python -m pip install numpy opencv-python matplotlib pillow pypdf
python hafta11/11.1-parlaklik-sepeti/parlaklik_sepeti.py
python hafta11/11.2-lbp/lbp_3x3.py
python hafta11/11.3-hog/hog_vektor_yon.py
python hafta11/11.4-sift/sift_oznitelik.py
python hafta11/11.5-orb/orb_oznitelik.py
python hafta11/11.6-karsilastirma-raporu/rapor_uret.py
```

Farklı bir görüntüyle örnek çalıştırma:

```powershell
python hafta11/11.1-parlaklik-sepeti/parlaklik_sepeti.py --girdi path/to/goruntu.jpg -n 7
python hafta11/11.4-sift/sift_oznitelik.py --girdi path/to/goruntu.jpg
```

Testleri çalıştırmak için `pytest` gerekir.

```powershell
python -m pip install pytest
python -m pytest -v hafta11/test_hafta11.py
```
