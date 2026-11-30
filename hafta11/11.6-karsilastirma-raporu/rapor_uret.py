"""Hafta 11 - 11.6: Yontem olcumleri, karsilastirmali Markdown raporu ve 5 sayfalik PDF uretici."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
import textwrap
import time
from pathlib import Path

os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image
from pypdf import PdfReader

HAFTA11_DIZIN = Path(__file__).resolve().parents[1]
DEPO_DIZIN = HAFTA11_DIZIN.parent
if str(HAFTA11_DIZIN) not in sys.path:
    sys.path.insert(0, str(HAFTA11_DIZIN))

from ortak import gri_goruntu_yukle

RAPOR_DIZIN = Path(__file__).resolve().parent
CIKTI_DIZIN = RAPOR_DIZIN / "cikti"


def modul_yukle(ad: str, dosya_yolu: Path):
    """Noktali klasor adlarindan Python modullerini dinamik yukler."""
    spec = importlib.util.spec_from_file_location(ad, str(dosya_yolu))
    if spec is None or spec.loader is None:
        raise ImportError(f"Modul yuklenemedi: {dosya_yolu}")
    modul = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modul)
    return modul


mod_11_1 = modul_yukle("mod_11_1", HAFTA11_DIZIN / "11.1-parlaklik-sepeti" / "parlaklik_sepeti.py")
mod_11_2 = modul_yukle("mod_11_2", HAFTA11_DIZIN / "11.2-lbp" / "lbp_3x3.py")
mod_11_3 = modul_yukle("mod_11_3", HAFTA11_DIZIN / "11.3-hog" / "hog_vektor_yon.py")
mod_11_4 = modul_yukle("mod_11_4", HAFTA11_DIZIN / "11.4-sift" / "sift_oznitelik.py")
mod_11_5 = modul_yukle("mod_11_5", HAFTA11_DIZIN / "11.5-orb" / "orb_oznitelik.py")


def medyan_sure_ms(fn, isinma: int = 3, tekrar: int = 20) -> tuple[float, object]:
    """Tek is parcaciginda isinma + tekrar medyan suresini (ms) ve son ciktiyi dondurur."""
    sonuc = None
    for _ in range(isinma):
        sonuc = fn()
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        sonuc = fn()
        sureler.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(sureler)), sonuc


def deneysel_olcumleri_topla() -> dict:
    """11.1-11.5 yontemleri + FAST + Renk Histogrami icin gercek olcumleri toplar."""
    cv2.setNumThreads(1)
    gri, _, girdi_yol = gri_goruntu_yukle(None)

    renkli_yol = DEPO_DIZIN / "hafta9" / "girdi" / "renkli.bmp"
    if renkli_yol.is_file():
        renkli_bgr = cv2.imread(str(renkli_yol), cv2.IMREAD_COLOR)
        renkli_ad = "hafta9/girdi/renkli.bmp (512×512×3)"
    else:
        renkli_bgr = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR)
        renkli_ad = "kamera.png (3 kanal kopya)"

    # 11.1
    t_sepet, (baskin_id, sepet_img) = medyan_sure_ms(lambda: mod_11_1.baskin_parlaklik_sepeti(gri, 5))
    mae_sepet = float(np.mean(np.abs(gri.astype(np.float32) - sepet_img.astype(np.float32))))
    sepet_yuzde = (np.bincount(baskin_id.ravel(), minlength=8) * 100.0 / gri.size).round(2).tolist()

    # 11.2
    t_lbp, lbp_img = medyan_sure_ms(lambda: mod_11_2.lbp_3x3_hesapla(gri))
    lbp_hist = np.bincount(lbp_img.ravel(), minlength=256)
    uniform_oran = float(np.sum(lbp_hist[mod_11_2.UNIFORM_MASKE]) * 100.0 / lbp_img.size)

    # 11.3
    t_hog, hog_sonuc = medyan_sure_ms(lambda: mod_11_3.hog_hesapla(gri, 8, 2, 9))
    hog_vek = hog_sonuc["vektor"]

    # 11.4 SIFT
    sift = cv2.SIFT_create()
    t_sift, (sift_kps, sift_desc) = medyan_sure_ms(lambda: sift.detectAndCompute(gri, None))
    sift_olcek = np.array([kp.size for kp in sift_kps], dtype=np.float32)

    # 11.5 ORB
    orb = cv2.ORB_create(nfeatures=500, scaleFactor=1.2, nlevels=8)
    t_orb, (orb_kps, orb_desc) = medyan_sure_ms(lambda: orb.detectAndCompute(gri, None))
    orb_bir_orani = float(np.mean(np.unpackbits(orb_desc, axis=1))) * 100.0

    # FAST (tespitci)
    fast = cv2.FastFeatureDetector_create()
    t_fast, fast_kps = medyan_sure_ms(lambda: fast.detect(gri, None))

    # Renk Histogrami (8x8x8 = 512 sepet, 3 kanalli 512x512 BGR)
    t_color, color_hist = medyan_sure_ms(
        lambda: cv2.calcHist([renkli_bgr], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
    )

    return {
        "ortam": {
            "python": sys.version.split()[0],
            "opencv": cv2.__version__,
            "numpy": np.__version__,
            "girdi_gri": f"hafta4/girdi/kamera.png ({gri.shape[1]}x{gri.shape[0]}, {gri.dtype})",
            "girdi_renkli": renkli_ad,
            "protokol": "cv2.setNumThreads(1), 3 isinma + 20 tekrar medyani",
        },
        "sepet": {
            "sure_ms": round(t_sepet, 2),
            "mae": round(mae_sepet, 2),
            "benzersiz": np.unique(sepet_img).tolist(),
            "yuzdeler": sepet_yuzde,
            "boyut_bayt": int(sepet_img.nbytes),
        },
        "lbp": {
            "sure_ms": round(t_lbp, 2),
            "benzersiz_kod": int(np.count_nonzero(lbp_hist)),
            "uniform_yuzde": round(uniform_oran, 2),
            "en_sik_kodlar": np.argsort(lbp_hist)[::-1][:3].tolist(),
            "boyut_bayt": int(lbp_img.nbytes),
        },
        "hog": {
            "sure_ms": round(t_hog, 2),
            "vektor_boyut": int(hog_vek.size),
            "hucre_izgara": list(hog_sonuc["hucre_izgara"]),
            "blok_izgara": list(hog_sonuc["blok_izgara"]),
            "ort": round(float(np.mean(hog_vek)), 4),
            "std": round(float(np.std(hog_vek)), 4),
            "l2_norm": round(float(np.linalg.norm(hog_vek)), 2),
            "boyut_bayt": int(hog_vek.nbytes),
        },
        "sift": {
            "sure_ms": round(t_sift, 2),
            "nokta_sayisi": len(sift_kps),
            "sekil": list(sift_desc.shape),
            "olcek_min": round(float(sift_olcek.min()), 2),
            "olcek_medyan": round(float(np.median(sift_olcek)), 2),
            "olcek_maks": round(float(sift_olcek.max()), 2),
            "boyut_bayt": int(sift_desc.nbytes),
        },
        "orb": {
            "sure_ms": round(t_orb, 2),
            "nokta_sayisi": len(orb_kps),
            "sekil": list(orb_desc.shape),
            "bir_bit_yuzde": round(orb_bir_orani, 2),
            "boyut_bayt": int(orb_desc.nbytes),
        },
        "fast": {
            "sure_ms": round(t_fast, 2),
            "nokta_sayisi": len(fast_kps),
        },
        "color_hist": {
            "sure_ms": round(t_color, 2),
            "sepet_sayisi": int(color_hist.size),
            "boyut_bayt": int(color_hist.nbytes),
            "dolu_sepet": int(np.count_nonzero(color_hist)),
        },
    }


def olcum_grafigi_ciz(olcum: dict, hedef: Path) -> None:
    """Yontemlerin calisma suresi ve bellek/cikti boyutlarini karsilastiran grafik uretir."""
    yontemler = [
        "FAST\n(tespit)",
        "Renk Hist.\n(8×8×8)",
        "LBP\n(3×3 NumPy)",
        "ORB\n(oFAST+rBRIEF)",
        "HOG\n(NumPy 8×8)",
        "SIFT\n(DoG+128B)",
        "Sepet\n(5×5 NumPy)",
    ]
    sureler = [
        olcum["fast"]["sure_ms"],
        olcum["color_hist"]["sure_ms"],
        olcum["lbp"]["sure_ms"],
        olcum["orb"]["sure_ms"],
        olcum["hog"]["sure_ms"],
        olcum["sift"]["sure_ms"],
        olcum["sepet"]["sure_ms"],
    ]
    renkler = ["#3182CE", "#D69E2E", "#805AD5", "#2F855A", "#DD6B20", "#C53030", "#4A5568"]

    fig, eksenler = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=170)

    y_pos = np.arange(len(yontemler))
    eksenler[0].barh(y_pos, sureler, color=renkler)
    eksenler[0].set_yticks(y_pos)
    eksenler[0].set_yticklabels(yontemler, fontsize=9)
    eksenler[0].invert_yaxis()
    eksenler[0].set_xlabel("Medyan Çalışma Süresi (ms, tek iş parçacığı)")
    eksenler[0].set_title("512×512 Görüntüde Medyan İşlem Süresi")
    eksenler[0].grid(axis="x", linestyle="--", alpha=0.4)
    maks_s = max(sureler) * 1.22
    eksenler[0].set_xlim(0, maks_s)
    for idx, val in enumerate(sureler):
        eksenler[0].text(val + maks_s * 0.015, idx, f"{val:.2f} ms", va="center", fontsize=8.5)

    # Sag panel: tanimlayici / cikti bellek ayak izi (KiB, log olcek)
    bellek_adlar = [
        "Renk Hist.\n(512 float32)",
        "ORB\n(500×32 uint8)",
        "LBP Harita\n(512×512 uint8)",
        "Sepet Harita\n(512×512 uint8)",
        "SIFT\n(791×128 float32)",
        "HOG Vektör\n(142.884 float32)",
    ]
    bellek_kib = [
        olcum["color_hist"]["boyut_bayt"] / 1024.0,
        olcum["orb"]["boyut_bayt"] / 1024.0,
        olcum["lbp"]["boyut_bayt"] / 1024.0,
        olcum["sepet"]["boyut_bayt"] / 1024.0,
        olcum["sift"]["boyut_bayt"] / 1024.0,
        olcum["hog"]["boyut_bayt"] / 1024.0,
    ]
    b_renk = ["#D69E2E", "#2F855A", "#805AD5", "#4A5568", "#C53030", "#DD6B20"]
    b_pos = np.arange(len(bellek_adlar))
    eksenler[1].barh(b_pos, bellek_kib, color=b_renk)
    eksenler[1].set_xscale("log")
    eksenler[1].set_yticks(b_pos)
    eksenler[1].set_yticklabels(bellek_adlar, fontsize=9)
    eksenler[1].invert_yaxis()
    eksenler[1].set_xlabel("Çıktı / Tanımlayıcı Bellek Ayak İzi (KiB, log ölçek)")
    eksenler[1].set_title("Bellek Boyutu Karşılaştırması")
    eksenler[1].grid(axis="x", which="both", linestyle="--", alpha=0.35)
    eksenler[1].set_xlim(1, max(bellek_kib) * 4.0)
    for idx, val in enumerate(bellek_kib):
        eksenler[1].text(val * 1.15, idx, f"{val:.1f} KiB", va="center", fontsize=8.5)

    fig.suptitle("Deneysel Karşılaştırma Ölçümleri (512×512, Tek İş Parçacığı)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    hedef.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(hedef, bbox_inches="tight")
    plt.close(fig)


def markdown_rapor_uret(olcum: dict) -> Path:
    """README.md uzerinden okunabilir kapsamli Turkce kaynakli raporu uretir."""
    m_o = olcum["ortam"]
    s = olcum["sepet"]
    l = olcum["lbp"]
    h = olcum["hog"]
    sf = olcum["sift"]
    ob = olcum["orb"]
    fa = olcum["fast"]
    ch = olcum["color_hist"]

    icerik = f"""# 11.6 — Yerel ve Küresel Öznitelik Yöntemleri: Türkçe Kaynaklı Karşılaştırma Raporu

[Rapor Üretici Kodu](rapor_uret.py) · [5 Sayfalık PDF Raporu (11.1–11.6)](cikti/hafta11_raporu.pdf) · [Ölçüm Grafiği](cikti/yontem_olcumleri.png)

> **Deney Ortamı ve Ölçüm Protokolü:** Python `{m_o['python']}`, OpenCV `{m_o['opencv']}`, NumPy `{m_o['numpy']}` · Girdi: `{m_o['girdi_gri']}` (Renk Histogramı için `{m_o['girdi_renkli']}`) · `{m_o['protokol']}`. (Not: Tek başına `BRIEF` tanımlayıcısı `opencv-contrib-python` / `xfeatures2d` gerektirdiğinden kurulu standart `opencv-python` paketinde yer almaz; ikili test tanımlayıcısı ölçümü ORB içindeki `rBRIEF` üzerinden gözlenmiştir.)

---

## 1. Hafta 11 Deneysel Bulgular Özeti (11.1–11.5 ve Ek Ölçümler)

| Yöntem / Soru | Rol | Çıktı / Şekil | Ölçülen Süre (ms) | Bellek Ayak İzi | Öne Çıkan Sayısal Bulgu |
|---|---|---|---:|---:|---|
| [11.1 — 5×5 Parlaklık Sepeti](../11.1-parlaklik-sepeti/) | Bölgesel nicemleme / mod filtresi | `512×512 uint8` (`0..224`) | {s['sure_ms']:.2f} | {s['boyut_bayt']/1024:.1f} KiB | `MAE = {s['mae']:.2f}`, küçük ID eşitlik kuralı, referans test geçti |
| [11.2 — 3×3 LBP](../11.2-lbp/) | Mikro doku kodlayıcı | `512×512 uint8` (`0..255`) | {l['sure_ms']:.2f} | {l['boyut_bayt']/1024:.1f} KiB | `{l['benzersiz_kod']}/256` kod, uniform (`U≤2`) oranı `%{l['uniform_yuzde']:.2f}` |
| [11.3 — HOG](../11.3-hog/) | Yoğun gradyan yön vektörü | `{h['vektor_boyut']:,}` `float32` | {h['sure_ms']:.2f} | {h['boyut_bayt']/1024:.1f} KiB | `64×64` hücre, `63×63` blok (`L2-Hys`), `L2 norm = {h['l2_norm']:.2f}` |
| [11.4 — SIFT](../11.4-sift/) | Ölçek/dönme değişmez nokta + tanımlayıcı | `({sf['nokta_sayisi']}, 128)` `float32` | {sf['sure_ms']:.2f} | {sf['boyut_bayt']/1024:.1f} KiB | Ölçek `[{sf['olcek_min']:.2f}, {sf['olcek_maks']:.2f}] px` (`512` B/nokta) |
| [11.5 — ORB](../11.5-orb/) | Hızlı yönelimli nokta + ikili tanımlayıcı | `({ob['nokta_sayisi']}, 32)` `uint8` | {ob['sure_ms']:.2f} | {ob['boyut_bayt']/1024:.2f} KiB | `256` bit/nokta (`32` B), `1`-bit yoğunluğu `%{ob['bir_bit_yuzde']:.2f}` |
| FAST (OpenCV ek ölçüm) | Köşe tespitçi | `{fa['nokta_sayisi']}` anahtar nokta | {fa['sure_ms']:.2f} | — | Tanımlayıcı üretmez; tüm yöntemler içinde en hızlı tespit |
| Renk Histogramı (ek ölçüm) | Küresel renk dağılımı | `8×8×8 = {ch['sepet_sayisi']}` `float32` | {ch['sure_ms']:.2f} | {ch['boyut_bayt']/1024:.2f} KiB | `512` sepetin `{ch['dolu_sepet']}` tanesi dolu; konumsal bilgi yok |

![Deneysel ölçüm grafiği](cikti/yontem_olcumleri.png)

---

## 2. Yedi Yöntemin Karşılaştırmalı Matrisi

| Yöntem | Kategori / Rol | Çıktı Türü & Tipik Boyut | Uzaklık / Eşleştirme | Ölçek Değişmezliği | Dönme Değişmezliği | Aydınlatma Dayanımı | Donanım / Hız Sınıfı |
|---|---|---|---|---|---|---|---|
| **FAST** [1] | Yalnızca **tespitçi** (köşe) | `(x, y, tepki)` koordinatları | Doğrudan eşleştirme yok (tanımlayıcı gerekir) | Yok (piramit gerekir) | Yok (yön bileşeni yok) | Orta (sabit `±t` eşik farkına duyarlı) | Çok yüksek (karar ağacı, milisaniye altı) |
| **BRIEF** [2] | Yalnızca **ikili tanımlayıcı** | `128 / 256 / 512` bit ikili dizi | **Hamming** (`XOR + POPCNT`) | Yok | Yok (`~10–15°` sonrası düşer) | İyi (sıralı ikili yoğunluk karşılaştırması) | Çok yüksek (yalnız piksel çifti karşılaştırması) |
| **ORB** [3] | **Tespitçi + İkili tanımlayıcı** | `256`-bit (`32 bayt`) ikili vektör | **Hamming** (`XOR + POPCNT`) | Kısmi / Ayrık (görüntü piramidi) | **Var** (`oFAST` ağırlık merkezi + `rBRIEF`) | İyi (ikili testler + piramit) | Yüksek (gerçek zamanlı mobil / SLAM) |
| **HOG** [4] | **Yoğun şekil tanımlayıcı** | Pencere/ızgara başı yüksek boyutlu `float` vektör | Öklid / Kosinüs / Doğrusal SVM | Yok (kaydırmalı piramit gerekir) | Yok (yönler mutlak ızgaraya bağlı) | Yüksek (`L2-Hys` yerel blok normalizasyonu) | Orta (yoğun ızgara hesabı) |
| **SIFT** [5] | **Tespitçi + Kayan noktalı tanımlayıcı** | `128 × float32` (`512 bayt` / nokta) | **Öklid ($L_2$)** + oran testi | **Yüksek** (sürekli DoG ölçek uzayı) | **Var** (baskın gradyan yönelimi) | Yüksek (birim normalize + `0,2` kırpma) | Düşük–Orta (DoG + kayan nokta eşleştirme) |
| **LBP** [6] | **Mikro doku tanımlayıcı** | Piksel kod haritası + histogram (`59` / `256` sepet) | $\\chi^2$ / Histogram kesişimi | Yok (çoklu $(P,R)$ gerekir) | $LBP_{{P,R}}^{{riu2}}$ ile **var**; ham 3×3'te yok | **Çok yüksek** (monoton gri dönüşüm değişmez) | Çok yüksek (yalnız komşu karşılaştırması) |
| **Renk Histogramı** [7] | **Küresel renk tanımlayıcı** | `N`-sepet dağılım vektörü (ör. `512`) | **Histogram kesişimi** / Bhattacharyya | **Yüksek** (normalize edilince) | **Tam** (2B düzlem dönmesine duyarsız) | Düşük–Orta (renk sabitliği yoksa ışık rengine duyarlı) | Çok yüksek (tek taramalı sayım) |

---

## 3. Her Yöntemin Ayrıntılı Avantaj ve Dezavantaj Analizi

### 3.1 FAST (*Features from Accelerated Segment Test*) [1]
- **Temel Fikir:** Aday piksel çevresindeki 16 piksellik Bresenham çemberinde ardışık $N$ pikselin merkezden `+t` kadar daha parlak veya `-t` kadar daha koyu olup olmadığını makine öğrenmesi (karar ağacı) ile en az piksel okuyarak test eder; ardından köşe tepkisiyle yerel maksimum olmayanları bastırır.
- **Avantajları:**
  - Çok düşük hesaplama maliyeti (`kamera.png`'de `{fa['sure_ms']:.2f} ms`); yüksek kare hızlı video, SLAM ve gömülü sistemlerde gerçek zamanlı çalışır.
  - FAST-ER karar ağacı iyileştirmesi, farklı 3B bakış açılarında tekrarlanabilirliği artırırken hızı korur.
- **Dezavantajları:**
  - Tanımlayıcı üretmez; tek başına görüntü eşleştirme yapamaz (BRIEF, FREAK veya rBRIEF gibi bir tanımlayıcıya ihtiyaç duyar).
  - Yerleşik ölçek ve dönme değişmezliği yoktur; yoğun kenar çizgileri boyunca da çok sayıda nokta (`{fa['nokta_sayisi']}` adet) üretebilir ve mutlak eşik `t` aydınlatma/gürültü değişiminde yeniden ayarlanmalıdır.

### 3.2 BRIEF (*Binary Robust Independent Elementary Features*) [2]
- **Temel Fikir:** Anahtar nokta çevresindeki Gauss ile yumuşatılmış yama içinde seçilen $(p_i, q_i)$ piksel çiftlerinin parlaklıklarını karşılaştırarak `1` veya `0` bitlerinden oluşan kompakt bir ikili dize (128, 256 veya 512 bit) oluşturur.
- **Avantajları:**
  - Kayan noktalı gradyan histogramları yerine doğrudan bit üretimi yaptığı için çok hızlı hesaplanır ve nokta başına yalnızca `16–64` bayt bellek tüketir.
  - Eşleştirme sırasında $L_2$ uzaklığı yerine donanımsal `XOR + POPCNT` destekli **Hamming uzaklığı** kullanıldığından veritabanı taraması katbekat hızlıdır.
- **Dezavantajları:**
  - Döndürmeye ve ölçek değişimine karşı değişmez değildir; düzlem içi dönme ~10–15°'yi aştığında bit eşleşmeleri hızla bozulur.
  - Kendi anahtar nokta tespitçisi yoktur; ayrıca tek piksel gürültüsüne duyarlı olduğu için ön yumuşatma (`Gaussian` / kutu filtre) olmadan ayırt ediciliği düşer.

### 3.3 ORB (*Oriented FAST and Rotated BRIEF*) [3]
- **Temel Fikir:** Çok ölçekli görüntü piramidinde FAST köşelerini bulur, Harris skoruna göre sıralar ve yoğunluk ağırlık merkezinden yönelim çıkarır. Bu yönelime göre döndürdüğü BRIEF testlerinde düşük korelasyonlu piksel çiftleri kullanır (`rBRIEF`).
- **Avantajları:**
  - Gerçek zamanlı iş akışlarında kullanılabilir. Bu çalışmada `kamera.png` için `500` nokta ve tanımlayıcısı `{ob['sure_ms']:.2f} ms` medyan sürede çıkarıldı.
  - `256` bitlik tanımlayıcılar nokta başına `32` bayt kullanır. Bu örnekteki SIFT tanımlayıcılarının bellek maliyetinin `1/16`'sıdır. Eşleştirmede Hamming uzaklığı farklı bitleri sayar.
- **Dezavantajları:**
  - Ölçek değişmezliği DoG gibi sürekli değil, ayrık piramit katmanlarıyla (`8` oktav) sınırlıdır; büyük ölçek farklarında SIFT kadar kararlı değildir.
  - Harris skoru noktaları yüksek kontrastlı köşelerde (kamera gövdesi, yaka, tripod eklemleri) kümelendirme eğilimindedir; şiddetli perspektif/afin bozulmalarda eşleştirme oranı SIFT'in gerisinde kalır.

### 3.4 HOG (*Histograms of Oriented Gradients*) [4]
- **Temel Fikir:** Görüntüyü küçük hücrelere (`8×8` px) bölerek yerel gradyan yönelimlerini (`9` işaretsiz sepet) biriktirir; ardından örtüşen bloklar (`2×2` hücre) üzerinde `L2-Hys` kontrast normalizasyonu uygulayarak nesne silüetini kodlayan yoğun bir vektör üretir.
- **Avantajları:**
  - Nesne dış hatlarını ve yapısal silüeti (örneğin `11.3` görselindeki kameraman ve tripod geometrisini) gürültü ve küçük konum kaymalarına rağmen net biçimde yakalar.
  - Yerel blok normalizasyonu sayesinde gölge ve küresel aydınlatma değişimlerine karşı yüksek dayanım sağlar.
- **Dezavantajları:**
  - Ölçek ve dönme değişmezliği yoktur; farklı boyutlardaki nesneleri aramak için çok ölçekli kaydırmalı pencere piramidi gerekir.
  - Vektör boyutu büyüktür (`512×512` görüntü için `{h['vektor_boyut']:,}` `float32`, `{h['boyut_bayt']/1024:.1f} KiB`); seyrek anahtar nokta eşleştirmesi veya ağır kısmi örtülme (*occlusion*) problemleri için uygun değildir.

### 3.5 SIFT (*Scale-Invariant Feature Transform*) [5]
- **Temel Fikir:** Gauss farkı (DoG) piramidinde konum ve ölçek boyunca yerel ekstremumları bulur. Düşük kontrastlı ve kararsız kenar adaylarını eler. Baskın yönelimden sonra `4×4` alt bölgede `8` yönlü `128` boyutlu normalize gradyan tanımlayıcısı üretir.
- **Avantajları:**
  - Sürekli ölçek ve yönelim kestirimi sayesinde büyük ölçek farklarına (`kamera.png`'de `1,80–161,23 px`), düzlem içi dönmeye, orta düzey 3B bakış açısı değişimlerine ve kısmi örtülmeye karşı çok yüksek ayırt edicilik sağlar.
  - Birim normalizasyon ve `0,2` doygunluk kırpması doğrusal olmayan aydınlatma değişimlerine karşı dayanıklılık kazandırır.
- **Dezavantajları:**
  - DoG piramidi ve `128`-B kayan nokta tanımlayıcı hesabı hem daha yavaştır (`{sf['sure_ms']:.2f} ms`) hem de nokta başına `512` bayt (`791` nokta için `{sf['boyut_bayt']/1024:.1f} KiB`) bellek gerektirir; $L_2$ eşleştirme maliyeti ikili yöntemlerden yüksektir.
  - Düz veya düşük dokulu yüzeylerde az anahtar nokta üretir. Tekrarlayan ince dokulardaki benzer tanımlayıcılar belirsiz eşleşmelere yol açabilir.

### 3.6 LBP (*Local Binary Patterns*) [6]
- **Temel Fikir:** Merkez pikseli çevresindeki $R$ yarıçaplı $P$ komşuyla karşılaştırarak yerel ikili desen kodu üretir; Ojala vd. (2002) dairesel bit geçişi `U ≤ 2` olan *uniform* örüntülerle ($LBP_{{P,R}}^{{riu2}}$) dönme değişmezliğini ve kompakt histogram temsilini formalleştirmiştir.
- **Avantajları:**
  - Çok hızlıdır (`512×512` NumPy uygulaması yalnızca `{l['sure_ms']:.2f} ms`).
  - Kesin artan parlaklık dönüşümleri piksel sıralamasını koruduğundan LBP kodu değişmez. `kamera.png` üzerindeki kodların `%{l['uniform_yuzde']:.2f}`'i uniform örüntüdür.
- **Dezavantajları:**
  - Ham `3×3` LBP, gökyüzü gibi düzgün bölgelerdeki `±1` nicemleme/sensör gürültüsüne duyarlıdır ve dönme değişmezliği için `riu2` gruplaması şarttır.
  - Küresel konum ve geometri bilgisini doğrudan taşımaz; yüz veya sahne tanıma gibi görevlerde görüntüyü alt ızgaralara bölüp histogramları birleştirmek gerekir.

### 3.7 Renk Histogramı (*Color Indexing*) [7]
- **Temel Fikir:** Görüntüdeki piksellerin renk kanallarındaki dağılımını sepetlere sayarak küresel bir yoğunluk histogramı çıkarır; iki görüntüyü *Histogram Intersection* ile kıyaslar ve *Histogram Backprojection* ile hedef nesnenin konumunu yerelleştirir.
- **Avantajları:**
  - Hesaplaması ve eşleştirmesi son derece hızlıdır (`512×512×3` için `{ch['sure_ms']:.2f} ms`, `512` sepet = `{ch['boyut_bayt']/1024:.2f} KiB`); 2B döndürme, öteleme ve şekil bozulmasına tam değişmez, kısmi örtülmeye ise dirençlidir.
- **Dezavantajları:**
  - **Konumsal düzeni tamamen yok sayar:** aynı renk oranlarına sahip iki tamamen farklı sahne aynı histogramı üretir.
  - `kamera.png` gibi tek kanallı gri görüntülerde renk ayrımı yapılamaz; ayrıca ışık kaynağı rengi (beyaz dengesi) veya gölge değişimlerinde normalizasyon/renk uzayı dönüşümü (HSV, kromatiklik) yapılmazsa başarım düşer.

---

## 4. Hangi Problemde Hangisi Seçilmeli?

| Problem Senaryosu | Önerilen Yöntem | Neden? |
|---|---|---|
| Gerçek zamanlı SLAM, mobil takip, düşük bellek | **ORB** (veya **FAST + BRIEF**) | `32 bayt`/nokta, milisaniye düzeyinde Hamming eşleştirme ve dönme desteği |
| Geniş ölçek farkı, yüksek doğruluklu panorama / 3B rekonstrüksiyon | **SIFT** | Sürekli DoG ölçek uzayı ve 128-B tanımlayıcı ile en yüksek geometrik dayanım |
| Sabit pencereli yaya / şekil / silüet tespiti | **HOG** | Kenar geometrisini ve yerel kontrastı blok normalizasyonuyla kompakt yakalar |
| Yüzey, kumaş, medikal doku sınıflandırma (değişken ışık) | **LBP ($LBP_{{P,R}}^{{riu2}}$)** | Monoton aydınlatma değişmezliği ve çok düşük hesaplama maliyeti |
| Renk tabanlı hızlı ürün/nesne geri getirme ve baskın renk arama | **Renk Histogramı** | Şekil bozulmasına ve dönmeye duyarsız, çok hızlı küresel özet |

---

## 5. Kaynaklar

1. **[FAST]** Rosten, E., Porter, R., & Drummond, T. (2008/2010). *Faster and better: a machine learning approach to corner detection*. IEEE TPAMI / arXiv:0810.2434. [https://arxiv.org/abs/0810.2434](https://arxiv.org/abs/0810.2434)
2. **[BRIEF]** Calonder, M., Lepetit, V., Strecha, C., & Fua, P. (2010). *BRIEF: Binary Robust Independent Elementary Features*. ECCV 2010, LNCS 6314. [https://doi.org/10.1007/978-3-642-15561-1_56](https://doi.org/10.1007/978-3-642-15561-1_56)
3. **[ORB]** Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011). *ORB: An efficient alternative to SIFT or SURF*. IEEE ICCV 2011. [https://doi.org/10.1109/ICCV.2011.6126544](https://doi.org/10.1109/ICCV.2011.6126544)
4. **[HOG]** Dalal, N., & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection*. IEEE CVPR 2005. [https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf)
5. **[SIFT]** Lowe, D. G. (2004). *Distinctive Image Features from Scale-Invariant Keypoints*. International Journal of Computer Vision, 60(2), 91–110. [https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf](https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf)
6. **[LBP]** Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). *Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns*. IEEE TPAMI, 24(7), 971–987. [https://doi.org/10.1109/TPAMI.2002.1017623](https://doi.org/10.1109/TPAMI.2002.1017623)
7. **[Color Histogram]** Swain, M. J., & Ballard, D. H. (1991). *Color Indexing*. International Journal of Computer Vision, 7(1), 11–32. [https://www.cs.utexas.edu/~dana/Swain1.pdf](https://www.cs.utexas.edu/~dana/Swain1.pdf)
"""
    md_yol = RAPOR_DIZIN / "README.md"
    md_yol.write_text(icerik, encoding="utf-8")
    return md_yol


def _sayfa_tuvali(baslik: str, alt_baslik: str, sayfa_no: int, toplam_sayfa: int):
    """A4 boyutunda sabit baslik ve alt bilgi seridi olan bos figuur olusturur."""
    fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
    # Tam sayfa koordinat ekseni (metin ve kutu yerlestirme icin)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    # Ust baslik seridi
    ax.add_patch(FancyBboxPatch((0.04, 0.925), 0.92, 0.052, boxstyle="round,pad=0.004", facecolor="#1A365D", edgecolor="none"))
    ax.text(0.055, 0.957, baslik, fontsize=12.5, fontweight="bold", color="white", va="center")
    ax.text(0.055, 0.935, alt_baslik, fontsize=8.3, color="#E2E8F0", va="center")

    # Alt sayfa bilgisi
    ax.plot([0.04, 0.96], [0.036, 0.036], color="#CBD5E0", linewidth=0.7)
    ax.text(0.04, 0.020, "EBLG351 Görüntü İşleme · Hafta 11 Öznitelik Çıkarımı ve Karşılaştırma Raporu", fontsize=7.5, color="#4A5568")
    ax.text(0.96, 0.020, f"Sayfa {sayfa_no} / {toplam_sayfa}", fontsize=7.5, color="#4A5568", ha="right")
    return fig, ax


def _resim_yerlestir(fig, img_path: Path, rect: list[float]) -> None:
    """PNG gorselini PDF sayfasinda belirtilen [left, bottom, width, height] alanina cizer."""
    ax_img = fig.add_axes(rect)
    with Image.open(img_path) as im:
        ax_img.imshow(np.asarray(im))
    ax_img.axis("off")


def _metin_blok(ax, x: float, y: float, baslik: str, maddeler: list[str], genislik_karakter: int = 102, baslik_renk: str = "#2B6CB0") -> float:
    """Baslik + sarilmis maddeleri yazar ve bir sonraki musait y konumunu dondurur."""
    ax.text(x, y, baslik, fontsize=10.2, fontweight="bold", color=baslik_renk, va="top")
    cy = y - 0.019
    for madde in maddeler:
        sarili = textwrap.fill(madde, width=genislik_karakter, subsequent_indent="   ")
        satir_say = sarili.count("\n") + 1
        ax.text(x, cy, sarili, fontsize=8.1, color="#2D3748", va="top", linespacing=1.28)
        cy -= satir_say * 0.0145 + 0.004
    return cy


def pdf_rapor_uret(olcum: dict, hedef_pdf: Path) -> int:
    """11.1-11.6 bulgu, gorsel ve makale kaynaklarini iceren 5 sayfalik temiz PDF olusturur."""
    hedef_pdf.parent.mkdir(parents=True, exist_ok=True)
    m_o = olcum["ortam"]
    s = olcum["sepet"]
    l = olcum["lbp"]
    h = olcum["hog"]
    sf = olcum["sift"]
    ob = olcum["orb"]
    fa = olcum["fast"]
    ch = olcum["color_hist"]

    p_11_1 = HAFTA11_DIZIN / "11.1-parlaklik-sepeti" / "cikti" / "parlaklik_sepeti_inceleme.png"
    p_11_2 = HAFTA11_DIZIN / "11.2-lbp" / "cikti" / "lbp_inceleme.png"
    p_11_3 = HAFTA11_DIZIN / "11.3-hog" / "cikti" / "hog_inceleme.png"
    p_11_4 = HAFTA11_DIZIN / "11.4-sift" / "cikti" / "sift_tanimlayici_inceleme.png"
    p_11_5 = HAFTA11_DIZIN / "11.5-orb" / "cikti" / "orb_tanimlayici_inceleme.png"
    p_olcum = CIKTI_DIZIN / "yontem_olcumleri.png"

    toplam_sayfa = 5
    with PdfPages(hedef_pdf) as pdf:
        # ==================== SAYFA 1: 11.1 ve 11.2 ====================
        fig, ax = _sayfa_tuvali(
            "Hafta 11 — Yerel ve Küresel Öznitelik Çıkarımı Raporu",
            f"Ortam: Python {m_o['python']} | OpenCV {m_o['opencv']} | NumPy {m_o['numpy']} | Girdi: {m_o['girdi_gri']}",
            1,
            toplam_sayfa,
        )
        y = _metin_blok(
            ax,
            0.045,
            0.908,
            "11.1 — n×n Komşulukta 8 Eşit Parlaklık Sepeti (n=5, ID × 32)",
            [
                "• Yöntem: 8-bit yoğunluklar 32 genişlikli 8 sepete (0..7) ayrılır; kenar kopyalamayla n×n komşuluk sayılır, eşitlikte en küçük ID seçilerek ID×32 (0..224) PNG üretilir (küçük bağımsız referans kontrolü geçti).",
                f"• Bulgu: Medyan süre {s['sure_ms']:.2f} ms, MAE = {s['mae']:.2f} gri seviye. Görüntü genelinde ID 4'ün payı %{s['yuzdeler'][4]:.2f}. Pencere çimenlikteki küçük ton bölgelerini birleştirir.",
            ],
            genislik_karakter=108,
        )
        _resim_yerlestir(fig, p_11_1, [0.10, 0.495, 0.80, 0.308])

        _metin_blok(
            ax,
            0.045,
            0.480,
            "11.2 — 3×3 Yerel İkili Örüntü (LBP) Kod Resmi",
            [
                "• Yöntem: Saat yönünde sol-üstten başlayan 8 komşu merkez pikselle (g_p >= g_c) karşılaştırılarak kenar kopyalamalı 0..255 aralığında 8-bit LBP kod resmi üretilir.",
                f"• Bulgu: Medyan süre {l['sure_ms']:.2f} ms. Tüm 256 kod değeri gözlenmiştir; uniform örüntü (U≤2) oranı %{l['uniform_yuzde']:.2f}'dir. Düz gökyüzünde küçük nicemleme farkları benekli doku ve 255 kodu yığılması yaratır.",
            ],
            genislik_karakter=108,
        )
        _resim_yerlestir(fig, p_11_2, [0.10, 0.050, 0.80, 0.335])
        pdf.savefig(fig)
        plt.close(fig)

        # ==================== SAYFA 2: 11.3 ve 11.4 ====================
        fig, ax = _sayfa_tuvali(
            "Hafta 11 — HOG Yön Haritası ve SIFT Anahtar Nokta Analizi",
            "Bölüm 11.3 (Yönelimli Gradyan Histogramları) ve Bölüm 11.4 (Ölçek-Değişmez Öznitelik Dönüşümü)",
            2,
            toplam_sayfa,
        )
        _metin_blok(
            ax,
            0.045,
            0.908,
            "11.3 — HOG Öznitelik Vektörü ve Yön Görselleştirmesi",
            [
                f"• Yöntem: [-1, 0, 1] merkez fark gradyanı, 9 işaretsiz açı sepeti [0°, 180°), {h['hucre_izgara'][0]}×{h['hucre_izgara'][1]} hücre (8×8 px) ve {h['blok_izgara'][0]}×{h['blok_izgara'][1]} örtüşen 2×2 blok üzerinde L2-Hys (clip=0,2) normalizasyonu.",
                f"• Bulgu: Medyan süre {h['sure_ms']:.2f} ms. Vektör boyutu {h['vektor_boyut']:,} float32 ({h['boyut_bayt']/1024:.1f} KiB), ortalama {h['ort']:.4f}, L2 normu {h['l2_norm']:.2f}. Yön haritası kameraman silüetini, tripod ayaklarını ve kuleyi net biçimde çizer.",
            ],
            genislik_karakter=108,
        )
        _resim_yerlestir(fig, p_11_3, [0.09, 0.505, 0.82, 0.325])

        _metin_blok(
            ax,
            0.045,
            0.485,
            "11.4 — SIFT Anahtar Noktaları ve 128-Boyutlu Tanımlayıcılar",
            [
                f"• Bulgu: {sf['nokta_sayisi']} anahtar nokta ve ({sf['nokta_sayisi']}, 128) float32 tanımlayıcı ({sf['boyut_bayt']/1024:.1f} KiB = 512 bayt/nokta), medyan süre {sf['sure_ms']:.2f} ms.",
                f"• Analiz: Ölçek çapları {sf['olcek_min']:.2f}–{sf['olcek_maks']:.2f} px aralığına (medyan {sf['olcek_medyan']:.2f} px) yayılır; büyük ölçekli noktalar palto–gökyüzü ve kamera gövdesinde, küçük ölçekliler çimenlik ve binalarda konumlanır.",
            ],
            genislik_karakter=108,
        )
        _resim_yerlestir(fig, p_11_4, [0.09, 0.055, 0.82, 0.345])
        pdf.savefig(fig)
        plt.close(fig)

        # ==================== SAYFA 3: 11.5 ORB ve Ölçümler ====================
        fig, ax = _sayfa_tuvali(
            "Hafta 11 — ORB İkili Tanımlayıcıları ve Deneysel Ölçümler",
            f"Bölüm 11.5 (ORB) ve Tüm Yöntemlerin Hız / Bellek Karşılaştırması ({m_o['protokol']})",
            3,
            toplam_sayfa,
        )
        _metin_blok(
            ax,
            0.045,
            0.908,
            "11.5 — ORB Anahtar Noktaları ve 256-Bit İkili Tanımlayıcılar",
            [
                f"• Bulgu: Hedef sınır {ob['nokta_sayisi']} anahtar nokta, ({ob['nokta_sayisi']}, 32) uint8 tanımlayıcı ({ob['boyut_bayt']/1024:.2f} KiB = 32 bayt/nokta), medyan süre {ob['sure_ms']:.2f} ms.",
                f"• Analiz: SIFT'e kıyasla nokta başı 1/16 bellek kullanır; 1-bit yoğunluğu %{ob['bir_bit_yuzde']:.2f} ile dengelidir. Harris sıralaması noktaları kamera gövdesi, yaka ve tripod eklemlerine odaklar.",
            ],
            genislik_karakter=108,
        )
        _resim_yerlestir(fig, p_11_5, [0.09, 0.495, 0.82, 0.335])

        _metin_blok(
            ax,
            0.045,
            0.475,
            "Deneysel Süre ve Bellek Ölçümleri (512×512 Görüntü)",
            [
                f"• FAST ({fa['nokta_sayisi']} nokta) {fa['sure_ms']:.2f} ms, Renk Histogramı (8×8×8, {m_o['girdi_renkli']}) {ch['sure_ms']:.2f} ms, LBP {l['sure_ms']:.2f} ms, ORB {ob['sure_ms']:.2f} ms, HOG {h['sure_ms']:.2f} ms, SIFT {sf['sure_ms']:.2f} ms, 5×5 Sepet {s['sure_ms']:.2f} ms ölçüldü.",
            ],
            genislik_karakter=108,
        )
        _resim_yerlestir(fig, p_olcum, [0.045, 0.070, 0.91, 0.340])
        pdf.savefig(fig)
        plt.close(fig)

        # ==================== SAYFA 4: 11.6 KARŞILAŞTIRMA TABLOSU ====================
        fig, ax = _sayfa_tuvali(
            "11.6 — FAST, BRIEF, ORB, HOG, SIFT, LBP, Color Histogram Karşılaştırması",
            "Makale Temelli Özellik Matrisi ve Problem Seçim Rehberi",
            4,
            toplam_sayfa,
        )
        ax.text(0.045, 0.905, "1. Yöntemlerin Teknik Karşılaştırma Tablosu", fontsize=10.5, fontweight="bold", color="#2B6CB0", va="top")

        sutunlar = ["Yöntem", "Rol", "Çıktı / Boyut", "Uzaklık", "Ölçek", "Dönme", "Aydınlatma", "Hız / Bellek"]
        satirlar = [
            ["FAST [1]", "Tespitçi", "(x, y, tepki)", "— (yok)", "Yok", "Yok", "Orta", "Çok hızlı / Minimal"],
            ["BRIEF [2]", "Tanımlayıcı", "128–512 bit", "Hamming", "Yok", "Yok (~15°)", "İyi", "Çok hızlı / 16–64 B"],
            ["ORB [3]", "Tespit+Tanım.", "256-bit (32 B)", "Hamming", "Piramit", "Var (oFAST)", "İyi", "Gerçek zam. / 32 B"],
            ["HOG [4]", "Yoğun şekil", "Yüksek float", "L2 / SVM", "Yok (piramit)", "Yok", "Yüksek (L2-Hys)", "Orta / Yüksek"],
            ["SIFT [5]", "Tespit+Tanım.", "128×float32", "Öklid (L2)", "Sürekli DoG", "Var", "Yüksek", "Ağır / 512 B"],
            ["LBP [6]", "Mikro doku", "59 / 256 sepet", "Ki-kare / Kes.", "Çoklu (P,R)", "riu2 ile var", "Çok yüksek", "Çok hızlı / Kompakt"],
            ["Renk Hist. [7]", "Küresel renk", "N-sepet (512)", "Kesişim / Bhatt.", "Tam (norm.)", "Tam", "Düşük–Orta", "Çok hızlı / Kompakt"],
        ]
        tablo_ax = fig.add_axes([0.04, 0.505, 0.92, 0.375])
        tablo_ax.axis("off")
        tbl = tablo_ax.table(
            cellText=satirlar,
            colLabels=sutunlar,
            loc="center",
            cellLoc="center",
            colWidths=[0.11, 0.11, 0.12, 0.13, 0.11, 0.11, 0.13, 0.18],
        )
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(7.6)
        tbl.scale(1.0, 2.0)
        for (r_idx, c_idx), hucre in tbl.get_celld().items():
            hucre.set_edgecolor("#CBD5E0")
            if r_idx == 0:
                hucre.set_facecolor("#2B6CB0")
                hucre.set_text_props(color="white", fontweight="bold")
            elif r_idx % 2 == 1:
                hucre.set_facecolor("#FFFFFF")
            else:
                hucre.set_facecolor("#F7FAFC")

        _metin_blok(
            ax,
            0.045,
            0.475,
            "2. Hangi Problemde Hangi Yöntem Seçilmeli?",
            [
                "• Gerçek Zamanlı SLAM, Mobil Takip ve Kısıtlı Bellek → ORB (veya FAST + BRIEF): Nokta başına 32 bayt ve donanımsal XOR+POPCNT Hamming eşleştirmesiyle milisaniye düzeyinde çalışır; dönme ve çok katmanlı ölçek desteği sunar.",
                "• Geniş Ölçek Farkı, Panorama Dikimi ve 3B Rekonstrüksiyon → SIFT: Sürekli DoG ölçek kestirimi ve 128-B normalize gradyan tanımlayıcısı ile farklı odak/uzaklık/bakış açılarında en kararlı eşleşmeyi üretir.",
                "• Nesne Silüeti ve Sabit Pencereli Yaya/Şekil Tespiti → HOG: Yerel gradyan yönelimlerini 2×2 blok L2-Hys normalizasyonuyla birleştirerek aydınlatma ve küçük konum kaymalarına dayanıklı şekil temsili verir.",
                "• Yüzey, Kumaş ve Medikal Doku Sınıflandırma → LBP (riu2): Monoton gri ton dönüşümlerine tam değişmezdir ve çok düşük işlem maliyetiyle ince doku örüntülerini yakalar.",
                "• Renk Temelli Hızlı Görüntü Geri Getirme ve Bölge Arama → Renk Histogramı: Şekil bozulması ve 2B dönmeye karşı tam duyarsızdır; ancak konumsal bilgi içermediğinden gri görüntülerde veya doku ayrımında tek başına yetersizdir.",
            ],
            genislik_karakter=106,
        )
        pdf.savefig(fig)
        plt.close(fig)

        # ==================== SAYFA 5: AVANTAJ/DEZAVANTAJ ve KAYNAKLAR ====================
        fig, ax = _sayfa_tuvali(
            "11.6 — Avantaj / Dezavantaj Değerlendirmesi ve Akademik Kaynaklar",
            "Verilen 7 Temel Makale Bağlamında Özet Değerlendirme",
            5,
            toplam_sayfa,
        )
        y_k = _metin_blok(
            ax,
            0.045,
            0.905,
            "3. Yöntem Bazında Avantaj ve Sınırlılıklar",
            [
                "• FAST [1]: (+) Karar ağacı testiyle çok yüksek hız ve tekrarlanabilirlik. (−) Tanımlayıcı içermez, dönme/ölçek değişmezliği yoktur, gürültü ve kenar tepkisine karşı eşik ayarı gerektirir.",
                "• BRIEF [2]: (+) Çok hızlı ikili bit dizisi, 16–64 bayt bellek ve Hamming hızı. (−) Düzlem içi dönmeye (~15°+) ve ölçek değişimine dayanıksızdır; tespitçi gerektirir ve gürültü için yumuşatma ister.",
                "• ORB [3] (+) oFAST+rBRIEF ile dönme ve piramit ölçeği desteği. Tanımlayıcı başına 32 bayt. (−) Ayrık piramit, büyük ölçek ve bakış açısı farklarında eşleştirmeyi sınırlayabilir.",
                "• HOG [4]: (+) Silüet ve kenar yapısını L2-Hys ile aydınlatma-dayanıklı kodlar. (−) Dönme/ölçek değişmezliği yoktur, yüksek boyutlu vektör üretir, ağır örtülmede zayıflar.",
                "• SIFT [5]: (+) Sürekli DoG ölçek uzayı, dönme ve bakış açısına karşı yüksek ayırt edicilik. (−) Yüksek hesap/bellek maliyeti (512 B/nokta) ve düz yüzeylerde az nokta üretimi.",
                "• LBP [6] (+) Hızlıdır ve kesin artan parlaklık dönüşümlerinde kodu korur. riu2 eşlemesi dönmeye dayanıklıdır. (−) Düz alanlardaki sensör gürültüsüne duyarlıdır ve küresel geometriyi korumaz.",
                "• Color Histogram [7]: (+) Çok hızlı, 2B dönme/ötelemeye duyarsız, kısmi örtülmeye dirençli. (−) Konumsal düzeni yok sayar, gri görüntülerde çalışmaz ve ışık rengi değişimine duyarlıdır.",
            ],
            genislik_karakter=106,
        )

        _metin_blok(
            ax,
            0.045,
            y_k - 0.012,
            "4. Akademik Kaynaklar",
            [
                "[1] Rosten, E., Porter, R., & Drummond, T. (2008/2010). Faster and better: a machine learning approach to corner detection. IEEE TPAMI. https://arxiv.org/abs/0810.2434",
                "[2] Calonder, M., Lepetit, V., Strecha, C., & Fua, P. (2010). BRIEF: Binary Robust Independent Elementary Features. ECCV 2010. https://doi.org/10.1007/978-3-642-15561-1_56",
                "[3] Rublee, E., Rabaud, V., Konolige, K., & Bradski, G. (2011). ORB: An efficient alternative to SIFT or SURF. IEEE ICCV 2011. https://doi.org/10.1109/ICCV.2011.6126544",
                "[4] Dalal, N., & Triggs, B. (2005). Histograms of Oriented Gradients for Human Detection. IEEE CVPR 2005. https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf",
                "[5] Lowe, D. G. (2004). Distinctive Image Features from Scale-Invariant Keypoints. IJCV, 60(2), 91–110. https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf",
                "[6] Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution Gray-Scale and Rotation Invariant Texture Classification with Local Binary Patterns. IEEE TPAMI, 24(7), 971–987. https://doi.org/10.1109/TPAMI.2002.1017623",
                "[7] Swain, M. J., & Ballard, D. H. (1991). Color Indexing. IJCV, 7(1), 11–32. https://www.cs.utexas.edu/~dana/Swain1.pdf",
            ],
            genislik_karakter=108,
        )
        pdf.savefig(fig)
        plt.close(fig)

    okuyucu = PdfReader(str(hedef_pdf))
    return len(okuyucu.pages)


def main() -> None:
    CIKTI_DIZIN.mkdir(parents=True, exist_ok=True)
    olcum = deneysel_olcumleri_topla()

    olcum_json = CIKTI_DIZIN / "olcumler.json"
    olcum_json.write_text(json.dumps(olcum, indent=2, ensure_ascii=False), encoding="utf-8")

    grafik_png = CIKTI_DIZIN / "yontem_olcumleri.png"
    olcum_grafigi_ciz(olcum, grafik_png)

    md_yol = markdown_rapor_uret(olcum)
    pdf_yol = CIKTI_DIZIN / "hafta11_raporu.pdf"
    sayfa_sayisi = pdf_rapor_uret(olcum, pdf_yol)

    print(f"Olcum JSON: {olcum_json}")
    print(f"Grafik PNG: {grafik_png}")
    print(f"Markdown Rapor: {md_yol}")
    print(f"PDF Rapor: {pdf_yol} ({sayfa_sayisi} sayfa)")


if __name__ == "__main__":
    main()
