"""Seçilen ROI bölgelerinden normalize öznitelik vektörü çıkarma ve yakınlık ölçümü."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

KLASOR = Path(__file__).resolve().parent
KOK = KLASOR.parent
for _yardimci in (
    "hafta5/5.1-renk-kanallari-histogram",
    "hafta11/11.1-parlaklik-sepeti",
    "hafta11/11.2-lbp",
    "hafta11/11.3-hog",
):
    sys.path.insert(0, str(KOK / _yardimci))

from hog_vektor_yon import hog_hesapla
from kendi_fonksiyonum import kendi_calchist
from lbp_3x3 import lbp_3x3_hesapla
from parlaklik_sepeti import baskin_parlaklik_sepeti

VARSAYILAN_GIRDI = KOK / "hafta5/girdi/astronot.png"
VARSAYILAN_CIKTI = KLASOR / "cikti"
ROI_BOYUT = (128, 128)
BLOK_ADLARI = ("renk", "lbp", "hog", "parlaklik")
BLOK_BOYUTLARI = {"renk": 96, "lbp": 256, "hog": 1764, "parlaklik": 8}
TOPLAM_BOYUT = sum(BLOK_BOYUTLARI.values())

# (ad, x, y, w, h) — astronot.png (512x512) üzerinde dört anlamlı bölge
VARSAYILAN_ROILAR: tuple[tuple[str, int, int, int, int], ...] = (
    ("yuz", 176, 48, 118, 132),
    ("kiyafet_ust", 36, 266, 86, 104),
    ("kiyafet_alt", 36, 400, 86, 96),
    ("mekik", 358, 36, 106, 214),
)

PALET = ("#E63946", "#2A9D8F", "#D97706", "#2563EB", "#8338EC", "#FF006E")


def goruntu_oku(yol: Path) -> np.ndarray:
    """Renkli BGR görüntüyü diskten okur."""
    if not yol.is_file():
        raise FileNotFoundError(f"Görüntü bulunamadı: {yol}")
    ham = np.frombuffer(yol.read_bytes(), dtype=np.uint8)
    goruntu = cv2.imdecode(ham, cv2.IMREAD_COLOR)
    if goruntu is None or goruntu.size == 0:
        raise ValueError(f"Görüntü okunamadı: {yol}")
    return goruntu


def roi_ayristir(metin: str, sira: int) -> tuple[str, int, int, int, int]:
    """'ad:x,y,w,h' veya 'x,y,w,h' biçimindeki ROI tanımını ayrıştırır."""
    if ":" in metin:
        ad, parca = metin.split(":", 1)
        ad = ad.strip()
        if not ad:
            raise ValueError(f"Boş ROI adı: {metin!r}")
    else:
        ad, parca = f"roi_{sira}", metin

    degerler = [p.strip() for p in parca.split(",")]
    if len(degerler) != 4:
        raise ValueError(f"ROI dört tamsayı (x,y,w,h) içermelidir: {metin!r}")
    try:
        x, y, w, h = (int(v) for v in degerler)
    except ValueError as hata:
        raise ValueError(f"ROI koordinatları tamsayı olmalıdır: {metin!r}") from hata
    return ad, x, y, w, h


def roi_kirp(goruntu: np.ndarray, kutu: tuple[int, int, int, int]) -> np.ndarray:
    """Görüntüden (x, y, w, h) bölgesini sınır kontrolüyle kırpar."""
    x, y, w, h = kutu
    yukseklik, genislik = goruntu.shape[:2]
    if w <= 0 or h <= 0:
        raise ValueError(f"ROI genişlik ve yükseklik pozitif olmalıdır: {kutu}")
    if x < 0 or y < 0 or x + w > genislik or y + h > yukseklik:
        raise ValueError(
            f"ROI görüntü sınırları ({genislik}x{yukseklik}) dışında: {kutu}"
        )
    return goruntu[y : y + h, x : x + w].copy()


def l2_normalize(vektor: np.ndarray) -> np.ndarray:
    """Vektörü kendi L2 norm hesabımızla birim uzunluğa indirger (float32)."""
    v = np.asarray(vektor, dtype=np.float32).ravel()
    norm = float(np.sqrt(np.sum(v * v, dtype=np.float64)))
    if norm == 0.0:
        return np.zeros_like(v, dtype=np.float32)
    return (v / norm).astype(np.float32)


def roi_oznitelik_cikar(roi_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Kırpılmış ROI için 4 normalize öznitelik bloğu ve birleşik vektör üretir."""
    if roi_bgr.ndim != 3 or roi_bgr.shape[2] != 3:
        raise ValueError(f"3 kanallı BGR ROI bekleniyor, gelen: {roi_bgr.shape}")

    inter = cv2.INTER_AREA if min(roi_bgr.shape[:2]) >= ROI_BOYUT[0] else cv2.INTER_LINEAR
    olcekli = cv2.resize(roi_bgr, ROI_BOYUT, interpolation=inter)
    gri = cv2.cvtColor(olcekli, cv2.COLOR_BGR2GRAY)

    # 1) Renk histogramı (hafta5 kendi_calchist, kanal başına 32 sepet -> 96)
    renk = np.concatenate(
        [kendi_calchist(kanal).reshape(32, 8).sum(axis=1) for kanal in cv2.split(olcekli)]
    )
    # 2) 3x3 LBP histogramı (hafta11 -> 256)
    lbp = np.bincount(lbp_3x3_hesapla(gri).ravel(), minlength=256)
    # 3) HoG vektörü (hafta11, 16x16 hücre -> 1764)
    hog = hog_hesapla(gri, hucre_boyutu=16)["vektor"]
    # 4) Ek öznitelik: 5x5 komşuluk baskın parlaklık sepeti histogramı (hafta11 -> 8)
    parlaklik_id, _ = baskin_parlaklik_sepeti(gri, n=5)
    parlaklik = np.bincount(parlaklik_id.ravel(), minlength=8)

    bloklar = {
        "renk": l2_normalize(renk),
        "lbp": l2_normalize(lbp),
        "hog": l2_normalize(hog),
        "parlaklik": l2_normalize(parlaklik),
    }
    # Her blok birim normda olduğu için birleştirmede 4 öznitelik eşit ağırlık alır.
    bloklar["hepsi"] = l2_normalize(np.concatenate([bloklar[ad] for ad in BLOK_ADLARI]))
    return bloklar


def oklid_uzakligi(u: np.ndarray, v: np.ndarray) -> float:
    """İki vektör arasındaki Öklid (L2) uzaklığını saf NumPy ile hesaplar."""
    fark = np.asarray(u, dtype=np.float64) - np.asarray(v, dtype=np.float64)
    return float(np.sqrt(np.sum(fark * fark)))


def kosinus_benzerligi(u: np.ndarray, v: np.ndarray) -> float:
    """İki vektör arasındaki kosinüs benzerliğini saf NumPy ile hesaplar."""
    a = np.asarray(u, dtype=np.float64)
    b = np.asarray(v, dtype=np.float64)
    payda = float(np.sqrt(np.sum(a * a)) * np.sqrt(np.sum(b * b)))
    if payda == 0.0:
        return 0.0
    return float(np.clip(np.sum(a * b) / payda, -1.0, 1.0))


def yakinlik_matrisi(vektorler: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Verilen vektör listesi için ikili Öklid uzaklığı ve kosinüs benzerliği matrisleri."""
    n = len(vektorler)
    oklid = np.zeros((n, n), dtype=np.float64)
    kosinus = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            oklid[i, j] = oklid_uzakligi(vektorler[i], vektorler[j])
            kosinus[i, j] = kosinus_benzerligi(vektorler[i], vektorler[j])
    return oklid, kosinus


def gorsel_ciz(
    goruntu_bgr: np.ndarray,
    roilar: list[tuple[str, int, int, int, int]],
    kirpiklar: list[np.ndarray],
    oklid: np.ndarray,
    kosinus: np.ndarray,
    hedef: Path,
) -> None:
    """ROI kutularını, kırpılmış bölgeleri ve yakınlık matrisini tek panoda çizer."""
    n = len(roilar)
    adlar = [r[0] for r in roilar]
    rgb = cv2.cvtColor(goruntu_bgr, cv2.COLOR_BGR2RGB)

    fig = plt.figure(figsize=(13.5, 7.6), dpi=160, facecolor="white")
    dis = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[0.85, 1.15], wspace=0.22, hspace=0.34)

    # Sol: Orijinal görüntü ve belirgin ROI kutuları
    ax_img = fig.add_subplot(dis[:, 0])
    ax_img.imshow(rgb)
    ax_img.set_title(
        f"Seçilen bölgeler ({goruntu_bgr.shape[1]}×{goruntu_bgr.shape[0]})",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax_img.axis("off")

    for i, (ad, x, y, w, h) in enumerate(roilar):
        renk = PALET[i % len(PALET)]
        ax_img.add_patch(
            patches.Rectangle((x, y), w, h, linewidth=2.8, edgecolor=renk, facecolor="none")
        )
        etiket_y = max(14, y - 6) if y > 24 else y + 16
        ax_img.text(
            x + 2,
            etiket_y,
            f"{i + 1}: {ad}",
            color="white",
            fontsize=9.5,
            fontweight="bold",
            va="bottom" if y > 24 else "top",
            bbox=dict(boxstyle="round,pad=0.25", facecolor=renk, edgecolor="white", linewidth=1.0),
        )

    # Sağ üst: Kırpılmış ROI örnekleri
    ic_roi = dis[0, 1].subgridspec(1, n, wspace=0.14)
    for i, ((ad, x, y, w, h), parca) in enumerate(zip(roilar, kirpiklar)):
        renk = PALET[i % len(PALET)]
        ax_r = fig.add_subplot(ic_roi[0, i])
        ax_r.imshow(cv2.cvtColor(parca, cv2.COLOR_BGR2RGB))
        ax_r.set_title(f"{i + 1}. {ad}\n({x},{y},{w},{h})", fontsize=8.5, fontweight="bold", color=renk)
        ax_r.set_xticks([])
        ax_r.set_yticks([])
        for kenar in ax_r.spines.values():
            kenar.set_edgecolor(renk)
            kenar.set_linewidth(2.4)

    # Sağ alt: İkili Öklid uzaklığı ve kosinüs benzerliği matrisi
    ax_m = fig.add_subplot(dis[1, 1])
    en_buyuk = max(float(oklid.max()), 1e-6)
    im = ax_m.imshow(oklid, cmap="YlGnBu", vmin=0.0, vmax=en_buyuk)
    ax_m.set_title("Normalize Birleşik Vektör Yakınlık Matrisi (d: Öklid, cos: Kosinüs)", fontsize=10.5, fontweight="bold", pad=8)
    ax_m.set_xticks(range(n), [f"{i + 1}:{a}" for i, a in enumerate(adlar)], fontsize=9, rotation=15, ha="right")
    ax_m.set_yticks(range(n), [f"{i + 1}:{a}" for i, a in enumerate(adlar)], fontsize=9)

    for i in range(n):
        for j in range(n):
            yazi_renk = "white" if oklid[i, j] > en_buyuk * 0.58 else "#1A202C"
            ax_m.text(
                j,
                i,
                f"d={oklid[i, j]:.3f}\ncos={kosinus[i, j]:.3f}",
                ha="center",
                va="center",
                fontsize=8.3,
                fontweight="bold" if i != j else "normal",
                color=yazi_renk,
            )

    cb = fig.colorbar(im, ax=ax_m, fraction=0.046, pad=0.04)
    cb.set_label("Öklid Uzaklığı (küçük = daha yakın)", fontsize=8.5)

    fig.suptitle(
        "Bölgelere göre renk, doku, kenar yönü ve parlaklık (2124 boyut)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    hedef.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(hedef, bbox_inches="tight")
    plt.close(fig)


def calistir(
    girdi_yolu: Path,
    roilar: list[tuple[str, int, int, int, int]],
    cikti_dizini: Path,
) -> dict:
    """Tüm akışı çalıştırır: kırpma, öznitelik çıkarımı, yakınlık ölçümü, kayıt."""
    if len(roilar) < 2:
        raise ValueError("Karşılaştırma için en az iki ROI verilmelidir.")

    goruntu = goruntu_oku(girdi_yolu)
    kirpiklar: list[np.ndarray] = []
    blok_listeleri: dict[str, list[np.ndarray]] = {ad: [] for ad in (*BLOK_ADLARI, "hepsi")}

    for _, x, y, w, h in roilar:
        parca = roi_kirp(goruntu, (x, y, w, h))
        kirpiklar.append(parca)
        oz = roi_oznitelik_cikar(parca)
        for anahtar in blok_listeleri:
            blok_listeleri[anahtar].append(oz[anahtar])

    oklid, kosinus = yakinlik_matrisi(blok_listeleri["hepsi"])
    blok_oklid = {
        ad: np.round(yakinlik_matrisi(blok_listeleri[ad])[0], 6).tolist() for ad in BLOK_ADLARI
    }

    adlar = [r[0] for r in roilar]
    ciftler = [
        (oklid[i, j], kosinus[i, j], adlar[i], adlar[j])
        for i in range(len(roilar))
        for j in range(i + 1, len(roilar))
    ]
    ciftler.sort(key=lambda item: item[0])

    cikti_dizini.mkdir(parents=True, exist_ok=True)
    np.savez(
        cikti_dizini / "vektorler.npz",
        roi_adlari=np.array(adlar),
        roi_kutulari=np.array([[x, y, w, h] for _, x, y, w, h in roilar], dtype=np.int32),
        **{anahtar: np.stack(liste) for anahtar, liste in blok_listeleri.items()},
    )

    try:
        girdi_etiket = str(girdi_yolu.resolve().relative_to(KOK))
    except ValueError:
        girdi_etiket = str(girdi_yolu)

    olcumler = {
        "girdi": girdi_etiket,
        "goruntu_boyutu": [int(goruntu.shape[1]), int(goruntu.shape[0])],
        "roi_olcek_boyutu": list(ROI_BOYUT),
        "blok_boyutlari": {**BLOK_BOYUTLARI, "hepsi": TOPLAM_BOYUT},
        "roilar": [
            {
                "ad": ad,
                "kutu": {"x": x, "y": y, "w": w, "h": h},
                "l2_norm": round(float(np.sqrt(np.sum(v.astype(np.float64) ** 2))), 6),
            }
            for (ad, x, y, w, h), v in zip(roilar, blok_listeleri["hepsi"])
        ],
        "oklid_uzakligi": np.round(oklid, 6).tolist(),
        "kosinus_benzerligi": np.round(kosinus, 6).tolist(),
        "blok_oklid_uzakligi": blok_oklid,
        "en_yakin_cift": {
            "roilar": [ciftler[0][2], ciftler[0][3]],
            "oklid": round(float(ciftler[0][0]), 6),
            "kosinus": round(float(ciftler[0][1]), 6),
        },
        "en_uzak_cift": {
            "roilar": [ciftler[-1][2], ciftler[-1][3]],
            "oklid": round(float(ciftler[-1][0]), 6),
            "kosinus": round(float(ciftler[-1][1]), 6),
        },
    }
    (cikti_dizini / "olcumler.json").write_text(
        json.dumps(olcumler, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    gorsel_ciz(goruntu, roilar, kirpiklar, oklid, kosinus, cikti_dizini / "roi_karsilastirma.png")
    return olcumler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Seçilen ROI bölgelerinden öznitelik vektörü çıkarır ve yakınlık ölçer."
    )
    parser.add_argument("--girdi", type=Path, default=VARSAYILAN_GIRDI, help="Girdi renkli görüntü yolu")
    parser.add_argument(
        "--roi",
        action="append",
        help="ROI tanımı: 'ad:x,y,w,h' veya 'x,y,w,h' (en az 2 kez verin; boşsa varsayılanlar kullanılır)",
    )
    parser.add_argument("--cikti", type=Path, default=VARSAYILAN_CIKTI, help="Çıktı klasörü")
    args = parser.parse_args()

    roilar = (
        [roi_ayristir(metin, i) for i, metin in enumerate(args.roi, 1)]
        if args.roi
        else list(VARSAYILAN_ROILAR)
    )
    olcum = calistir(args.girdi, roilar, args.cikti)
    print(f"Girdi: {olcum['girdi']} | Vektör boyutu: {olcum['blok_boyutlari']['hepsi']}")
    print(
        f"En yakın: {olcum['en_yakin_cift']['roilar']} "
        f"(d={olcum['en_yakin_cift']['oklid']:.4f}, cos={olcum['en_yakin_cift']['kosinus']:.4f})"
    )
    print(
        f"En uzak:  {olcum['en_uzak_cift']['roilar']} "
        f"(d={olcum['en_uzak_cift']['oklid']:.4f}, cos={olcum['en_uzak_cift']['kosinus']:.4f})"
    )


if __name__ == "__main__":
    main()
