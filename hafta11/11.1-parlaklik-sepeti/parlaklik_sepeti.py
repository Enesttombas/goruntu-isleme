"""Hafta 11 - 11.1: n x n komsulukta 8 esit parlaklik sepeti baskin haritasi."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HAFTA11_DIZIN = Path(__file__).resolve().parents[1]
if str(HAFTA11_DIZIN) not in sys.path:
    sys.path.insert(0, str(HAFTA11_DIZIN))

from ortak import arguman_ayristirici, gri_goruntu_yukle, png_kaydet

SEPET_SAYISI = 8
SEPET_GENISLIGI = 32  # 256 / 8 = 32 -> [0..31], [32..63], ..., [224..255]
VARSAYILAN_CIKTI = Path(__file__).resolve().parent / "cikti"


def pencere_boyutu_dogrula(n: int) -> int:
    """n degerinin tek ve pozitif tam sayi oldugunu dogrular."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise ValueError(f"n tam sayi olmalidir, gelen tip: {type(n).__name__}")
    n_int = int(n)
    if n_int < 1 or n_int % 2 == 0:
        raise ValueError(f"n tek ve pozitif tam sayi olmalidir (ornegin 1, 3, 5, 7), gelen: {n_int}")
    return n_int


def baskin_parlaklik_sepeti(gri: np.ndarray, n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Her pikselin n x n komsulugundaki baskin parlaklik sepetini (ID ve ID*32) dondurur.

    Kurallar:
    - 8 esit sepet: bin_id = piksel // 32 (0..7)
    - Kenar tasirmasi: en yakin kenar pikselinin kopyalanmasi (edge replication)
    - Esitlik durumu: en kucuk sepet ID'si secilir
    - Cikti goruntusu: ID * 32 (0, 32, 64, 96, 128, 160, 192, 224) uint8
    """
    if gri.ndim != 2:
        raise ValueError(f"2B gri goruntu bekleniyor, gelen boyut: {gri.shape}")
    if gri.dtype != np.uint8:
        raise ValueError(f"uint8 goruntu bekleniyor, gelen dtype: {gri.dtype}")

    n = pencere_boyutu_dogrula(n)
    sepetler = (gri // SEPET_GENISLIGI).astype(np.uint8)
    if n == 1:
        return sepetler, (sepetler * SEPET_GENISLIGI).astype(np.uint8)

    yaricap = n // 2
    dolgulu = np.pad(sepetler, pad_width=yaricap, mode="edge")
    h, w = gri.shape
    sayaclar = np.empty((SEPET_SAYISI, h, w), dtype=np.int32)

    # Integral goruntu ile O(H * W * 8) tam tamsayi pencere toplami
    for sepet_id in range(SEPET_SAYISI):
        maske = (dolgulu == sepet_id).astype(np.int32)
        sat = np.pad(maske, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
        sayaclar[sepet_id] = sat[n:, n:] - sat[:-n, n:] - sat[n:, :-n] + sat[:-n, :-n]

    # np.argmax ilk en buyuk indeksi dondurdugu icin esitlikte en kucuk ID secilir
    baskin_id = np.argmax(sayaclar, axis=0).astype(np.uint8)
    cikti_goruntu = (baskin_id * SEPET_GENISLIGI).astype(np.uint8)
    return baskin_id, cikti_goruntu


def referans_baskin_parlaklik(gri: np.ndarray, n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Hizlandirmasiz, dogrudan tanimdan yazilmis bagimsiz referans uygulama (kucuk diziler icin)."""
    n = pencere_boyutu_dogrula(n)
    h, w = gri.shape
    r = n // 2
    baskin_id = np.zeros((h, w), dtype=np.uint8)

    for y in range(h):
        for x in range(w):
            sayac = [0] * SEPET_SAYISI
            for dy in range(-r, r + 1):
                yy = min(max(y + dy, 0), h - 1)
                for dx in range(-r, r + 1):
                    xx = min(max(x + dx, 0), w - 1)
                    sepet_id = int(gri[yy, xx]) // SEPET_GENISLIGI
                    sayac[sepet_id] += 1

            en_iyi_id = 0
            en_iyi_sayi = sayac[0]
            for sid in range(1, SEPET_SAYISI):
                if sayac[sid] > en_iyi_sayi:  # yalnizca kesin buyuklukte degistir -> esitlikte kucuk ID kalir
                    en_iyi_sayi = sayac[sid]
                    en_iyi_id = sid
            baskin_id[y, x] = en_iyi_id

    return baskin_id, (baskin_id * SEPET_GENISLIGI).astype(np.uint8)


def kucuk_referans_dogrula(gri: np.ndarray, n: int) -> None:
    """Sentetik sinir/esitlik testi ve giris goruntusunun bir alt yamasi uzerinde bagimsiz dogrulama."""
    # 1. Sentetik esitlik ve sinir degerleri testi
    sentetik = np.array(
        [
            [0, 31, 32, 63, 224],
            [64, 95, 96, 127, 255],
            [128, 159, 160, 191, 223],
            [192, 223, 224, 255, 0],
            [31, 32, 63, 64, 128],
        ],
        dtype=np.uint8,
    )
    for test_n in (1, 3, 5):
        id_hizli, img_hizli = baskin_parlaklik_sepeti(sentetik, test_n)
        id_ref, img_ref = referans_baskin_parlaklik(sentetik, test_n)
        np.testing.assert_array_equal(id_hizli, id_ref)
        np.testing.assert_array_equal(img_hizli, img_ref)

    # 2. Girdi goruntusunun 48x48 sol-ust ve merkez yamasi uzerinde dogrudan karsilastirma
    h, w = gri.shape
    alt_h, alt_w = min(48, h), min(48, w)
    yama = gri[:alt_h, :alt_w]
    id_hizli, img_hizli = baskin_parlaklik_sepeti(yama, n)
    id_ref, img_ref = referans_baskin_parlaklik(yama, n)
    np.testing.assert_array_equal(id_hizli, id_ref)
    np.testing.assert_array_equal(img_hizli, img_ref)


def inceleme_panosu_olustur(
    gri: np.ndarray,
    baskin_id: np.ndarray,
    cikti_img: np.ndarray,
    n: int,
    hedef: Path,
) -> None:
    """Orijinal goruntu, ID*32 cikti, yakinlastirilmis kesit ve sepet dagilim grafigi uretir."""
    girdi_sepet = (gri // SEPET_GENISLIGI).astype(np.uint8)
    girdi_hist = np.bincount(girdi_sepet.ravel(), minlength=SEPET_SAYISI) * 100.0 / gri.size
    cikti_hist = np.bincount(baskin_id.ravel(), minlength=SEPET_SAYISI) * 100.0 / gri.size

    fig, eksenler = plt.subplots(2, 2, figsize=(11, 9.5), dpi=160)

    eksenler[0, 0].imshow(gri, cmap="gray", vmin=0, vmax=255)
    eksenler[0, 0].set_title("Orijinal Gri Görüntü (0–255)")
    eksenler[0, 0].axis("off")

    im = eksenler[0, 1].imshow(cikti_img, cmap="gray", vmin=0, vmax=255)
    eksenler[0, 1].set_title(f"{n}×{n} Baskın Parlaklık Sepeti (ID × 32: 0…224)")
    eksenler[0, 1].axis("off")
    cbar = fig.colorbar(im, ax=eksenler[0, 1], fraction=0.046, pad=0.04)
    cbar.set_ticks([i * 32 for i in range(SEPET_SAYISI)])

    # Orta-sag veya kamera/tripod bolgesinden yakinlastirilmis karsilastirma
    h, w = gri.shape
    y0 = max(0, int(h * 0.15))
    y1 = min(h, y0 + min(180, h))
    x0 = max(0, int(w * 0.28))
    x1 = min(w, x0 + min(180, w))
    kesit_fark = np.abs(gri[y0:y1, x0:x1].astype(np.int16) - cikti_img[y0:y1, x0:x1].astype(np.int16))

    eksenler[1, 0].imshow(kesit_fark, cmap="inferno", vmin=0, vmax=96)
    eksenler[1, 0].set_title(f"Kesit Mutlak Fark |Girdi - Çıktı| (y:{y0}-{y1}, x:{x0}-{x1})")
    eksenler[1, 0].axis("off")

    id_eksen = np.arange(SEPET_SAYISI)
    genislik = 0.38
    eksenler[1, 1].bar(id_eksen - genislik / 2, girdi_hist, width=genislik, label="Girdi piksel sepeti", color="#4A5568")
    eksenler[1, 1].bar(id_eksen + genislik / 2, cikti_hist, width=genislik, label=f"Baskın sepet (n={n})", color="#2B6CB0")
    eksenler[1, 1].set_xticks(id_eksen)
    eksenler[1, 1].set_xticklabels([f"ID {i}\n({i*32})" for i in id_eksen], fontsize=8)
    eksenler[1, 1].set_ylabel("Piksel Oranı (%)")
    eksenler[1, 1].set_title("8 Sepet Dağılımı (Önce vs Sonra)")
    eksenler[1, 1].grid(axis="y", linestyle="--", alpha=0.4)
    eksenler[1, 1].legend()

    fig.suptitle(f"11.1 — {n}×{n} Komşulukta 8 Parlaklık Sepeti Analizi", fontsize=13, fontweight="bold")
    fig.tight_layout()
    hedef.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(hedef, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = arguman_ayristirici(
        "11.1: n x n komsulukta 8 esit parlaklik sepeti baskin haritasi.",
        VARSAYILAN_CIKTI,
    )
    parser.add_argument("-n", "--pencere", type=int, default=5, help="Tek pozitif pencere boyutu (varsayilan: 5)")
    args = parser.parse_args()

    n = pencere_boyutu_dogrula(args.pencere)
    gri, _, girdi_yol = gri_goruntu_yukle(args.girdi)

    kucuk_referans_dogrula(gri, n)

    t0 = time.perf_counter()
    baskin_id, cikti_img = baskin_parlaklik_sepeti(gri, n)
    sure_ms = (time.perf_counter() - t0) * 1000.0

    ham_png = args.cikti / f"parlaklik_sepeti_n{n}.png"
    inceleme_png = args.cikti / "parlaklik_sepeti_inceleme.png"
    png_kaydet(ham_png, cikti_img)
    inceleme_panosu_olustur(gri, baskin_id, cikti_img, n, inceleme_png)

    benzersiz = np.unique(cikti_img).tolist()
    mae = float(np.mean(np.abs(gri.astype(np.float32) - cikti_img.astype(np.float32))))
    sepet_yuzde = np.bincount(baskin_id.ravel(), minlength=SEPET_SAYISI) * 100.0 / gri.size
    print(f"Girdi: {girdi_yol} ({gri.shape[1]}x{gri.shape[0]}, uint8)")
    print(f"Parametre: n={n}, sure={sure_ms:.2f} ms, referans kontrol=BASARILI")
    print(f"Benzersiz cikti degerleri: {benzersiz}")
    print(f"Ortalama mutlak nicemleme farki (MAE): {mae:.2f} gri seviye")
    print("Sepet dagilimi (%):", ", ".join(f"ID{i}:{sepet_yuzde[i]:.2f}%" for i in range(SEPET_SAYISI)))
    print(f"Ciktilar: {ham_png} | {inceleme_png}")


if __name__ == "__main__":
    main()
