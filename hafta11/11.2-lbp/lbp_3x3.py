"""Hafta 11 - 11.2: 3x3 Yerel Ikili Oruntu (LBP) kod resmi ve analizi."""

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

VARSAYILAN_CIKTI = Path(__file__).resolve().parent / "cikti"

# Saat yonunde sol-ust (-1,-1) baslangicli 8 komsuluk: (dy, dx, bit_agirligi)
LBP_KOMSULAR: tuple[tuple[int, int, int], ...] = (
    (-1, -1, 1),
    (-1, 0, 2),
    (-1, 1, 4),
    (0, 1, 8),
    (1, 1, 16),
    (1, 0, 32),
    (1, -1, 64),
    (0, -1, 128),
)


def lbp_3x3_hesapla(gri: np.ndarray) -> np.ndarray:
    """3x3 komsulukta saat yonunde 8-bit LBP kod resmi (0..255, uint8) uretir.

    Kenar piksellerinde en yakin kenar degeri kopyalanir (edge replication),
    boylece cikti girdiyle ayni (H, W) boyutunda kalir.
    """
    if gri.ndim != 2:
        raise ValueError(f"2B gri goruntu bekleniyor, gelen boyut: {gri.shape}")
    if gri.dtype != np.uint8:
        raise ValueError(f"uint8 goruntu bekleniyor, gelen dtype: {gri.dtype}")

    h, w = gri.shape
    dolgulu = np.pad(gri, pad_width=1, mode="edge")
    merkez = dolgulu[1 : h + 1, 1 : w + 1]
    kod = np.zeros((h, w), dtype=np.uint8)

    for dy, dx, agirlik in LBP_KOMSULAR:
        komsu = dolgulu[1 + dy : h + 1 + dy, 1 + dx : w + 1 + dx]
        kod |= ((komsu >= merkez).astype(np.uint8) * np.uint8(agirlik))

    return kod


def dairesel_gecis_sayisi(kod_degeri: int) -> int:
    """8-bit LBP kodundaki dairesel 0<->1 bit gecisi (uniformluk olcutu U) sayisini dondurur."""
    gecis = 0
    for b in range(8):
        bit_simdiki = (kod_degeri >> b) & 1
        bit_sonraki = (kod_degeri >> ((b + 1) % 8)) & 1
        if bit_simdiki != bit_sonraki:
            gecis += 1
    return gecis


UNIFORM_MASKE = np.array([dairesel_gecis_sayisi(v) <= 2 for v in range(256)], dtype=bool)


def inceleme_panosu_olustur(gri: np.ndarray, lbp: np.ndarray, hedef: Path) -> float:
    """Orijinal goruntu, 3x3 LBP kod resmi, yakin doku kesiti ve 256-bin histogrami cizer."""
    hist = np.bincount(lbp.ravel(), minlength=256)
    hist_yuzde = hist * 100.0 / lbp.size
    uniform_oran = float(np.sum(hist[UNIFORM_MASKE]) * 100.0 / lbp.size)

    h, w = gri.shape
    y0 = max(0, int(h * 0.45))
    y1 = min(h, y0 + min(140, h))
    x0 = max(0, int(w * 0.48))
    x1 = min(w, x0 + min(140, w))

    fig, eksenler = plt.subplots(2, 2, figsize=(11.5, 9.5), dpi=160)

    eksenler[0, 0].imshow(gri, cmap="gray", vmin=0, vmax=255)
    eksenler[0, 0].set_title("Orijinal Gri Görüntü")
    eksenler[0, 0].axis("off")

    eksenler[0, 1].imshow(lbp, cmap="gray", vmin=0, vmax=255)
    eksenler[0, 1].set_title("3×3 LBP Kod Resmi (0–255)")
    eksenler[0, 1].axis("off")

    eksenler[1, 0].imshow(lbp[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255)
    eksenler[1, 0].set_title(f"Yakın Doku Kesiti LBP (y:{y0}-{y1}, x:{x0}-{x1})")
    eksenler[1, 0].axis("off")

    x_kod = np.arange(256)
    renkler = np.where(UNIFORM_MASKE, "#2B6CB0", "#CBD5E0")
    eksenler[1, 1].bar(x_kod, hist_yuzde, width=1.0, color=renkler)
    eksenler[1, 1].set_xlim(-1, 256)
    eksenler[1, 1].set_xlabel("LBP Kodu (0–255)")
    eksenler[1, 1].set_ylabel("Piksel Oranı (%)")
    eksenler[1, 1].set_title(f"256-Sepet LBP Histogramı (Uniform U≤2 oranı: %{uniform_oran:.2f})")
    eksenler[1, 1].grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("11.2 — 3×3 Yerel İkili Örüntü (LBP) Kod Analizi", fontsize=13, fontweight="bold")
    fig.tight_layout()
    hedef.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(hedef, bbox_inches="tight")
    plt.close(fig)
    return uniform_oran


def main() -> None:
    parser = arguman_ayristirici("11.2: 3x3 LBP kod resmi ve histogram incelemesi.", VARSAYILAN_CIKTI)
    args = parser.parse_args()

    gri, _, girdi_yol = gri_goruntu_yukle(args.girdi)
    t0 = time.perf_counter()
    lbp = lbp_3x3_hesapla(gri)
    sure_ms = (time.perf_counter() - t0) * 1000.0

    kod_png = args.cikti / "lbp_kod_3x3.png"
    inceleme_png = args.cikti / "lbp_inceleme.png"
    png_kaydet(kod_png, lbp)
    uniform_oran = inceleme_panosu_olustur(gri, lbp, inceleme_png)

    hist = np.bincount(lbp.ravel(), minlength=256)
    en_sik_kodlar = np.argsort(hist)[::-1][:5].tolist()
    print(f"Girdi: {girdi_yol} ({gri.shape[1]}x{gri.shape[0]}, uint8)")
    print(f"3x3 LBP sure={sure_ms:.2f} ms, benzersiz kod sayisi={int(np.count_nonzero(hist))}/256")
    print(f"Uniform oruntu (U<=2) orani: %{uniform_oran:.2f}")
    print(f"En sik 5 LBP kodu: {en_sik_kodlar} (sayimlar: {[int(hist[k]) for k in en_sik_kodlar]})")
    print(f"Ciktilar: {kod_png} | {inceleme_png}")


if __name__ == "__main__":
    main()
