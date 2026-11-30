"""Hafta 11 - 11.5: ORB anahtar noktalari ve 256-bit ikili tanimlayicilari."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HAFTA11_DIZIN = Path(__file__).resolve().parents[1]
if str(HAFTA11_DIZIN) not in sys.path:
    sys.path.insert(0, str(HAFTA11_DIZIN))

from ortak import arguman_ayristirici, gri_goruntu_yukle, png_kaydet

VARSAYILAN_CIKTI = Path(__file__).resolve().parent / "cikti"


def orb_cikar(
    gri: np.ndarray,
    nfeatures: int = 500,
    scale_factor: float = 1.2,
    nlevels: int = 8,
) -> tuple[tuple[cv2.KeyPoint, ...], np.ndarray]:
    """OpenCV ORB (Oriented FAST + Rotated BRIEF) ile nokta ve (N, 32) uint8 ikili tanimlayici uretir."""
    if gri.ndim != 2 or gri.dtype != np.uint8:
        raise ValueError(f"2B uint8 gri goruntu bekleniyor, gelen: {gri.shape}, {gri.dtype}")

    orb = cv2.ORB_create(
        nfeatures=nfeatures,
        scaleFactor=scale_factor,
        nlevels=nlevels,
    )
    anahtar_noktalar, tanimlayicilar = orb.detectAndCompute(gri, None)
    if tanimlayicilar is None:
        tanimlayicilar = np.empty((0, 32), dtype=np.uint8)
    else:
        tanimlayicilar = tanimlayicilar.astype(np.uint8, copy=False)
    return tuple(anahtar_noktalar), tanimlayicilar


def anahtar_nokta_gorseli(
    gri: np.ndarray,
    anahtar_noktalar: tuple[cv2.KeyPoint, ...],
    en_iyi_zengin: int = 80,
) -> np.ndarray:
    """Tum ORB merkezlerini ve en guclu noktalarin yonelim/olcek cemberlerini temiz cizer."""
    bgr_taban = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR)
    # Tum noktalarin konumunu kapatmadan gostermek icin kucuk isaretciler
    cizim = cv2.drawKeypoints(
        bgr_taban,
        list(anahtar_noktalar),
        None,
        color=(50, 220, 90),
        flags=cv2.DRAW_MATCHES_FLAGS_DEFAULT,
    )
    # En guclu alt kume icin yon ve yari-olcekli cember ciz (goruntuyu kapatmadan okunur)
    sirali = sorted(anahtar_noktalar, key=lambda kp: -kp.response)[:en_iyi_zengin]
    for kp in sirali:
        x, y = int(round(kp.pt[0])), int(round(kp.pt[1]))
        yari_cap = max(4, int(round(kp.size * 0.25)))
        aci_rad = np.deg2rad(kp.angle)
        u_x = int(round(x + yari_cap * np.cos(aci_rad)))
        u_y = int(round(y + yari_cap * np.sin(aci_rad)))
        cv2.circle(cizim, (x, y), yari_cap, (0, 210, 255), thickness=1, lineType=cv2.LINE_AA)
        cv2.line(cizim, (x, y), (u_x, u_y), (0, 140, 255), thickness=1, lineType=cv2.LINE_AA)
    return cizim


def inceleme_panosu_olustur(
    gri: np.ndarray,
    anahtar_noktalar: tuple[cv2.KeyPoint, ...],
    tanimlayicilar: np.ndarray,
    zengin_bgr: np.ndarray,
    hedef: Path,
) -> None:
    """ORB anahtar noktalari, 256-bit ikili matris, piramit oktavi ve aci dagilimini cizer."""
    zengin_rgb = cv2.cvtColor(zengin_bgr, cv2.COLOR_BGR2RGB)
    fig, eksenler = plt.subplots(2, 2, figsize=(12, 9.5), dpi=160)

    eksenler[0, 0].imshow(zengin_rgb)
    eksenler[0, 0].set_title(f"ORB Anahtar Noktalar (N={len(anahtar_noktalar)}, en güçlü 80 yön/ölçek)")
    eksenler[0, 0].axis("off")

    if len(tanimlayicilar) > 0:
        sirali_idx = np.argsort([-kp.response for kp in anahtar_noktalar])[:40]
        bit_matrisi = np.unpackbits(tanimlayicilar[sirali_idx], axis=1)
        bir_orani = float(np.mean(np.unpackbits(tanimlayicilar, axis=1))) * 100.0

        eksenler[0, 1].imshow(bit_matrisi, aspect="auto", cmap="binary", interpolation="nearest")
        eksenler[0, 1].set_title(f"En Güçlü {len(sirali_idx)} Noktanın 256-Bit rBRIEF Matrisi (1-bit: %{bir_orani:.1f})")
        eksenler[0, 1].set_xlabel("Bit İndeksi (0–255)")
        eksenler[0, 1].set_ylabel("Anahtar Nokta Sırası")

        oktavlar = np.array([kp.octave for kp in anahtar_noktalar], dtype=np.int32)
        maks_oktav = max(7, int(oktavlar.max()))
        oktav_sayim = np.bincount(oktavlar, minlength=maks_oktav + 1)
        eksenler[1, 0].bar(np.arange(len(oktav_sayim)), oktav_sayim, color="#2F855A")
        eksenler[1, 0].set_xlabel("Piramit Katmanı (Oktav)")
        eksenler[1, 0].set_ylabel("Nokta Sayısı")
        eksenler[1, 0].set_title("ORB Piramit Katmanı Dağılımı")
        eksenler[1, 0].grid(axis="y", linestyle="--", alpha=0.4)

        acilar = np.array([kp.angle for kp in anahtar_noktalar], dtype=np.float32)
        eksenler[1, 1].hist(acilar, bins=18, range=(0, 360), color="#319795", edgecolor="white")
        eksenler[1, 1].set_xlabel("Yönelim Açısı (°)")
        eksenler[1, 1].set_ylabel("Nokta Sayısı")
        eksenler[1, 1].set_title("oFAST Yönelim Açısı Dağılımı (0–360°)")
        eksenler[1, 1].grid(axis="y", linestyle="--", alpha=0.4)
    else:
        for eksen in (eksenler[0, 1], eksenler[1, 0], eksenler[1, 1]):
            eksen.text(0.5, 0.5, "Anahtar nokta bulunamadı", ha="center", va="center")
            eksen.axis("off")

    fig.suptitle("11.5 — ORB Anahtar Noktaları ve 256-Bit İkili Tanımlayıcı Analizi", fontsize=13, fontweight="bold")
    fig.tight_layout()
    hedef.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(hedef, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = arguman_ayristirici(
        "11.5: ORB anahtar noktalari ve 256-bit ikili tanimlayicilari.",
        VARSAYILAN_CIKTI,
    )
    parser.add_argument("--nfeatures", type=int, default=500, help="Hedef en fazla anahtar nokta (varsayilan: 500)")
    args = parser.parse_args()

    gri, _, girdi_yol = gri_goruntu_yukle(args.girdi)
    t0 = time.perf_counter()
    kps, desc = orb_cikar(gri, nfeatures=args.nfeatures)
    sure_ms = (time.perf_counter() - t0) * 1000.0

    zengin_bgr = anahtar_nokta_gorseli(gri, kps)
    args.cikti.mkdir(parents=True, exist_ok=True)
    nokta_png = args.cikti / "orb_anahtar_noktalar.png"
    inceleme_png = args.cikti / "orb_tanimlayici_inceleme.png"
    desc_npy = args.cikti / "orb_tanimlayicilar.npy"

    png_kaydet(nokta_png, zengin_bgr)
    inceleme_panosu_olustur(gri, kps, desc, zengin_bgr, inceleme_png)
    np.save(desc_npy, desc)

    print(f"Girdi: {girdi_yol} ({gri.shape[1]}x{gri.shape[0]}, uint8)")
    print(f"ORB sure={sure_ms:.2f} ms | Anahtar nokta={len(kps)} | Tanimlayici={desc.shape} ({desc.dtype})")
    if len(desc) > 0:
        bir_orani = float(np.mean(np.unpackbits(desc, axis=1))) * 100.0
        oktavlar = [kp.octave for kp in kps]
        print(f"1-bit yogunlugu: %{bir_orani:.2f} | Oktav araligi: {min(oktavlar)}..{max(oktavlar)}")
        print(f"Bellek ayak izi: {desc.nbytes / 1024.0:.2f} KiB ({desc.shape[1]} bayt = 256 bit/nokta)")
    print(f"Ciktilar: {nokta_png} | {inceleme_png} | {desc_npy}")


if __name__ == "__main__":
    main()
