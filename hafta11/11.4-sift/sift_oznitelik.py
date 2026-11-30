"""Hafta 11 - 11.4: SIFT anahtar noktalari ve 128-boyutlu tanimlayicilari."""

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


def sift_cikar(
    gri: np.ndarray,
    nfeatures: int = 0,
    contrast_threshold: float = 0.04,
    edge_threshold: float = 10.0,
) -> tuple[tuple[cv2.KeyPoint, ...], np.ndarray]:
    """OpenCV SIFT ile anahtar noktalari ve (N, 128) float32 tanimlayicilari cikarir."""
    if gri.ndim != 2 or gri.dtype != np.uint8:
        raise ValueError(f"2B uint8 gri goruntu bekleniyor, gelen: {gri.shape}, {gri.dtype}")

    sift = cv2.SIFT_create(
        nfeatures=nfeatures,
        contrastThreshold=contrast_threshold,
        edgeThreshold=edge_threshold,
    )
    anahtar_noktalar, tanimlayicilar = sift.detectAndCompute(gri, None)
    if tanimlayicilar is None:
        tanimlayicilar = np.empty((0, 128), dtype=np.float32)
    else:
        tanimlayicilar = tanimlayicilar.astype(np.float32, copy=False)
    return tuple(anahtar_noktalar), tanimlayicilar


def anahtar_nokta_gorseli(gri: np.ndarray, anahtar_noktalar: tuple[cv2.KeyPoint, ...]) -> np.ndarray:
    """Olcek yaricapi ve baskin yonu gosteren zengin anahtar nokta goruntusu uretir."""
    bgr_taban = cv2.cvtColor(gri, cv2.COLOR_GRAY2BGR)
    return cv2.drawKeypoints(
        bgr_taban,
        list(anahtar_noktalar),
        None,
        color=(0, 200, 255),
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )


def inceleme_panosu_olustur(
    gri: np.ndarray,
    anahtar_noktalar: tuple[cv2.KeyPoint, ...],
    tanimlayicilar: np.ndarray,
    zengin_bgr: np.ndarray,
    hedef: Path,
) -> None:
    """Anahtar nokta haritasi, tanimlayici isi haritasi, olcek ve yon dagilimini cizer."""
    zengin_rgb = cv2.cvtColor(zengin_bgr, cv2.COLOR_BGR2RGB)
    fig, eksenler = plt.subplots(2, 2, figsize=(12, 9.5), dpi=160)

    eksenler[0, 0].imshow(zengin_rgb)
    eksenler[0, 0].set_title(f"SIFT Zengin Anahtar Noktalar (N={len(anahtar_noktalar)})")
    eksenler[0, 0].axis("off")

    if len(tanimlayicilar) > 0:
        sirali_idx = np.argsort([-kp.response for kp in anahtar_noktalar])[:40]
        alt_mat = tanimlayicilar[sirali_idx]
        im = eksenler[0, 1].imshow(alt_mat, aspect="auto", cmap="viridis")
        eksenler[0, 1].set_title(f"En Güçlü {len(sirali_idx)} Noktanın 128-B Tanımlayıcısı")
        eksenler[0, 1].set_xlabel("Tanımlayıcı Boyutu (0–127)")
        eksenler[0, 1].set_ylabel("Anahtar Nokta Sırası")
        fig.colorbar(im, ax=eksenler[0, 1], fraction=0.046, pad=0.04)

        olcekler = np.array([kp.size for kp in anahtar_noktalar], dtype=np.float32)
        eksenler[1, 0].hist(olcekler, bins=25, color="#2B6CB0", edgecolor="white")
        eksenler[1, 0].set_xlabel("Anahtar Nokta Ölçek Çapı (px)")
        eksenler[1, 0].set_ylabel("Nokta Sayısı")
        eksenler[1, 0].set_title(f"Ölçek Dağılımı (ort={olcekler.mean():.2f}, medyan={np.median(olcekler):.2f})")
        eksenler[1, 0].grid(axis="y", linestyle="--", alpha=0.4)

        acilar = np.array([kp.angle for kp in anahtar_noktalar], dtype=np.float32)
        eksenler[1, 1].hist(acilar, bins=18, range=(0, 360), color="#DD6B20", edgecolor="white")
        eksenler[1, 1].set_xlabel("Baskın Yönelim Açısı (°)")
        eksenler[1, 1].set_ylabel("Nokta Sayısı")
        eksenler[1, 1].set_title("Baskın Yönelim Dağılımı (0–360°)")
        eksenler[1, 1].grid(axis="y", linestyle="--", alpha=0.4)
    else:
        for eksen in (eksenler[0, 1], eksenler[1, 0], eksenler[1, 1]):
            eksen.text(0.5, 0.5, "Anahtar nokta bulunamadı", ha="center", va="center")
            eksen.axis("off")

    fig.suptitle("11.4 — SIFT Anahtar Noktaları ve 128-Boyutlu Tanımlayıcı Analizi", fontsize=13, fontweight="bold")
    fig.tight_layout()
    hedef.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(hedef, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = arguman_ayristirici(
        "11.4: SIFT anahtar noktalari ve 128-B tanimlayicilari.",
        VARSAYILAN_CIKTI,
    )
    parser.add_argument("--nfeatures", type=int, default=0, help="En fazla anahtar nokta (0 = sinirsiz)")
    args = parser.parse_args()

    gri, _, girdi_yol = gri_goruntu_yukle(args.girdi)
    t0 = time.perf_counter()
    kps, desc = sift_cikar(gri, nfeatures=args.nfeatures)
    sure_ms = (time.perf_counter() - t0) * 1000.0

    zengin_bgr = anahtar_nokta_gorseli(gri, kps)
    args.cikti.mkdir(parents=True, exist_ok=True)
    nokta_png = args.cikti / "sift_anahtar_noktalar.png"
    inceleme_png = args.cikti / "sift_tanimlayici_inceleme.png"
    desc_npy = args.cikti / "sift_tanimlayicilar.npy"

    png_kaydet(nokta_png, zengin_bgr)
    inceleme_panosu_olustur(gri, kps, desc, zengin_bgr, inceleme_png)
    np.save(desc_npy, desc)

    print(f"Girdi: {girdi_yol} ({gri.shape[1]}x{gri.shape[0]}, uint8)")
    print(f"SIFT sure={sure_ms:.2f} ms | Anahtar nokta={len(kps)} | Tanimlayici={desc.shape} ({desc.dtype})")
    if len(desc) > 0:
        normlar = np.linalg.norm(desc, axis=1)
        olcekler = np.array([kp.size for kp in kps], dtype=np.float32)
        print(
            f"L2 norm ort={float(normlar.mean()):.2f} | Olcek min={float(olcekler.min()):.2f}, "
            f"medyan={float(np.median(olcekler)):.2f}, max={float(olcekler.max()):.2f}"
        )
        print(f"Bellek ayak izi: {desc.nbytes / 1024.0:.1f} KiB ({desc.shape[1] * desc.itemsize} bayt/nokta)")
    print(f"Ciktilar: {nokta_png} | {inceleme_png} | {desc_npy}")


if __name__ == "__main__":
    main()
