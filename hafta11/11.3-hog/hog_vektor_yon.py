"""Hafta 11 - 11.3: HOG (Yonelimli Gradyan Histogramlari) vektoru ve yon gorsellestirmesi."""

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


def hog_hesapla(
    gri: np.ndarray,
    hucre_boyutu: int = 8,
    blok_hucre: int = 2,
    sepet_sayisi: int = 9,
    l2_hys_kirpma: float = 0.2,
) -> dict[str, np.ndarray | tuple[int, ...]]:
    """Dalal & Triggs (2005) tarzinda HOG oznitelik vektoru ve hucre histogramlarini hesaplar.

    Adimlar:
    1. Merkez fark gradyani ([-1, 0, 1], kenar kopyalamali)
    2. Isaretsiz yon [0, 180) derece uzerinden iki komsu yon sepetine dogrusal oy
    3. hucre_boyutu x hucre_boyutu hucre histogramlari
    4. blok_hucre x blok_hucre (varsayilan 2x2) ortusen bloklarda L2-Hys normalizasyonu
    """
    if gri.ndim != 2:
        raise ValueError(f"2B gri goruntu bekleniyor, gelen boyut: {gri.shape}")
    if hucre_boyutu < 2 or blok_hucre < 1 or sepet_sayisi < 2:
        raise ValueError("Gecersiz HOG parametresi.")

    h_ham, w_ham = gri.shape
    pad_alt = (hucre_boyutu - (h_ham % hucre_boyutu)) % hucre_boyutu
    pad_sag = (hucre_boyutu - (w_ham % hucre_boyutu)) % hucre_boyutu
    if pad_alt or pad_sag:
        calisma = np.pad(gri, ((0, pad_alt), (0, pad_sag)), mode="edge")
    else:
        calisma = gri

    h, w = calisma.shape
    if h < hucre_boyutu * blok_hucre or w < hucre_boyutu * blok_hucre:
        raise ValueError(
            f"Goruntu en az bir HOG blogu ({hucre_boyutu * blok_hucre}px) icermelidir: {calisma.shape}"
        )

    f_img = calisma.astype(np.float32)
    dolgulu = np.pad(f_img, pad_width=1, mode="edge")
    gx = dolgulu[1 : h + 1, 2 : w + 2] - dolgulu[1 : h + 1, 0:w]
    gy = dolgulu[2 : h + 2, 1 : w + 1] - dolgulu[0:h, 1 : w + 1]

    genlik = np.hypot(gx, gy)
    aci = np.rad2deg(np.arctan2(gy, gx)) % 180.0  # Isaretsiz [0, 180)

    sepet_gen = 180.0 / sepet_sayisi
    konum = aci / sepet_gen - 0.5
    b0 = np.floor(konum).astype(np.int32) % sepet_sayisi
    b1 = (b0 + 1) % sepet_sayisi
    oran = konum - np.floor(konum)
    w0 = genlik * (1.0 - oran)
    w1 = genlik * oran

    nh = h // hucre_boyutu
    nw = w // hucre_boyutu
    hucre_hist = np.zeros((nh, nw, sepet_sayisi), dtype=np.float32)

    b0_hucre = b0.reshape(nh, hucre_boyutu, nw, hucre_boyutu).transpose(0, 2, 1, 3).reshape(nh, nw, -1)
    b1_hucre = b1.reshape(nh, hucre_boyutu, nw, hucre_boyutu).transpose(0, 2, 1, 3).reshape(nh, nw, -1)
    w0_hucre = w0.reshape(nh, hucre_boyutu, nw, hucre_boyutu).transpose(0, 2, 1, 3).reshape(nh, nw, -1)
    w1_hucre = w1.reshape(nh, hucre_boyutu, nw, hucre_boyutu).transpose(0, 2, 1, 3).reshape(nh, nw, -1)

    for s in range(sepet_sayisi):
        hucre_hist[:, :, s] = (
            np.sum(np.where(b0_hucre == s, w0_hucre, 0.0), axis=2)
            + np.sum(np.where(b1_hucre == s, w1_hucre, 0.0), axis=2)
        )

    # 2x2 hucre bloklari (adim=1 hucre) -> L2-Hys normalizasyonu
    bh = nh - blok_hucre + 1
    bw = nw - blok_hucre + 1
    eps = 1e-5
    bloklar = np.lib.stride_tricks.sliding_window_view(hucre_hist, (blok_hucre, blok_hucre), axis=(0, 1))
    # sliding_window_view shape: (bh, bw, sepet_sayisi, blok_hucre, blok_hucre)
    blok_vek = bloklar.transpose(0, 1, 3, 4, 2).reshape(bh, bw, -1).astype(np.float32)

    norm1 = np.sqrt(np.sum(blok_vek ** 2, axis=-1, keepdims=True) + eps ** 2)
    blok_norm = np.minimum(blok_vek / norm1, l2_hys_kirpma)
    norm2 = np.sqrt(np.sum(blok_norm ** 2, axis=-1, keepdims=True) + eps ** 2)
    blok_l2hys = blok_norm / norm2

    vektor = blok_l2hys.ravel().astype(np.float32)
    return {
        "vektor": vektor,
        "hucre_hist": hucre_hist,
        "blok_l2hys": blok_l2hys,
        "genlik": genlik,
        "aci": aci,
        "calisma_boyut": (h, w),
        "hucre_izgara": (nh, nw),
        "blok_izgara": (bh, bw),
    }


def hog_yon_gorseli_uret(
    hucre_hist: np.ndarray,
    hucre_boyutu: int = 8,
    olcek: int = 2,
) -> np.ndarray:
    """Her HOG hucresindeki 9 yon sepetini kenar dogrultusunda cizgi yildizi olarak cizer."""
    nh, nw, sepet_sayisi = hucre_hist.shape
    cizim_hucre = hucre_boyutu * olcek
    tuval = np.zeros((nh * cizim_hucre, nw * cizim_hucre), dtype=np.float32)

    # Gradyan acisina +90 derece ekleyerek gorunen kenar dogrultusunda cizim yap
    sepet_gen = np.pi / sepet_sayisi
    yari_uzunluk = cizim_hucre * 0.45
    # Global %99.0 yuzdelik olceklemesi ve gamma 0.85 ile zayif kenarlari okunur kil
    tepe = float(np.percentile(hucre_hist, 99.0)) if hucre_hist.size else 1.0
    tepe = max(tepe, 1e-6)

    for cy in range(nh):
        yc = cy * cizim_hucre + cizim_hucre / 2.0
        for cx in range(nw):
            xc = cx * cizim_hucre + cizim_hucre / 2.0
            for s in range(sepet_sayisi):
                guc = float(hucre_hist[cy, cx, s]) / tepe
                if guc <= 0.02:
                    continue
                grad_aci = (s + 0.5) * sepet_gen
                kenar_aci = grad_aci + np.pi / 2.0
                dx = np.cos(kenar_aci) * yari_uzunluk
                dy = np.sin(kenar_aci) * yari_uzunluk
                p1 = (int(round(xc - dx)), int(round(yc - dy)))
                p2 = (int(round(xc + dx)), int(round(yc + dy)))
                parlaklik = float(min(1.0, guc)) ** 0.85
                cv2.line(tuval, p1, p2, color=parlaklik, thickness=1, lineType=cv2.LINE_AA)

    return np.rint(np.clip(tuval * 255.0, 0.0, 255.0)).astype(np.uint8)


def inceleme_panosu_olustur(
    gri: np.ndarray,
    sonuc: dict[str, np.ndarray | tuple[int, ...]],
    yon_gorseli: np.ndarray,
    hedef: Path,
    hucre_boyutu: int = 8,
) -> None:
    """Orijinal, gradyan genligi, HOG yon yildizlari ve kesit + sepet ozeti panosu uretir."""
    genlik = sonuc["genlik"]
    hucre_hist = sonuc["hucre_hist"]
    vektor = sonuc["vektor"]
    nh, nw, sepet_sayisi = hucre_hist.shape
    bh, bw = sonuc["blok_izgara"]

    h, w = yon_gorseli.shape
    # Yakinlastirilmis ROI: kameramanin basi ve kamera govdesi civari
    y0 = int(h * 0.14)
    y1 = min(h, y0 + int(h * 0.36))
    x0 = int(w * 0.28)
    x1 = min(w, x0 + int(w * 0.36))

    fig, eksenler = plt.subplots(2, 2, figsize=(11.5, 9.8), dpi=160)

    eksenler[0, 0].imshow(gri, cmap="gray", vmin=0, vmax=255)
    eksenler[0, 0].set_title(f"Orijinal Gri Görüntü ({gri.shape[1]}×{gri.shape[0]})")
    eksenler[0, 0].axis("off")

    eksenler[0, 1].imshow(np.log1p(genlik), cmap="magma")
    eksenler[0, 1].set_title("Merkez Fark Gradyan Genliği log(1 + |G|)")
    eksenler[0, 1].axis("off")

    eksenler[1, 0].imshow(yon_gorseli, cmap="gray", vmin=0, vmax=255)
    eksenler[1, 0].set_title(
        f"HOG Yön Haritası ({nh}×{nw} hücre, {hucre_boyutu}×{hucre_boyutu} px, 9 sepet)"
    )
    eksenler[1, 0].axis("off")

    # Sag alt: yakinlastirilmis HOG yonleri + vektor bilgisi veya global sepet profili
    eksenler[1, 1].imshow(yon_gorseli[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255)
    eksenler[1, 1].set_title(
        f"Yakınlaştırılmış HOG Hücreleri | Vektör: {vektor.size:,} B ({bh}×{bw} blok)"
    )
    eksenler[1, 1].axis("off")

    kuresel_sepet = np.sum(hucre_hist, axis=(0, 1))
    kuresel_oran = kuresel_sepet * 100.0 / max(1e-6, float(np.sum(kuresel_sepet)))
    baskin_bin = int(np.argmax(kuresel_oran))
    eksen_bilgi = (
        f"En baskın gradyan açı aralığı: {baskin_bin * 20}–{(baskin_bin + 1) * 20}° "
        f"(%{kuresel_oran[baskin_bin]:.1f}) | Vektör ort={float(np.mean(vektor)):.4f}, std={float(np.std(vektor)):.4f}"
    )
    fig.suptitle("11.3 — HOG Öznitelik Vektörü ve Yön Görselleştirmesi", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.01, eksen_bilgi, ha="center", fontsize=9.5, color="#2D3748")
    fig.tight_layout(rect=(0, 0.03, 1, 0.96))
    hedef.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(hedef, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = arguman_ayristirici(
        "11.3: HOG oznitelik vektoru ve yon gorsellestirmesi.",
        VARSAYILAN_CIKTI,
    )
    parser.add_argument("--hucre", type=int, default=8, help="Hucre kenar piksel boyutu (varsayilan: 8)")
    args = parser.parse_args()

    gri, _, girdi_yol = gri_goruntu_yukle(args.girdi)
    t0 = time.perf_counter()
    sonuc = hog_hesapla(gri, hucre_boyutu=args.hucre)
    sure_ms = (time.perf_counter() - t0) * 1000.0

    vektor = sonuc["vektor"]
    hucre_hist = sonuc["hucre_hist"]
    yon_gorseli = hog_yon_gorseli_uret(hucre_hist, hucre_boyutu=args.hucre, olcek=2)

    args.cikti.mkdir(parents=True, exist_ok=True)
    yon_png = args.cikti / "hog_yon_haritasi.png"
    inceleme_png = args.cikti / "hog_inceleme.png"
    vektor_npy = args.cikti / "hog_vektor.npy"

    png_kaydet(yon_png, yon_gorseli)
    inceleme_panosu_olustur(gri, sonuc, yon_gorseli, inceleme_png, hucre_boyutu=args.hucre)
    np.save(vektor_npy, vektor)

    kuresel = np.sum(hucre_hist, axis=(0, 1))
    kuresel_oran = kuresel * 100.0 / max(1e-6, float(np.sum(kuresel)))
    print(f"Girdi: {girdi_yol} ({gri.shape[1]}x{gri.shape[0]}, uint8)")
    print(
        f"HOG sure={sure_ms:.2f} ms | Hucre izgarasi={sonuc['hucre_izgara']} | "
        f"Blok izgarasi={sonuc['blok_izgara']} | Vektor boyutu={vektor.size} ({vektor.dtype})"
    )
    print(
        f"Vektor istatistikleri: min={float(vektor.min()):.4f}, max={float(vektor.max()):.4f}, "
        f"ort={float(vektor.mean()):.4f}, L2_norm={float(np.linalg.norm(vektor)):.2f}"
    )
    print(
        "9 yon sepeti toplami (%):",
        ", ".join(f"{i*20}-{(i+1)*20}deg:{kuresel_oran[i]:.1f}%" for i in range(9)),
    )
    print(f"Ciktilar: {yon_png} | {inceleme_png} | {vektor_npy}")


if __name__ == "__main__":
    main()
