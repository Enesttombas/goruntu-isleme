"""Hafta 11 ortak girdi yukleme, dogrulama ve gorsellestirme yardimcilari."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")

import cv2
import numpy as np

HAFTA11_DIZIN = Path(__file__).resolve().parent
DEPO_DIZIN = HAFTA11_DIZIN.parent
VARSAYILAN_GIRDI = DEPO_DIZIN / "hafta4" / "girdi" / "kamera.png"


def girdi_coz(girdi_yolu: str | Path | None = None) -> Path:
    """Kullanici girdisini veya varsayilan kamera.png yolunu dondurur."""
    if girdi_yolu is None:
        if not VARSAYILAN_GIRDI.is_file():
            raise FileNotFoundError(
                f"Varsayilan girdi bulunamadi: {VARSAYILAN_GIRDI}. --girdi ile bir goruntu verin."
            )
        return VARSAYILAN_GIRDI

    yol = Path(girdi_yolu).expanduser()
    if not yol.is_file():
        raise FileNotFoundError(f"Girdi goruntusu bulunamadi: {yol}")
    return yol.resolve()


def uint8_yap(dizi: np.ndarray) -> np.ndarray:
    """Farkli bit derinliklerindeki goruntu dizisini 8-bit uint8 araligina cevirir."""
    if dizi.dtype == np.uint8:
        return dizi
    if dizi.dtype == np.uint16:
        return (dizi >> 8).astype(np.uint8)
    if np.issubdtype(dizi.dtype, np.floating):
        en_buyuk = float(np.max(dizi)) if dizi.size else 0.0
        olcek = 255.0 if en_buyuk <= 1.0 else 1.0
        return np.rint(np.clip(dizi * olcek, 0.0, 255.0)).astype(np.uint8)
    return np.clip(dizi, 0, 255).astype(np.uint8)


def gri_goruntu_yukle(girdi_yolu: str | Path | None = None) -> tuple[np.ndarray, np.ndarray | None, Path]:
    """Goruntuyu diskten okur; (gri_uint8, bgr_uint8_veya_None, cozulmus_yol) dondurur."""
    yol = girdi_coz(girdi_yolu)
    # Dosya yolunu Python ile açmak Windows'ta Türkçe karakterleri korur.
    veri = yol.read_bytes()
    ham = cv2.imdecode(np.frombuffer(veri, dtype=np.uint8), cv2.IMREAD_UNCHANGED) if veri else None
    if ham is None or ham.size == 0:
        raise ValueError(f"Goruntu okunamadi veya bos: {yol}")

    ham_u8 = uint8_yap(ham)
    if ham_u8.ndim == 2:
        return ham_u8, None, yol
    if ham_u8.ndim == 3 and ham_u8.shape[2] == 3:
        gri = cv2.cvtColor(ham_u8, cv2.COLOR_BGR2GRAY)
        return gri, ham_u8, yol
    if ham_u8.ndim == 3 and ham_u8.shape[2] == 4:
        bgr = ham_u8[:, :, :3]
        gri = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return gri, bgr, yol
    if ham_u8.ndim == 3 and ham_u8.shape[2] == 1:
        return ham_u8[:, :, 0], None, yol
    raise ValueError(f"Desteklenmeyen goruntu bicimi: shape={ham.shape}, dtype={ham.dtype}")


def png_kaydet(hedef: Path, goruntu: np.ndarray) -> Path:
    """PNG dosyasini guvenli bicimde diske yazar ve dogrular."""
    hedef.parent.mkdir(parents=True, exist_ok=True)
    basarili, png = cv2.imencode(".png", goruntu)
    if not basarili:
        raise IOError(f"PNG yazilamadi: {hedef}")
    hedef.write_bytes(png.tobytes())
    return hedef


def arguman_ayristirici(aciklama: str, varsayilan_cikti: Path) -> argparse.ArgumentParser:
    """Tum Hafta 11 betikleri icin ortak komut satiri ayristiricisi."""
    parser = argparse.ArgumentParser(description=aciklama)
    parser.add_argument(
        "--girdi",
        "--image",
        dest="girdi",
        type=Path,
        default=None,
        help="Girdi goruntu dosyasi (varsayilan: hafta4/girdi/kamera.png)",
    )
    parser.add_argument(
        "--cikti",
        "--output-dir",
        dest="cikti",
        type=Path,
        default=varsayilan_cikti,
        help=f"Cikti klasoru (varsayilan: {varsayilan_cikti})",
    )
    return parser
