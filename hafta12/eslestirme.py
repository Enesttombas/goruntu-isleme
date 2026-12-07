from pathlib import Path

import cv2
import numpy as np


YONTEMLER = {
    "TM_SQDIFF": cv2.TM_SQDIFF,
    "TM_SQDIFF_NORMED": cv2.TM_SQDIFF_NORMED,
    "TM_CCORR": cv2.TM_CCORR,
    "TM_CCORR_NORMED": cv2.TM_CCORR_NORMED,
    "TM_CCOEFF": cv2.TM_CCOEFF,
    "TM_CCOEFF_NORMED": cv2.TM_CCOEFF_NORMED,
}


def resmi_oku(yol: Path, renk=cv2.IMREAD_GRAYSCALE):
    if not yol.is_file():
        raise FileNotFoundError(f"Girdi bulunamadı: {yol}")
    veri = yol.read_bytes()
    goruntu = cv2.imdecode(np.frombuffer(veri, dtype=np.uint8), renk) if veri else None
    if goruntu is None:
        raise ValueError(f"Görüntü okunamadı: {yol}")
    return goruntu


def png_kaydet(yol: Path, goruntu):
    yol.parent.mkdir(parents=True, exist_ok=True)
    oldu, veri = cv2.imencode(".png", goruntu)
    if not oldu:
        raise OSError(f"PNG yazılamadı: {yol}")
    yol.write_bytes(veri.tobytes())


def en_iyi(harita, yontem):
    en_az, en_cok, min_konum, max_konum = cv2.minMaxLoc(harita)
    if yontem in (cv2.TM_SQDIFF, cv2.TM_SQDIFF_NORMED):
        return min_konum, en_az
    return max_konum, en_cok


def kutulari_bul(harita, sablon_boyutu, esik, nms=0.3):
    h, w = sablon_boyutu
    yerel_tepe = cv2.dilate(harita, np.ones((3, 3), dtype=np.uint8))
    ys, xs = np.where((harita >= esik) & (harita == yerel_tepe))
    kutular = [(int(x), int(y), w, h) for x, y in zip(xs, ys)]
    puanlar = harita[ys, xs].tolist()
    if not kutular:
        return []
    alt_sinir = float(np.nextafter(np.float32(esik), np.float32(-np.inf)))
    secilen = cv2.dnn.NMSBoxes(kutular, puanlar, alt_sinir, nms)
    return [(*kutular[i], puanlar[i]) for i in np.asarray(secilen, dtype=int).ravel()]


def _pencere_toplami(goruntu, h, w):
    integral = np.pad(goruntu, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]


def _capraz_toplam(goruntu, sablon):
    h, w = sablon.shape
    H, W = goruntu.shape
    boyut = (H + h - 1, W + w - 1)
    # Ters şablonla evrişim, her tam penceredeki çarpımların toplamını verir.
    spektrum = np.fft.rfft2(goruntu, s=boyut, axes=(0, 1))
    spektrum *= np.fft.rfft2(sablon[::-1, ::-1], s=boyut, axes=(0, 1))
    return np.fft.irfft2(spektrum, s=boyut, axes=(0, 1))[h - 1:H, w - 1:W]


def _girdileri_hazirla(goruntu, sablon):
    if goruntu.ndim != 2 or sablon.ndim != 2:
        raise ValueError("Görüntü ve şablon gri olmalı.")
    h, w = sablon.shape
    if not (0 < h <= goruntu.shape[0] and 0 < w <= goruntu.shape[1]):
        raise ValueError("Şablon görüntüye sığmalı.")
    return goruntu.astype(np.float64), sablon.astype(np.float64)


def my_ssd(goruntu, sablon):
    goruntu, sablon = _girdileri_hazirla(goruntu, sablon)
    sayac = _pencere_toplami(goruntu * goruntu, *sablon.shape)
    sonuc = sayac + np.sum(sablon * sablon) - 2 * _capraz_toplam(goruntu, sablon)
    return np.maximum(sonuc, 0).astype(np.float32)


def my_ncc(goruntu, sablon):
    goruntu, sablon = _girdileri_hazirla(goruntu, sablon)
    h, w = sablon.shape
    toplam = _pencere_toplami(goruntu, h, w)
    kareler = _pencere_toplami(goruntu * goruntu, h, w)
    enerji = np.maximum(kareler - toplam**2 / (h * w), 0)
    sablon -= sablon.mean()
    sablon_enerjisi = np.sum(sablon**2)
    if sablon_enerjisi == 0:
        # OpenCV, sabit CCOEFF_NORMED şablonunda her konuma 1 veriyor.
        return np.ones_like(enerji, dtype=np.float32)
    payda = np.sqrt(enerji * sablon_enerjisi)
    sonuc = np.divide(_capraz_toplam(goruntu, sablon), payda,
                      out=np.zeros_like(payda), where=payda > 1e-8)
    return np.clip(sonuc, -1, 1).astype(np.float32)
