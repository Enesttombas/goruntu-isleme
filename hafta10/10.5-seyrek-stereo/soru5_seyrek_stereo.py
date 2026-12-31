"""
Hafta 10 - Ödev 5: Kenarlarda seyrek stereo eşleştirme
Ders: Görüntü İşleme

Tsukuba çiftinde seyrek ve yoğun SAD yöntemlerinin süre ve hatalarını karşılaştırır.
"""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

HAFTA_KLASORU = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HAFTA_KLASORU / "10.1-stereo-opencv"))
sys.path.insert(0, str(HAFTA_KLASORU / "10.3-sad-ssd-zncc"))

from soru3_sad_ssd_zncc import blok_eslestirme, maliyet_sad
from stereo_eslestirme import load_stereo_pair, stereo_paths, validate_stereo

CIKTI = Path(__file__).resolve().parent / "cikti"


def yogun_sad(sol, sag, max_disparity=32, block_size=7):
    # 10.3 soldan sağa x-d arıyor. Sağ referansta x+d aramak için çifti aynala.
    fark = blok_eslestirme(sag[:, ::-1], sol[:, ::-1], maliyet_sad, max_disparity, block_size)
    return fark[:, ::-1]


def seyrek_sad(sol, sag, max_disparity=32, block_size=7, alt=100, ust=200):
    validate_stereo(sol, sag, max_disparity, block_size)
    if alt < 0 or alt >= ust:
        raise ValueError("Canny alt eşiği üst eşikten küçük olmalıdır.")

    kenar = cv2.Canny(sag, alt, ust) > 0
    h, w = sag.shape
    r = block_size // 2
    y, x = np.nonzero(kenar)
    ic = (y >= r) & (y < h-r) & (x >= r) & (x < w-r)
    y, x = y[ic], x[ic]

    # Yalnız kenar merkezli pencereleri karşılaştır. İşaretli tür çıkarma taşmasını önler.
    pencere = np.lib.stride_tricks.sliding_window_view
    boyut = (block_size, block_size)
    sag_blok = pencere(sag, boyut)[y-r, x-r].astype(np.int16)
    sol_blok = pencere(sol, boyut)
    en_iyi = np.full(len(x), np.inf)
    fark = np.full(sag.shape, -1, dtype=np.float32)
    for d in range(max_disparity):
        indis = np.flatnonzero(x + d + r < w)
        aday = sol_blok[y[indis]-r, x[indis]+d-r]
        sad = np.abs(sag_blok[indis] - aday).sum(axis=(1, 2))
        daha_iyi = sad < en_iyi[indis]
        secilen = indis[daha_iyi]
        en_iyi[secilen] = sad[daha_iyi]
        fark[y[secilen], x[secilen]] = d
    return fark, kenar


def sure_olc(fonksiyon, sol, sag):
    fonksiyon(sol, sag)  # İlk çağrıdaki hazırlığı ölçüme katma.
    sureler = []
    for _ in range(5):
        baslangic = time.perf_counter()
        sonuc = fonksiyon(sol, sag)
        sureler.append((time.perf_counter() - baslangic) * 1000)
    return sonuc, round(float(np.median(sureler)), 2)


def hata_olc(fark, gercek, maske):
    hata = np.abs(fark[maske] - gercek[maske])
    if not hata.size:
        raise ValueError("Karşılaştırılacak geçerli piksel yok.")
    return [hata.size, round(float(hata.mean()), 3), round(100 * float((hata > 1).mean()), 2)]


def main():
    parser = argparse.ArgumentParser(description="Seyrek ve yoğun stereo karşılaştırması")
    parser.add_argument("--left", type=Path)
    parser.add_argument("--right", type=Path)
    parser.add_argument("--gt", type=Path, default=HAFTA_KLASORU / "girdi/truedisp.row3.col3.pgm")
    parser.add_argument("--out", type=Path, default=CIKTI)
    args = parser.parse_args()
    _, _, sol, sag = load_stereo_pair(*stereo_paths(args.left, args.right))
    ham = cv2.imread(str(args.gt), cv2.IMREAD_GRAYSCALE)
    if ham is None or ham.shape != sag.shape:
        raise ValueError("Sağ görüntüye ait referans haritasını kontrol edin.")
    # col1 ve col3 arası iki kamera adımı olduğundan gerçek fark 2 * ham / 16.
    gercek = ham.astype(np.float32) / 8

    yogun, t1 = sure_olc(yogun_sad, sol, sag)
    (seyrek, kenar), t2 = sure_olc(seyrek_sad, sol, sag)
    gecerli = (ham > 0) & (yogun >= 0)
    ortak = gecerli & (seyrek >= 0)
    satirlar = [
        ["Yoğun", "Tüm geçerli pikseller", t1, *hata_olc(yogun, gercek, gecerli)],
        ["Yoğun", "Ortak kenarlar", t1, *hata_olc(yogun, gercek, ortak)],
        ["Seyrek", "Ortak kenarlar", t2, *hata_olc(seyrek, gercek, ortak)],
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "olcumler.csv").open("w", newline="", encoding="utf-8") as dosya:
        yaz = csv.writer(dosya, lineterminator="\n")
        yaz.writerow(["Yöntem", "Hata bölgesi", "Süre (ms)", "Piksel", "MAE (px)", "Hata > 1 px (%)"])
        yaz.writerows(satirlar)
    for yontem, bolge, sure, adet, mae, oran in satirlar:
        print(f"{yontem} ({bolge}) {sure} ms, {adet} piksel, MAE {mae} px, hata %{oran}")

    sekil, eksen = plt.subplots(2, 2, figsize=(10, 8), layout="constrained")
    eksen[0, 0].imshow(sag, cmap="gray")
    eksen[0, 1].imshow(kenar, cmap="gray")
    renk = plt.get_cmap("turbo").copy()
    renk.set_bad("black")
    for ax, d in zip(eksen[1], (yogun, seyrek)):
        im = ax.imshow(np.ma.masked_less(d, 0), cmap=renk, vmin=0, vmax=31, interpolation="nearest")
    for ax, baslik in zip(eksen.flat, ["Sağ görüntü", "Canny kenarları", "Yoğun SAD", "Seyrek SAD"]):
        ax.set_title(baslik)
        ax.axis("off")
    sekil.colorbar(im, ax=eksen[1], location="bottom", label="Piksel farkı (siyah bölgelerde eşleşme yok)")
    sekil.savefig(args.out / "soru5_seyrek_stereo_cikti.png", dpi=140)


if __name__ == "__main__":
    main()
