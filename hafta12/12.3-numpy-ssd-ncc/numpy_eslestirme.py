import argparse
from pathlib import Path
import sys
from time import perf_counter
from statistics import median

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HAFTA12 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HAFTA12))

from eslestirme import en_iyi, my_ncc, my_ssd, resmi_oku


def olc(islem, tekrar=5):
    sonuc = islem()
    sureler = []
    for _ in range(tekrar):
        once = perf_counter()
        sonuc = islem()
        sureler.append((perf_counter() - once) * 1000)
    return sonuc, median(sureler)


def main():
    parser = argparse.ArgumentParser(description="NumPy SSD/NCC'yi OpenCV ile karşılaştır.")
    parser.add_argument("--girdi", type=Path, default=HAFTA12 / "girdi")
    parser.add_argument("--cikti", type=Path, default=Path(__file__).resolve().parent / "cikti")
    args = parser.parse_args()
    args.cikti.mkdir(parents=True, exist_ok=True)
    sablon = resmi_oku(args.girdi / "sablon_parca.png")
    fig, eksenler = plt.subplots(2, 2, figsize=(10, 7.4), layout="constrained")
    rapor = ["| Fikstür | Formül | NumPy ms | OpenCV ms | Ort. mutlak fark | Maks. mutlak fark | NumPy en iyi | OpenCV en iyi |",
             "|---|---|---:|---:|---:|---:|---|---|"]
    for satir, ad in enumerate(("fikstur_A", "fikstur_B")):
        goruntu = resmi_oku(args.girdi / f"{ad}.png")
        for sutun, (etiket, islem, yontem) in enumerate((
            ("SSD", my_ssd, cv2.TM_SQDIFF),
            ("NCC", my_ncc, cv2.TM_CCOEFF_NORMED),
        )):
            numpy_h, numpy_ms = olc(lambda: islem(goruntu, sablon))
            opencv_h, opencv_ms = olc(lambda: cv2.matchTemplate(goruntu, sablon, yontem))
            numpy_xy, _ = en_iyi(numpy_h, yontem)
            opencv_xy, _ = en_iyi(opencv_h, yontem)
            fark = np.abs(numpy_h.astype(np.float64) - opencv_h)
            rapor.append(f"| {ad} | {etiket} | {numpy_ms:.2f} | {opencv_ms:.2f} | "
                         f"{fark.mean():.5g} | {fark.max():.5g} | {numpy_xy} | {opencv_xy} |")
            eksen = eksenler[satir, sutun]
            gosterim = eksen.imshow(numpy_h, cmap="viridis")
            eksen.scatter(*numpy_xy, marker="x", c="red", s=42)
            eksen.set_title(f"{ad[-1]} — NumPy {etiket}")
            eksen.set_axis_off()
            fig.colorbar(gosterim, ax=eksen, shrink=0.8)
    fig.savefig(args.cikti / "numpy_skor_haritalari.png", dpi=140)
    plt.close(fig)
    metin = "\n".join(rapor)
    (args.cikti / "sonuclar.md").write_text(metin + "\n", encoding="utf-8")
    print(metin)


if __name__ == "__main__":
    main()
