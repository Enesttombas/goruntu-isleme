import argparse
import json
from pathlib import Path
import sys

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HAFTA12 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HAFTA12))

from eslestirme import YONTEMLER, en_iyi, png_kaydet, resmi_oku


def main():
    parser = argparse.ArgumentParser(description="Fikstür A'da altı yöntemle tek parça bul.")
    parser.add_argument("--girdi", type=Path, default=HAFTA12 / "girdi")
    parser.add_argument("--cikti", type=Path, default=Path(__file__).resolve().parent / "cikti")
    args = parser.parse_args()
    s = resmi_oku(args.girdi / "sablon_parca.png")
    g = resmi_oku(args.girdi / "fikstur_A.png")
    veri = json.loads((args.girdi / "fikstur_A_dogru_cevap.json").read_text(encoding="utf-8"))
    dogru_cepler = [c["merkez_xy"] for c in veri["cepler"]
                    if c["durum"] == "dolu" and not c.get("aci_derece")]
    h, w = s.shape
    fig, eksenler = plt.subplots(1, 6, figsize=(17.4, 2.8), layout="constrained")
    args.cikti.mkdir(parents=True, exist_ok=True)
    sonuc = []
    for (ad, yontem), eksen in zip(YONTEMLER.items(), eksenler):
        harita = cv2.matchTemplate(g, s, yontem)
        (x, y), puan = en_iyi(harita, yontem)
        cx, cy = x + w / 2, y + h / 2
        mesafe = min(((cx - a)**2 + (cy - b)**2)**0.5 for a, b in dogru_cepler)
        dogru = mesafe <= 5
        eksen.imshow(harita, cmap="viridis")
        eksen.scatter(x, y, marker="x", color="red", s=38)
        eksen.set_title(ad, fontsize=9)
        eksen.set_axis_off()
        isaretli = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(isaretli, (x, y), (x + w, y + h), (20, 25, 235), 2)
        png_kaydet(args.cikti / f"{ad.lower()}.png", isaretli)
        sonuc.append(f"| {ad} | ({x}, {y}) | ({cx:.0f}, {cy:.0f}) | {puan:.7g} | "
                     f"{'doğru' if dogru else 'yanlış'} |")
    fig.savefig(args.cikti / "skor_haritalari.png", dpi=140)
    plt.close(fig)
    metin = "\n".join(["| Yöntem | Sol üst | Merkez | Skor | Sonuç |",
                       "|---|---:|---:|---:|---|", *sonuc])
    (args.cikti / "sonuclar.md").write_text(metin + "\n", encoding="utf-8")
    print(metin)


if __name__ == "__main__":
    main()
