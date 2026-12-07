import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys

import cv2

HAFTA12 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HAFTA12))

from eslestirme import png_kaydet, resmi_oku
from fikstur import cepleri_kontrol_et


RENKLER = {"doğru": (15, 185, 40), "boş": (210, 125, 15),
           "ters/eğik": (20, 190, 250), "kusurlu": (30, 35, 235)}
ETIKETLER = {"doğru": "dogru", "boş": "bos", "ters/eğik": "ters/egik", "kusurlu": "kusurlu"}


def beklenen_durum(cep):
    if cep["durum"] == "bos":
        return "boş"
    if cep["durum"] == "kusurlu":
        return "kusurlu"
    return "ters/eğik" if cep.get("aci_derece") else "doğru"


def main():
    parser = argparse.ArgumentParser(description="Fikstür A ve B'nin 24 cebini denetle.")
    parser.add_argument("--girdi", type=Path, default=HAFTA12 / "girdi")
    parser.add_argument("--cikti", type=Path, default=Path(__file__).resolve().parent / "cikti")
    args = parser.parse_args()
    sablon = resmi_oku(args.girdi / "sablon_parca.png")
    # İki fikstürün mekanik cep yerleşimi ortak. JSON etiketleri değerlendirme için.
    cepler = {(r, c): (100 + 110 * c, 100 + 110 * r) for r in range(4) for c in range(6)}
    args.cikti.mkdir(parents=True, exist_ok=True)
    rapor = ["| Fikstür | Eşik | NMS adayı | Doğru yön | Boş | Ters/eğik | Kusurlu | JSON ile uyum |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for ad in ("fikstur_A", "fikstur_B"):
        png = args.girdi / f"{ad}.png"
        gri = resmi_oku(png)
        referans = json.loads((args.girdi / f"{ad}_dogru_cevap.json").read_text(encoding="utf-8"))
        beklenen = {(c["satir"], c["sutun"]): beklenen_durum(c) for c in referans["cepler"]}
        for esik in (0.6, 0.8):
            bilgiler, kutular = cepleri_kontrol_et(gri, sablon, cepler, esik)
            etiket = str(esik).replace(".", "")
            renkli = resmi_oku(png, cv2.IMREAD_COLOR)
            sayilar = Counter(b["durum"] for b in bilgiler.values())
            uyum = sum(b["durum"] == beklenen[k] for k, b in bilgiler.items())
            with (args.cikti / f"{ad}_esik{etiket}.csv").open("w", newline="", encoding="utf-8") as dosya:
                yaz = csv.writer(dosya)
                yaz.writerow(("satır", "sütun", "x", "y", "durum", "referans", "NCC", "dönük NCC", "açı"))
                for (r, c), (x, y) in cepler.items():
                    b = bilgiler[r, c]
                    durum = b["durum"]
                    renk = RENKLER[durum]
                    cv2.rectangle(renkli, (x - 34, y - 34), (x + 34, y + 34), renk, 2)
                    cv2.putText(renkli, ETIKETLER[durum], (x - 33, y - 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, renk, 1, cv2.LINE_AA)
                    yaz.writerow((r, c, x, y, durum, beklenen[r, c], b["puan"], b["donuk_puan"], b["aci"]))
            png_kaydet(args.cikti / f"{ad}_esik{etiket}.png", renkli)
            sayim = " | ".join(str(sayilar[d]) for d in RENKLER)
            rapor.append(f"| {ad} | {esik:.1f} | {len(kutular)} | {sayim} | {uyum}/{len(cepler)} |")
    metin = "\n".join(rapor)
    (args.cikti / "sonuclar.md").write_text(metin + "\n", encoding="utf-8")
    print(metin)


if __name__ == "__main__":
    main()
