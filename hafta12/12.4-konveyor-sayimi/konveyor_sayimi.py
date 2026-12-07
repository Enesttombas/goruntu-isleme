import argparse
import csv
from pathlib import Path
import sys

HAFTA12 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HAFTA12))

from eslestirme import resmi_oku
from konveyor import gecisleri_karsilastir, videoyu_say


def main():
    parser = argparse.ArgumentParser(description="İki videoda x=480 çizgisini geçen parçaları say.")
    parser.add_argument("--girdi", type=Path, default=HAFTA12 / "girdi")
    parser.add_argument("--cikti", type=Path, default=Path(__file__).resolve().parent / "cikti")
    parser.add_argument("--esik", type=float, default=0.8)
    args = parser.parse_args()
    if not 0 < args.esik <= 1:
        parser.error("Eşik 0'dan büyük ve 1'i aşmayacak şekilde verilmeli.")
    sablon = resmi_oku(args.girdi / "sablon_konveyor.png")
    rapor = ["| Video | Eşik | Sayaç | Beklenen hedef | Doğru hedef | Yanlış geçiş | Kaçan hedef |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for ad in ("konveyor_kolay", "konveyor_zor"):
        yol = args.girdi / f"{ad}.mp4"
        gecisler, _ = videoyu_say(yol, sablon, [args.esik], cikti=args.cikti / f"{ad}_sayim.mp4")
        detaylar, kacirilan = gecisleri_karsilastir(yol, gecisler[args.esik])
        isabet = sum(satir[2] == "hedef" for satir in detaylar)
        with (args.cikti / f"{ad}_gecisler.csv").open("w", newline="", encoding="utf-8") as dosya:
            yaz = csv.writer(dosya)
            yaz.writerow(("bulunan kare", "referans kare", "tür", "NCC"))
            yaz.writerows(detaylar)
        rapor.append(f"| {ad} | {args.esik:.2f} | {len(detaylar)} | {isabet + len(kacirilan)} | "
                     f"{isabet} | {len(detaylar) - isabet} | {len(kacirilan)} |")
    metin = "\n".join(rapor)
    (args.cikti / "sonuclar.md").write_text(metin + "\n", encoding="utf-8")
    print(metin)


if __name__ == "__main__":
    main()
