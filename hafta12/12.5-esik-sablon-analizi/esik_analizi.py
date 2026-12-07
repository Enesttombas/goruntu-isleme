import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

HAFTA12 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HAFTA12))

from eslestirme import resmi_oku
from konveyor import gecisleri_karsilastir, videoyu_say


def main():
    parser = argparse.ArgumentParser(description="Zor videoda eşikleri ve iki şablonu karşılaştır.")
    parser.add_argument("--girdi", type=Path, default=HAFTA12 / "girdi")
    parser.add_argument("--cikti", type=Path, default=Path(__file__).resolve().parent / "cikti")
    args = parser.parse_args()
    args.cikti.mkdir(parents=True, exist_ok=True)
    video = args.girdi / "konveyor_zor.mp4"
    esikler = [i / 100 for i in range(50, 91)]
    bant = resmi_oku(args.girdi / "sablon_konveyor.png")
    fikstur = resmi_oku(args.girdi / "sablon_parca.png")
    gecisler, bant_max = videoyu_say(video, bant, esikler)
    fikstur_gecisleri, fikstur_max = videoyu_say(video, fikstur, esikler)

    satirlar = []
    sablon_karsilastirma = []
    for esik in esikler:
        detaylar, kacirilan = gecisleri_karsilastir(video, gecisler[esik])
        turler = Counter(g[2] for g in detaylar)
        satirlar.append((f"{esik:.2f}", len(detaylar), turler["hedef"], len(kacirilan),
                        turler["square"], turler["hex"], turler["eşleşmedi"],
                        len(fikstur_gecisleri[esik])))
        if esik in (0.50, 0.80):
            farkli, kayip = gecisleri_karsilastir(video, fikstur_gecisleri[esik])
            dogru = sum(g[2] == "hedef" for g in farkli)
            sablon_karsilastirma.append(f"| {esik:.2f} | {turler['hedef']} | "
                                         f"{len(detaylar) - turler['hedef']} | {dogru} | "
                                         f"{len(farkli) - dogru} | {len(kayip)} |")
    baslik = ("Eşik", "Sayaç", "Doğru hedef", "Kaçan hedef", "Kare pul", "Altıgen somun", "Eşleşmeyen",
              "Fikstür şablonu sayacı")
    with (args.cikti / "esik_sayim.csv").open("w", newline="", encoding="utf-8") as dosya:
        yaz = csv.writer(dosya)
        yaz.writerow(baslik)
        yaz.writerows(satirlar)

    tablo = ["| " + " | ".join(baslik) + " |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    tablo.extend("| " + " | ".join(map(str, satir)) + " |" for satir in satirlar)
    ilk_kacan = next((s[0] for s in satirlar if s[3]), "yok")
    pul = next((s[0] for s in reversed(satirlar) if s[4]), "yok")
    somun = next((s[0] for s in reversed(satirlar) if s[5]), "yok")
    ozet = [
        f"- Eşik artırılırken ilk hedef kaybı: **{ilk_kacan}**.",
        f"- Eşik düşürülürken ilk kare pul geçişi: **{pul}**, ilk altıgen somun: **{somun}**.",
        f"- Videodaki en yüksek NCC, bant şablonu için **{bant_max:.4f}**, fikstür şablonu için **{fikstur_max:.4f}**.",
    ]
    sablon_tablosu = [
        "| Eşik | Bant: doğru | Bant: yanlış | Fikstür: doğru | Fikstür: yanlış | Fikstür: kaçan |",
        "|---:|---:|---:|---:|---:|---:|",
        *sablon_karsilastirma,
    ]
    (args.cikti / "sonuclar.md").write_text(
        "\n".join([*ozet, "", *sablon_tablosu, "", *tablo]) + "\n", encoding="utf-8",
    )
    print("\n".join([*ozet, "", *sablon_tablosu]))


if __name__ == "__main__":
    main()
