"""Caltech-101 üzerinde renk, LBP ve HoG ile nesne sınıflandırma."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

HAFTA = Path(__file__).resolve().parent
for klasor in ("hafta5/5.1-renk-kanallari-histogram", "hafta11/11.2-lbp",
               "hafta11/11.3-hog"):
    sys.path.insert(0, str(HAFTA.parent / klasor))

from kendi_fonksiyonum import kendi_calchist
from lbp_3x3 import lbp_3x3_hesapla
from hog_vektor_yon import hog_hesapla

SINIF = ("airplanes", "Motorbikes", "watch", "bonsai", "butterfly")
TOHUM = 42
GIRDI = HAFTA / "girdi/101_ObjectCategories"
MODELLER = HAFTA / "modeller"
CIKTI = HAFTA / "cikti"
K = (1, 3, 5)


def ayir():
    rng = np.random.default_rng(TOHUM)
    egitim, test = [], []
    for ad in SINIF:
        yollar = sorted((GIRDI / ad).glob("image_*.jpg"))
        if len(yollar) < 10:
            raise ValueError(f"Eksik veri: {GIRDI / ad}")
        rng.shuffle(yollar)
        yollar = yollar[:100]
        n = round(len(yollar) * 0.7)
        egitim.extend(yollar[:n])
        test.extend(yollar[n:])
    rng.shuffle(egitim)
    rng.shuffle(test)
    assert set(egitim).isdisjoint(test)
    return egitim, test


def birim(v):
    return cv2.normalize(v.astype(np.float32), None, norm_type=cv2.NORM_L2).ravel()


def oznitelik(yol):
    resim = cv2.imread(str(yol))
    if resim is None:
        raise ValueError(f"Okunamadı: {yol}")
    roi = cv2.resize(resim, (128, 128), interpolation=cv2.INTER_AREA)
    gri = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    renk = np.concatenate([kendi_calchist(c).reshape(32, 8).sum(1)
                           for c in cv2.split(roi)])
    lbp = np.bincount(lbp_3x3_hesapla(gri).ravel(), minlength=256)
    hog = hog_hesapla(gri, hucre_boyutu=16)["vektor"]
    return birim(renk), birim(lbp), birim(hog)


def matris(yollar):
    bloklar = list(map(np.stack, zip(*(oznitelik(p) for p in yollar))))
    x = dict(zip(("Renk", "LBP", "HoG"), bloklar))
    x["Hepsi"] = np.hstack(bloklar)
    y = np.array([SINIF.index(p.parent.name) for p in yollar], np.int32)[:, None]
    assert all(a.dtype == np.float32 and np.isfinite(a).all() for a in x.values())
    return x, y


def komsular(x, y, sorgu):
    # 12. haftanın SSD ölçütünü tüm eğitim satırlarına aynı anda uygula.
    siralar = []
    for satir in sorgu:
        fark = x - satir
        ssd = np.einsum("ij,ij->i", fark, fark)
        siralar.append(np.argsort(ssd, kind="stable")[:max(K)])
    return y.ravel()[siralar]


def egit(ad, x, y):
    klasor = MODELLER / ad
    klasor.mkdir(parents=True, exist_ok=True)
    knn = cv2.ml.KNearest_create()
    knn.train(x, cv2.ml.ROW_SAMPLE, y.astype(np.float32))
    knn.save(str(klasor / "knn.xml.gz"))
    for isim, cekirdek in (("Dogrusal", cv2.ml.SVM_LINEAR), ("RBF", cv2.ml.SVM_RBF)):
        svm = cv2.ml.SVM_create()
        svm.setType(cv2.ml.SVM_C_SVC)
        svm.setKernel(cekirdek)
        svm.trainAuto(x, cv2.ml.ROW_SAMPLE, y, kFold=5,
                      Cgrid=cv2.ml.ParamGrid_create(0.1, 101, 10),
                      gammaGrid=cv2.ml.ParamGrid_create(0.01, 11, 10))
        svm.save(str(klasor / f"{isim}.xml.gz"))
    orman = cv2.ml.RTrees_create()
    orman.setMaxDepth(18)
    orman.setMinSampleCount(2)
    orman.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 150, 0))
    orman.train(x, cv2.ml.ROW_SAMPLE, y)
    orman.save(str(klasor / "orman.xml.gz"))


def tahminler(ad, x, y, test):
    klasor = MODELLER / ad
    knn = cv2.ml.KNearest_load(str(klasor / "knn.xml.gz"))
    yakin = komsular(x, y, test)
    for k in K:
        oylar = [np.bincount(s[:k]).argmax() for s in yakin]
        yield f"Kendi k-NN (k={k})", np.array(oylar)
        yield f"OpenCV k-NN (k={k})", knn.findNearest(test, k)[1].ravel().astype(int)
    for isim, etiket in (("Dogrusal", "Doğrusal"), ("RBF", "RBF")):
        svm = cv2.ml.SVM_load(str(klasor / f"{isim}.xml.gz"))
        yield f"SVM {etiket}", svm.predict(test)[1].ravel().astype(int)
    orman = cv2.ml.RTrees_load(str(klasor / "orman.xml.gz"))
    yield "RTrees", orman.predict(test)[1].ravel().astype(int)


def deney():
    cv2.setRNGSeed(TOHUM)
    cv2.setNumThreads(1)
    CIKTI.mkdir(exist_ok=True)
    egitim, test = ayir()
    with (CIKTI / "bolunme.csv").open("w", newline="") as f:
        yaz = csv.writer(f, lineterminator="\n")
        yaz.writerow(["kume", "dosya"])
        for ad, yollar in (("egitim", egitim), ("test", test)):
            yaz.writerows((ad, p.relative_to(GIRDI)) for p in yollar)
    x, y = matris(egitim)
    for ad, veri in x.items():
        print(ad, veri.shape, flush=True)
        egit(ad, veri, y)
    t, gercek = matris(test)
    sonuclar = {}
    for ad in x:
        for model, tahmin in tahminler(ad, x[ad], y, t[ad]):
            m = np.zeros((len(SINIF), len(SINIF)), int)
            np.add.at(m, (gercek.ravel(), tahmin), 1)
            sonuclar.setdefault(model, {})[ad] = (m, tahmin)
    rapor(sonuclar, test, gercek.ravel())


def rapor(sonuclar, test, gercek):
    def dogru(model):
        return sonuclar[model]["Hepsi"][0].trace()

    en_iyi = max(sonuclar, key=dogru)
    liderler = " ve ".join(m for m in sonuclar if dogru(m) == dogru(en_iyi))
    n = len(test)
    satirlar = ["# Caltech-101 test sonuçları", "",
                f"Birleşik vektörde en yüksek sonuç **{liderler}** ile "
                f"**{dogru(en_iyi)}/{n}** (%{100 * dogru(en_iyi) / n:.2f}).", "",
                "## Özniteliklere göre doğruluk (%)", "",
                "| Model | Renk | LBP | HoG | Hepsi |",
                "|---|---:|---:|---:|---:|"]
    for model, bloklar in sonuclar.items():
        oranlar = [f"{100 * m.trace() / n:.2f}" for m, _ in bloklar.values()]
        satirlar.append(f"| {model} | " + " | ".join(oranlar) + " |")
    satirlar += ["", "## Karışıklık matrisleri", "",
                 "Satırlar gerçek sınıfı, sütunlar tahmini gösterir. "
                 "Her matriste üç öznitelik birlikte kullanıldı.", ""]
    for model, bloklar in sonuclar.items():
        m, tahmin = bloklar["Hepsi"]
        assert np.array_equal(m.sum(1), np.bincount(gercek))
        satirlar += [f"### {model} · {m.trace()}/{n}", "",
                     "| Gerçek / Tahmin | " + " | ".join(SINIF) + " |",
                     "|---|---:|---:|---:|---:|---:|"]
        for ad, satir in zip(SINIF, m):
            satirlar.append(f"| {ad} | " + " | ".join(map(str, satir)) + " |")
        satirlar.append("")
    satirlar += [f"## Yanlış sınıflandırılan örnekler · {en_iyi}", "",
                 "[Beş hata için olası nedenler](../README.md#hata-analizi)", "",
                 "| Görüntü | Gerçek | Tahmin | Dosya |", "|---|---|---|---|"]
    tahmin = sonuclar[en_iyi]["Hepsi"][1]
    for j, i in enumerate(np.flatnonzero(tahmin != gercek)[:5], 1):
        ad = f"hata_{j}.jpg"
        resim = cv2.imread(str(test[i]))
        olcek = 220 / resim.shape[1]
        kucuk = cv2.resize(resim, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
        if not cv2.imwrite(str(CIKTI / ad), kucuk):
            raise OSError(ad)
        satirlar.append(f"| ![Örnek {j}]({ad}) | {SINIF[gercek[i]]} | "
                        f"{SINIF[tahmin[i]]} | {test[i].name} |")
    (CIKTI / "sonuclar.md").write_text("\n".join(satirlar) + "\n", encoding="utf-8")


if __name__ == "__main__":
    deney()
