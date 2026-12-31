"""Öznitelik vektörü çıkarma ve yakınlık ölçütü için otomatik testler."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from oznitelik_vektoru import (
    BLOK_BOYUTLARI,
    TOPLAM_BOYUT,
    VARSAYILAN_GIRDI,
    VARSAYILAN_ROILAR,
    calistir,
    goruntu_oku,
    kosinus_benzerligi,
    l2_normalize,
    oklid_uzakligi,
    roi_ayristir,
    roi_kirp,
    roi_oznitelik_cikar,
)


class OznitelikVektoruTesti(unittest.TestCase):
    def test_roi_gercekten_kirpiliyor_ve_sinir_denetleniyor(self) -> None:
        # Her pikselin koordinatı piksellerine kodlanmış sentetik görüntü
        yy, xx = np.indices((40, 60), dtype=np.uint8)
        sahte = np.stack([xx, yy, (xx + yy).astype(np.uint8)], axis=2)

        parca = roi_kirp(sahte, (10, 5, 18, 12))
        self.assertEqual(parca.shape, (12, 18, 3))
        np.testing.assert_array_equal(parca, sahte[5:17, 10:28])
        # Kırpma kopya döndürür; parça değişince kaynak bozulmaz
        parca[0, 0] = 255
        self.assertNotEqual(int(sahte[5, 10, 0]), 255)

        with self.assertRaises(ValueError):
            roi_kirp(sahte, (50, 5, 15, 10))
        with self.assertRaises(ValueError):
            roi_kirp(sahte, (0, 0, 0, 10))

    def test_boyut_ve_normalizasyon(self) -> None:
        goruntu = goruntu_oku(VARSAYILAN_GIRDI)
        _, x, y, w, h = VARSAYILAN_ROILAR[0]
        oz = roi_oznitelik_cikar(roi_kirp(goruntu, (x, y, w, h)))

        for ad, beklenen in BLOK_BOYUTLARI.items():
            self.assertEqual(oz[ad].shape, (beklenen,))
            self.assertEqual(oz[ad].dtype, np.float32)
            self.assertTrue(np.isfinite(oz[ad]).all())
            self.assertAlmostEqual(float(np.sqrt(np.sum(oz[ad].astype(np.float64) ** 2))), 1.0, places=5)

        self.assertEqual(oz["hepsi"].shape, (TOPLAM_BOYUT,))
        self.assertAlmostEqual(float(np.sqrt(np.sum(oz["hepsi"].astype(np.float64) ** 2))), 1.0, places=5)
        np.testing.assert_array_equal(l2_normalize(np.zeros(5, np.float32)), np.zeros(5, np.float32))

    def test_oz_uzaklik_simetri_ve_birim_iliskisi(self) -> None:
        u = l2_normalize(np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32))
        v = l2_normalize(np.array([4.0, 1.0, 0.5, 2.0], dtype=np.float32))

        self.assertAlmostEqual(oklid_uzakligi(u, u), 0.0, places=6)
        self.assertAlmostEqual(kosinus_benzerligi(u, u), 1.0, places=6)
        self.assertAlmostEqual(oklid_uzakligi(u, v), oklid_uzakligi(v, u), places=6)
        self.assertAlmostEqual(kosinus_benzerligi(u, v), kosinus_benzerligi(v, u), places=6)
        # Birim vektörlerde d^2 = 2 * (1 - cos)
        self.assertAlmostEqual(oklid_uzakligi(u, v) ** 2, 2.0 * (1.0 - kosinus_benzerligi(u, v)), places=5)

    def test_farkli_roiler_ayrisir_ve_benzer_kiyafet_yakin_cikar(self) -> None:
        goruntu = goruntu_oku(VARSAYILAN_GIRDI)
        vektorler = {
            ad: roi_oznitelik_cikar(roi_kirp(goruntu, (x, y, w, h)))["hepsi"]
            for ad, x, y, w, h in VARSAYILAN_ROILAR
        }

        d_kiyafet = oklid_uzakligi(vektorler["kiyafet_ust"], vektorler["kiyafet_alt"])
        d_mekik = oklid_uzakligi(vektorler["kiyafet_ust"], vektorler["mekik"])
        d_yuz = oklid_uzakligi(vektorler["kiyafet_ust"], vektorler["yuz"])

        self.assertGreater(d_kiyafet, 0.0)
        self.assertLess(kosinus_benzerligi(vektorler["kiyafet_ust"], vektorler["mekik"]), 1.0)
        self.assertLess(d_kiyafet, d_mekik)
        self.assertLess(d_kiyafet, d_yuz)

    def test_roi_arguman_ayristirma_ve_ucdan_uca_cikti(self) -> None:
        self.assertEqual(roi_ayristir("sol:10,20,30,40", 1), ("sol", 10, 20, 30, 40))
        self.assertEqual(roi_ayristir("10,20,30,40", 2), ("roi_2", 10, 20, 30, 40))
        with self.assertRaises(ValueError):
            roi_ayristir("10,20,30", 1)

        with tempfile.TemporaryDirectory() as gecici:
            hedef = Path(gecici)
            olcum = calistir(VARSAYILAN_GIRDI, list(VARSAYILAN_ROILAR[:2]), hedef)
            self.assertEqual(len(olcum["roilar"]), 2)
            self.assertTrue((hedef / "vektorler.npz").is_file())
            self.assertTrue((hedef / "olcumler.json").is_file())
            self.assertTrue((hedef / "roi_karsilastirma.png").is_file())


if __name__ == "__main__":
    unittest.main()
