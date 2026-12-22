import sys
import unittest
from pathlib import Path

import numpy as np

from siniflandirma import GIRDI, SINIF, ayir, komsular

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "hafta12"))
from eslestirme import my_ssd


class SiniflandirmaTesti(unittest.TestCase):
    def test_ssd_sirasi(self):
        x = np.array([[1, 1], [9, 2], [0, 0], [2, 1], [1, 4], [0, 2]], np.float32)
        sorgu = np.array([[1, 0], [5, 3]], np.float32)
        komsu = komsular(x, np.arange(len(x)), sorgu)
        for satir, sira in zip(sorgu, komsu):
            uzaklik = [my_ssd(v[None], satir[None]).item() for v in x]
            np.testing.assert_array_equal(sira, np.argsort(uzaklik, kind="stable")[:5])

    @unittest.skipUnless(GIRDI.exists(), "Caltech-101 indirilmemiş")
    def test_bolunme(self):
        a, b = ayir()
        self.assertEqual((a, b), ayir())
        self.assertFalse({p.read_bytes() for p in a}.intersection(p.read_bytes() for p in b))
        for yollar, sayilar in [(a, [70, 70, 70, 70, 64]), (b, [30, 30, 30, 30, 27])]:
            self.assertEqual([sum(p.parent.name == ad for p in yollar) for ad in SINIF], sayilar)
