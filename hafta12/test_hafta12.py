from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


def test_numpy_haritalari_opencv_ile_uyusur():
    from eslestirme import my_ncc, my_ssd

    rng = np.random.default_rng(12)
    goruntu = rng.integers(0, 256, (37, 53), dtype=np.uint8)
    sablon = goruntu[9:16, 19:28].copy()
    ssd = my_ssd(goruntu, sablon)
    ncc = my_ncc(goruntu, sablon)
    assert np.unravel_index(ssd.argmin(), ssd.shape) == (9, 19)
    assert np.unravel_index(ncc.argmax(), ncc.shape) == (9, 19)
    np.testing.assert_allclose(ssd, cv2.matchTemplate(goruntu, sablon, cv2.TM_SQDIFF), atol=0.5)
    np.testing.assert_allclose(ncc, cv2.matchTemplate(goruntu, sablon, cv2.TM_CCOEFF_NORMED), atol=2e-5)


def test_ncc_parlaklik_degisimine_dayanir():
    from eslestirme import my_ncc

    sablon = np.array([[22, 73, 28], [52, 16, 42]], dtype=np.uint8)
    goruntu = np.full((9, 13), 31, np.uint8)
    goruntu[5:7, 8:11] = sablon * 2 + 19
    puan = my_ncc(goruntu, sablon)
    assert puan[5, 8] == pytest.approx(1.0)
    assert puan[0, 0] == 0.0


def test_nms_yan_yana_indekslerden_birini_tutar():
    from eslestirme import kutulari_bul

    harita = np.zeros((12, 48), dtype=np.float32)
    harita[3, 3], harita[3, 7], harita[3, 32] = 0.95, 0.9, 0.75
    assert [kutu[:2] for kutu in kutulari_bul(harita, (10, 14), 0.6)] == [(3, 3), (32, 3)]
    assert [kutu[:2] for kutu in kutulari_bul(harita, (10, 14), 0.8)] == [(3, 3)]


def test_fikstur_tam_ters_ve_bos_cepleri_ayirir():
    from fikstur import cepleri_kontrol_et

    rng = np.random.default_rng(120)
    sablon = rng.integers(50, 240, (18, 24), dtype=np.uint8)
    goruntu = np.full((70, 150), 35, dtype=np.uint8)
    goruntu[21:39, 23:47] = sablon
    goruntu[21:39, 63:87] = sablon[::-1, ::-1]
    cepler = {'1': (35, 30), '2': (75, 30), '3': (115, 30)}
    bulunan, _ = cepleri_kontrol_et(goruntu, sablon, cepler, 0.8)
    assert {sira: sonuc['durum'] for sira, sonuc in bulunan.items()} == {
        '1': 'doğru', '2': 'ters/eğik', '3': 'boş',
    }


def test_konveyor_kayip_kareden_sonra_nesneyi_bir_kez_sayar():
    from konveyor import Sayac

    sayac = Sayac(cizgi=480, uzaklik=20)
    for x in (460, 470, None, 490, 483, 477, 486, 500):
        kutular = [(x - 8, 12, 16, 16, 0.93)] if x is not None else []
        sayac.guncelle(kutular)
    assert sayac.sayi == 1


def test_sagda_baslayan_ve_sola_giden_nesneler_sayilmaz():
    from konveyor import Sayac

    sayac = Sayac(cizgi=480, uzaklik=30)
    for x in (510, 500, 489, 475, 462):
        sayac.guncelle([(x - 8, 12, 16, 16, 0.9)])
    assert sayac.sayi == 0
