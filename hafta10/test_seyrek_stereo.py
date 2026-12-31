"""Hafta 10.5 seyrek ve yoğun SAD stereo testleri."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "10.5-seyrek-stereo"))
from soru5_seyrek_stereo import hata_olc, seyrek_sad, yogun_sad


def sentetik_sag_referans_cift(kayma: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """Sağ görüntüdeki cisim sol görüntüde x + kayma konumunda."""
    rng = np.random.default_rng(105)
    # Dikdörtgen bloklar kenar, rastgele değerler doku oluşturur.
    sol = np.full((64, 96), 30, dtype=np.uint8)
    sol[10:54, 16:40] = 210
    sol[18:46, 52:76] = 175
    doku = rng.integers(-12, 13, size=sol.shape, dtype=np.int16)
    sol = np.clip(sol.astype(np.int16) + doku, 0, 255).astype(np.uint8)

    sag = np.full_like(sol, 20)
    sag[:, :-kayma] = sol[:, kayma:]
    return sol, sag


def test_sentetik_bilinen_kayma_sag_referans() -> None:
    kayma = 6
    sol, sag = sentetik_sag_referans_cift(kayma)
    yogun = yogun_sad(sol, sag, max_disparity=16, block_size=5)
    seyrek, kenar = seyrek_sad(
        sol, sag, max_disparity=16, block_size=5, alt=50, ust=150
    )

    ic = np.zeros_like(kenar, dtype=bool)
    ic[4:-4, 4:-12] = True
    gecerli_kenar = kenar & ic
    assert np.count_nonzero(gecerli_kenar) > 40
    np.testing.assert_array_equal(yogun[ic], kayma)
    np.testing.assert_array_equal(seyrek[gecerli_kenar], kayma)
    assert np.all(seyrek[~kenar] == -1.0)


def test_ortak_kenarlarda_yogun_ve_seyrek_esit() -> None:
    sol, sag = sentetik_sag_referans_cift(5)
    yogun = yogun_sad(sol, sag, 16, 7)
    seyrek, kenar = seyrek_sad(sol, sag, 16, 7, 50, 150)
    ortak = kenar & (yogun >= 0) & (seyrek >= 0)
    assert np.count_nonzero(ortak) > 20
    np.testing.assert_array_equal(seyrek[ortak], yogun[ortak])


def test_seyrek_kenar_disindaki_pikselden_etkilenmez() -> None:
    # Tek bir dikey kenar: kenardan uzak piksellerin değişmesi sonucu etkilememeli.
    sol = np.zeros((40, 60), dtype=np.uint8)
    sol[:, 30:] = 220
    sag = np.zeros((40, 60), dtype=np.uint8)
    sag[:, 26:] = 220  # kayma = 4 (sola x + 4)

    seyrek1, kenar1 = seyrek_sad(sol, sag, 12, 5, 50, 150)
    assert np.count_nonzero(kenar1) > 0

    # Kenardan >= 12 piksel uzakta sol görüntüyü değiştir. Kenarlar sağdan seçilir.
    sol_degisik = sol.copy()
    sol_degisik[:, :10] = 255
    seyrek2, kenar2 = seyrek_sad(sol_degisik, sag, 12, 5, 50, 150)
    np.testing.assert_array_equal(kenar1, kenar2)
    np.testing.assert_array_equal(seyrek1, seyrek2)
    assert np.all(seyrek1[~kenar1] == -1.0)


def test_uint8_tasmasiz_maliyet() -> None:
    # 10 ve 250 arasındaki fark uint8 çıkarma işleminde taşmamalı.
    sol = np.full((15, 25), 10, dtype=np.uint8)
    sag = np.full((15, 25), 10, dtype=np.uint8)
    sol[:, 13:] = 250
    sag[:, 10:] = 250  # kayma = 3
    yogun = yogun_sad(sol, sag, 8, 5)
    seyrek, kenar = seyrek_sad(sol, sag, 8, 5, 50, 150)
    ortak = kenar & (yogun >= 0) & (seyrek >= 0)
    assert np.count_nonzero(ortak) > 0
    np.testing.assert_array_equal(yogun[ortak], 3)
    np.testing.assert_array_equal(seyrek[ortak], 3)


def test_pencere_sinirlari_iki_goruntude() -> None:
    sol, sag = sentetik_sag_referans_cift(4)
    blok = 5
    r = blok // 2
    yogun = yogun_sad(sol, sag, 12, blok)
    np.testing.assert_array_equal(yogun[:r, :], -1.0)
    np.testing.assert_array_equal(yogun[-r:, :], -1.0)
    np.testing.assert_array_equal(yogun[:, :r], -1.0)
    np.testing.assert_array_equal(yogun[:, -r:], -1.0)

    # Pencerenin görüntü dışına çıktığı kaymalar seçilemez.
    for x in range(sol.shape[1] - 12, sol.shape[1] - r):
        ust = sol.shape[1] - r - 1 - x
        assert np.all(yogun[r:-r, x] <= ust)


def test_gt_sifirlar_haric_metrikler() -> None:
    disp = np.array([[10.0, 12.0, -1.0], [14.0, 99.0, 16.0]], dtype=np.float32)
    gt = np.array([[10.0, 10.0, 10.0], [12.0, 0.0, 16.0]], dtype=np.float32)
    gt_gecerli = gt > 0
    maske = gt_gecerli & (disp >= 0)
    assert hata_olc(disp, gt, maske) == [4, 1.0, 50.0]


def test_duz_goruntu_bos_kenar() -> None:
    duz = np.full((24, 32), 120, dtype=np.uint8)
    seyrek, kenar = seyrek_sad(duz, duz, 8, 5, 50, 150)
    assert np.count_nonzero(kenar) == 0
    assert np.all(seyrek == -1.0)


def test_gecersiz_parametreler() -> None:
    duz = np.zeros((16, 20), dtype=np.uint8)
    with pytest.raises(ValueError):
        seyrek_sad(duz, duz, 8, 4)
    with pytest.raises(ValueError):
        yogun_sad(duz, np.zeros((16, 18), dtype=np.uint8), 8, 5)
    with pytest.raises(ValueError):
        yogun_sad(duz, duz, 0, 5)
    with pytest.raises(ValueError):
        seyrek_sad(duz, duz, 8, 5, 100, 50)
