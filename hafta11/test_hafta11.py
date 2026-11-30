"""Hafta 11 birim, bagimsiz referans, cikti ve baglanti dogrulama testleri."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OPENCV_OPENCL_DEVICE", "disabled")

import cv2
import numpy as np
import pytest
from pypdf import PdfReader

HAFTA11_DIZIN = Path(__file__).resolve().parent
DEPO_DIZIN = HAFTA11_DIZIN.parent
if str(HAFTA11_DIZIN) not in sys.path:
    sys.path.insert(0, str(HAFTA11_DIZIN))

from ortak import VARSAYILAN_GIRDI, gri_goruntu_yukle


def modul_yukle(ad: str, yol: Path):
    spec = importlib.util.spec_from_file_location(ad, str(yol))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m_sepet = modul_yukle("t_11_1", HAFTA11_DIZIN / "11.1-parlaklik-sepeti" / "parlaklik_sepeti.py")
m_lbp = modul_yukle("t_11_2", HAFTA11_DIZIN / "11.2-lbp" / "lbp_3x3.py")
m_hog = modul_yukle("t_11_3", HAFTA11_DIZIN / "11.3-hog" / "hog_vektor_yon.py")
m_sift = modul_yukle("t_11_4", HAFTA11_DIZIN / "11.4-sift" / "sift_oznitelik.py")
m_orb = modul_yukle("t_11_5", HAFTA11_DIZIN / "11.5-orb" / "orb_oznitelik.py")


# -------------------- 11.1 Parlaklik Sepeti Testleri --------------------

@pytest.mark.parametrize("gecersiz_n", [0, -1, -5, 2, 4, 6, True, 3.5])
def test_sepet_gecersiz_n_reddedilir(gecersiz_n):
    goruntu = np.zeros((5, 5), dtype=np.uint8)
    with pytest.raises(ValueError):
        m_sepet.baskin_parlaklik_sepeti(goruntu, gecersiz_n)


def test_sepet_esitlikte_en_kucuk_id_ve_sinirlar():
    # 3x3 merkezde: ID 7 (4 piksel), ID 1 (4 piksel), ID 3 (1 piksel) -> esitlikte ID 1 -> 32
    yapi = np.array(
        [
            [224, 255, 230],
            [32, 96, 240],
            [35, 40, 63],
        ],
        dtype=np.uint8,
    )
    baskin_id, cikti = m_sepet.baskin_parlaklik_sepeti(yapi, n=3)
    assert baskin_id[1, 1] == 1
    assert cikti[1, 1] == 32

    # Sinir kopyalama (edge replication): sol-ust (0,0) etrafinda 224 dort kez kopyalanir + 255 + 230 + 32 + 96
    # ID 7 sayisi >= 6 olur -> sol-ust koseli cikti ID 7 -> 224
    assert baskin_id[0, 0] == 7
    assert cikti[0, 0] == 224


def test_sepet_n1_dogrudan_nicemleme():
    sinir_degerler = np.array([[0, 31, 32, 63, 64, 191, 223, 224, 255]], dtype=np.uint8)
    baskin_id, cikti = m_sepet.baskin_parlaklik_sepeti(sinir_degerler, n=1)
    np.testing.assert_array_equal(baskin_id, [[0, 0, 1, 1, 2, 5, 6, 7, 7]])
    np.testing.assert_array_equal(cikti, [[0, 0, 32, 32, 64, 160, 192, 224, 224]])


@pytest.mark.parametrize("n", [1, 3, 5, 7])
def test_sepet_bagimsiz_referansla_eslesir(n):
    rng = np.random.default_rng(11 + n)
    sentetik = rng.integers(0, 256, size=(29, 37), dtype=np.uint8)
    id_h, img_h = m_sepet.baskin_parlaklik_sepeti(sentetik, n=n)
    id_r, img_r = m_sepet.referans_baskin_parlaklik(sentetik, n=n)
    np.testing.assert_array_equal(id_h, id_r)
    np.testing.assert_array_equal(img_h, img_r)
    assert set(np.unique(img_h).tolist()).issubset({0, 32, 64, 96, 128, 160, 192, 224})


def test_sepet_kamera_yamasi_referansla_eslesir():
    gri, _, _ = gri_goruntu_yukle(None)
    yama = gri[100:145, 200:245]
    id_h, img_h = m_sepet.baskin_parlaklik_sepeti(yama, n=5)
    id_r, img_r = m_sepet.referans_baskin_parlaklik(yama, n=5)
    np.testing.assert_array_equal(id_h, id_r)
    np.testing.assert_array_equal(img_h, img_r)


# -------------------- 11.2 LBP Testleri --------------------

def test_lbp_referans_ve_monoton_degismezlik():
    # Merkez=50; sol-ust=60(1), ust=50(2), sag-ust=40(0), sag=55(8),
    # sag-alt=10(0), alt=49(0), sol-alt=80(64), sol=50(128) => 1+2+8+64+128 = 203
    yama = np.array(
        [
            [60, 50, 40],
            [50, 50, 55],
            [80, 49, 10],
        ],
        dtype=np.uint8,
    )
    kod = m_lbp.lbp_3x3_hesapla(yama)
    assert kod.shape == (3, 3)
    assert kod[1, 1] == 203

    # Sabit goruntude tum komsular >= merkez -> kod 255
    sabit = np.full((6, 6), 120, dtype=np.uint8)
    np.testing.assert_array_equal(m_lbp.lbp_3x3_hesapla(sabit), 255)

    # Monoton parlaklik olcekleme + kaydirma LBP kodunu degistirmez
    parlak = (yama.astype(np.uint16) * 2 + 15).astype(np.uint8)
    np.testing.assert_array_equal(m_lbp.lbp_3x3_hesapla(parlak), kod)


# -------------------- 11.3 HOG Testleri --------------------

def test_hog_vektor_boyut_ve_norm():
    gri, _, _ = gri_goruntu_yukle(None)
    sonuc = m_hog.hog_hesapla(gri, hucre_boyutu=8, blok_hucre=2, sepet_sayisi=9)
    vektor = sonuc["vektor"]
    assert sonuc["hucre_izgara"] == (64, 64)
    assert sonuc["blok_izgara"] == (63, 63)
    assert vektor.shape == (63 * 63 * 36,)
    assert vektor.dtype == np.float32
    assert np.all(np.isfinite(vektor))
    assert np.isclose(np.linalg.norm(vektor), 63.0, atol=1e-2)


def test_hog_keyfi_boyut_ve_sabit_goruntu():
    # 8'in kati olmayan kullanici boyutu
    rng = np.random.default_rng(7)
    kullanici_img = rng.integers(0, 256, size=(75, 93), dtype=np.uint8)
    sonuc = m_hog.hog_hesapla(kullanici_img)
    assert sonuc["vektor"].ndim == 1
    assert np.all(np.isfinite(sonuc["vektor"]))

    # Sabit goruntude sifir vektor, NaN yok
    sabit = np.full((32, 32), 100, dtype=np.uint8)
    sonuc_sabit = m_hog.hog_hesapla(sabit)
    np.testing.assert_array_equal(sonuc_sabit["vektor"], 0.0)


# -------------------- 11.4 SIFT ve 11.5 ORB Testleri --------------------

def test_sift_ve_orb_kamera_ve_bos_goruntu():
    gri, _, _ = gri_goruntu_yukle(None)
    s_kps, s_desc = m_sift.sift_cikar(gri)
    assert len(s_kps) > 100
    assert s_desc.shape == (len(s_kps), 128)
    assert s_desc.dtype == np.float32

    o_kps, o_desc = m_orb.orb_cikar(gri, nfeatures=500)
    assert len(o_kps) == 500
    assert o_desc.shape == (500, 32)
    assert o_desc.dtype == np.uint8

    bos = np.full((64, 64), 128, dtype=np.uint8)
    bs_kps, bs_desc = m_sift.sift_cikar(bos)
    bo_kps, bo_desc = m_orb.orb_cikar(bos)
    assert len(bs_kps) == 0 and bs_desc.shape == (0, 128)
    assert len(bo_kps) == 0 and bo_desc.shape == (0, 32)


# -------------------- Kullanici Goruntu Destegi ve CLI Testi --------------------

def test_kullanici_renkli_ve_16bit_goruntu_yukleme(tmp_path: Path):
    renkli = np.full((40, 50, 3), (30, 120, 210), dtype=np.uint8)
    renkli_yol = tmp_path / "kullanici_renkli.png"
    assert cv2.imwrite(str(renkli_yol), renkli)

    gri, bgr, _ = gri_goruntu_yukle(renkli_yol)
    assert gri.shape == (40, 50) and gri.dtype == np.uint8
    assert bgr is not None and bgr.shape == (40, 50, 3)

    gri16 = np.full((32, 32), 32768, dtype=np.uint16)
    gri16_yol = tmp_path / "kullanici_16bit.png"
    assert cv2.imwrite(str(gri16_yol), gri16)
    g16, _, _ = gri_goruntu_yukle(gri16_yol)
    assert g16.dtype == np.uint8 and int(g16[0, 0]) == 128


def test_kullanici_goruntusuyle_cli_calisiyor(tmp_path: Path):
    rng = np.random.default_rng(99)
    sahte = rng.integers(0, 256, size=(96, 96, 3), dtype=np.uint8)
    girdi = tmp_path / "ornek_renkli.jpg"
    assert cv2.imwrite(str(girdi), sahte)

    cikti_1 = tmp_path / "c1"
    proc = subprocess.run(
        [
            sys.executable,
            str(HAFTA11_DIZIN / "11.1-parlaklik-sepeti" / "parlaklik_sepeti.py"),
            "--girdi",
            str(girdi),
            "--cikti",
            str(cikti_1),
            "-n",
            "3",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "referans kontrol=BASARILI" in proc.stdout
    out_img = cv2.imread(str(cikti_1 / "parlaklik_sepeti_n3.png"), cv2.IMREAD_UNCHANGED)
    assert out_img is not None and out_img.shape == (96, 96)
    assert set(np.unique(out_img).tolist()).issubset({0, 32, 64, 96, 128, 160, 192, 224})


# -------------------- Uretilmis Ciktilar, PDF ve Baglanti Kontrolleri --------------------

def test_uretilmis_ciktilar_ve_pdf():
    p_sepet = cv2.imread(
        str(HAFTA11_DIZIN / "11.1-parlaklik-sepeti" / "cikti" / "parlaklik_sepeti_n5.png"),
        cv2.IMREAD_UNCHANGED,
    )
    assert p_sepet is not None and p_sepet.shape == (512, 512) and p_sepet.dtype == np.uint8
    assert set(np.unique(p_sepet).tolist()).issubset({0, 32, 64, 96, 128, 160, 192, 224})

    p_lbp = cv2.imread(str(HAFTA11_DIZIN / "11.2-lbp" / "cikti" / "lbp_kod_3x3.png"), cv2.IMREAD_UNCHANGED)
    assert p_lbp is not None and p_lbp.shape == (512, 512) and p_lbp.dtype == np.uint8

    hog_vek = np.load(HAFTA11_DIZIN / "11.3-hog" / "cikti" / "hog_vektor.npy")
    assert hog_vek.shape == (142884,) and hog_vek.dtype == np.float32

    sift_desc = np.load(HAFTA11_DIZIN / "11.4-sift" / "cikti" / "sift_tanimlayicilar.npy")
    assert sift_desc.ndim == 2 and sift_desc.shape[1] == 128 and sift_desc.dtype == np.float32

    orb_desc = np.load(HAFTA11_DIZIN / "11.5-orb" / "cikti" / "orb_tanimlayicilar.npy")
    assert orb_desc.shape == (500, 32) and orb_desc.dtype == np.uint8

    pdf_yol = HAFTA11_DIZIN / "11.6-karsilastirma-raporu" / "cikti" / "hafta11_raporu.pdf"
    assert pdf_yol.is_file()
    okuyucu = PdfReader(str(pdf_yol))
    assert len(okuyucu.pages) == 5


def test_makale_kaynaklari_ve_yerel_readme_baglantilari():
    rapor_md = (HAFTA11_DIZIN / "11.6-karsilastirma-raporu" / "README.md").read_text(encoding="utf-8")
    beklenen_urller = [
        "https://arxiv.org/abs/0810.2434",
        "https://doi.org/10.1007/978-3-642-15561-1_56",
        "https://doi.org/10.1109/ICCV.2011.6126544",
        "https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf",
        "https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf",
        "https://doi.org/10.1109/TPAMI.2002.1017623",
        "https://www.cs.utexas.edu/~dana/Swain1.pdf",
    ]
    for url in beklenen_urller:
        assert url in rapor_md, f"Eksik makale baglantisi: {url}"

    md_dosyalari = [
        DEPO_DIZIN / "README.md",
        HAFTA11_DIZIN / "README.md",
        HAFTA11_DIZIN / "11.1-parlaklik-sepeti" / "README.md",
        HAFTA11_DIZIN / "11.2-lbp" / "README.md",
        HAFTA11_DIZIN / "11.3-hog" / "README.md",
        HAFTA11_DIZIN / "11.4-sift" / "README.md",
        HAFTA11_DIZIN / "11.5-orb" / "README.md",
        HAFTA11_DIZIN / "11.6-karsilastirma-raporu" / "README.md",
    ]
    baglanti_deseni = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    for md in md_dosyalari:
        assert md.is_file()
        metin = md.read_text(encoding="utf-8")
        for hedef_str in baglanti_deseni.findall(metin):
            if hedef_str.startswith(("http://", "https://", "#")):
                continue
            temiz_hedef = hedef_str.split("#", 1)[0]
            cozulmus = (md.parent / temiz_hedef).resolve()
            assert cozulmus.exists(), f"Kirik baglanti ({md}): {hedef_str} -> {cozulmus}"
