from dataclasses import dataclass
import json
from pathlib import Path

import cv2

from eslestirme import kutulari_bul


@dataclass
class Iz:
    x: float
    y: float
    hiz_x: float = 0.0
    hiz_y: float = 0.0
    kayip: int = 0
    sayildi: bool = False


class Sayac:
    def __init__(self, cizgi=480, uzaklik=50, kayip_siniri=5):
        self.cizgi = cizgi
        self.uzaklik = uzaklik
        self.kayip_siniri = kayip_siniri
        self.izler = {}
        self.son_no = 0
        self.sayi = 0

    def guncelle(self, kutular):
        merkezler = [(x + w / 2, y + h / 2) for x, y, w, h, _ in kutular]
        adaylar = []
        for no, iz in self.izler.items():
            adim = iz.kayip + 1
            for i, (x, y) in enumerate(merkezler):
                dx = x - iz.x - iz.hiz_x * adim
                dy = y - iz.y - iz.hiz_y * adim
                uzaklik = (dx**2 + dy**2)**0.5
                if uzaklik <= self.uzaklik:
                    adaylar.append((uzaklik, no, i))

        eslesmeler = {}
        gorulenler = set()
        gecenler = []
        for _, no, i in sorted(adaylar):
            if i in eslesmeler or no in gorulenler:
                continue
            eslesmeler[i] = no
            gorulenler.add(no)
            iz = self.izler[no]
            x, y = merkezler[i]
            if iz.x < self.cizgi <= x and not iz.sayildi:
                iz.sayildi = True
                self.sayi += 1
                gecenler.append(i)
            iz.hiz_x = (x - iz.x) / (iz.kayip + 1)
            iz.hiz_y = (y - iz.y) / (iz.kayip + 1)
            iz.x, iz.y, iz.kayip = x, y, 0

        for no in self.izler.keys() - gorulenler:
            self.izler[no].kayip += 1
            if self.izler[no].kayip > self.kayip_siniri:
                del self.izler[no]
        for i, (x, y) in enumerate(merkezler):
            if i not in eslesmeler:
                self.son_no += 1
                self.izler[self.son_no] = Iz(x, y)
                eslesmeler[i] = self.son_no
        return eslesmeler, gecenler


def videoyu_say(yol: Path, sablon, esikler, cizgi=480, cikti=None):
    if len(esikler) != 1 and cikti is not None:
        raise ValueError("Video çıktısı için tek eşik seçin.")
    video = cv2.VideoCapture(str(yol))
    yazici = None
    try:
        basarili, kare = video.read()
        if not basarili:
            raise OSError(f"Video okunamadı: {yol}")
        h, w = kare.shape[:2]
        if not (0 < cizgi < w):
            raise ValueError(f"x={cizgi} çizgisi {w} piksellik videonun dışında.")
        if sablon.shape[0] > h or sablon.shape[1] > w or sablon.std() == 0:
            raise ValueError("Şablon video karesine sığmalı ve tek tonlu olmamalı.")
        if cikti is not None:
            cikti.parent.mkdir(parents=True, exist_ok=True)
            fps = video.get(cv2.CAP_PROP_FPS) or 25
            yazici = cv2.VideoWriter(str(cikti), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not yazici.isOpened():
                raise OSError(f"Video yazılamadı: {cikti}")

        uzaklik = max(24, max(sablon.shape) * 0.85)
        sayaclar = {esik: Sayac(cizgi, uzaklik) for esik in esikler}
        gecisler = {esik: [] for esik in esikler}
        alt_esik = min(esikler)
        en_yuksek_puan = -1.0
        kare_no = 0
        while basarili:
            gri = cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)
            harita = cv2.matchTemplate(gri, sablon, cv2.TM_CCOEFF_NORMED)
            en_yuksek_puan = max(en_yuksek_puan, cv2.minMaxLoc(harita)[1])
            adaylar = kutulari_bul(harita, sablon.shape, alt_esik)
            for esik, sayac in sayaclar.items():
                kutular = [kutu for kutu in adaylar if kutu[-1] + 1e-7 >= esik]
                kimlikler, gecenler = sayac.guncelle(kutular)
                for i in gecenler:
                    x, y, kw, kh, puan = kutular[i]
                    gecisler[esik].append((kare_no, x, y, kw, kh, round(puan, 4)))
                if yazici is not None:
                    for i, (x, y, kw, kh, _) in enumerate(kutular):
                        no = kimlikler[i]
                        renk = (20, 210, 20) if sayac.izler[no].sayildi else (60, 190, 255)
                        cv2.rectangle(kare, (x, y), (x + kw, y + kh), renk, 2)
                        cv2.putText(kare, str(no), (x, max(15, y - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 1, cv2.LINE_AA)
                    cv2.line(kare, (cizgi, 0), (cizgi, h - 1), (0, 80, 255), 2)
                    cv2.putText(kare, f"Sayac: {sayac.sayi}", (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)
            if yazici is not None:
                yazici.write(kare)
            kare_no += 1
            basarili, kare = video.read()
        return gecisler, en_yuksek_puan
    finally:
        video.release()
        if yazici is not None:
            yazici.release()


def gecisleri_karsilastir(yol: Path, gecisler):
    dogru_yol = yol.with_name(f"{yol.stem}_dogru_cevap.json")
    kare_yol = yol.with_name(f"{yol.stem}_kare_kutulari.json")
    referans = json.loads(dogru_yol.read_text(encoding="utf-8"))["gecisler"]
    kareler = json.loads(kare_yol.read_text(encoding="utf-8"))["kareler"]
    kullanilan = set()
    detaylar = []
    for kare, x, y, w, h, puan in gecisler:
        cx, cy = x + w / 2, y + h / 2
        uzakliklar = [((cx - n["merkez_xy"][0])**2 + (cy - n["merkez_xy"][1])**2, n["tur"])
                      for n in kareler[kare]]
        uzaklik, tur = min(uzakliklar, default=(float("inf"), "eşleşmedi"))
        adaylar = [(abs(r["kare"] - kare), i) for i, r in enumerate(referans)
                   if i not in kullanilan and r["tur"] == tur and abs(r["kare"] - kare) <= 3]
        sonuc = "eşleşmedi"
        dogru_kare = None
        if uzaklik <= 18**2 and adaylar:
            _, i = min(adaylar)
            kullanilan.add(i)
            sonuc, dogru_kare = tur, referans[i]["kare"]
        detaylar.append((kare, dogru_kare, sonuc, puan))
    kacirilan = [r for i, r in enumerate(referans) if i not in kullanilan and r["tur"] == "hedef"]
    return detaylar, kacirilan
