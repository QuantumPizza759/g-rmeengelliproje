#!/usr/bin/env python3
"""
Görme engelliler için akıllı yardımcı - v3
Raspberry Pi 5 + Logitech C270 + YOLOv8 + espeak-ng (Türkçe) + Bluetooth kulaklık

v2'den farklar:
  * Ekran/pencere yok (SSH ve otomatik başlatma için). OpenCV GUI hatası bitti.
  * 45+ nesne sınıfı, türe göre öncelik (araç > engel > eşya).
  * Mesafe: zemindeki nesneler için YER GEOMETRİSİ (kamera yüksekliği + eğim),
    diğerleri için boy tahmini. Kalibrasyon tek komutla.
  * Yön: açıya göre 5 bölge + "yolunuzda" (yürüyüş koridoru) kavramı.
  * Basit izleme: aynı nesneyi sürekli tekrarlamaz, yaklaşırsa tekrar uyarır.
  * Acil durum ("Dur!" / "Dikkat!") konuşmayı keser.
  * Kamera ayrı iş parçacığında okunur (gecikmeli kare sorunu yok).

Kullanım:
  python3 akilli_yardimci_v3.py                      # normal çalışma
  python3 akilli_yardimci_v3.py --ayrinti            # terminale tespit/mesafe detayı
  python3 akilli_yardimci_v3.py --kaydet             # 3 sn'de bir kayitlar/ klasörüne foto
  python3 akilli_yardimci_v3.py --kalibre 4 1.75     # kişi 4 m'de, boyu 1.75 m
  python3 akilli_yardimci_v3.py --yukseklik 1.25     # kamera yerden yüksekliği (m)
Çıkış: Ctrl+C
"""
import sys
import json
import math
import time
import shutil
import signal
import statistics
import subprocess
import threading
from collections import deque
from pathlib import Path

import cv2
from ultralytics import YOLO


# =====================================================================
#  AYARLAR
# =====================================================================
def arg_deger(ad, varsayilan=None):
    if ad in sys.argv:
        i = sys.argv.index(ad)
        if i + 1 < len(sys.argv) and not sys.argv[i + 1].startswith("--"):
            return float(sys.argv[i + 1])
    return varsayilan


AYRINTI = "--ayrinti" in sys.argv
KAYDET = "--kaydet" in sys.argv
KAL_MESAFE = KAL_BOY = None
if "--kalibre" in sys.argv:
    _i = sys.argv.index("--kalibre")
    KAL_MESAFE = float(sys.argv[_i + 1])
    KAL_BOY = 1.70
    if len(sys.argv) > _i + 2 and not sys.argv[_i + 2].startswith("--"):
        KAL_BOY = float(sys.argv[_i + 2])

MODEL_ADI = "yolov8n.pt"   # daha doğru ama yavaş: "yolov8s.pt"
KAMERA_NO = 0
IMGSZ = 416                # yavaşsa 320, küçük nesneler kaçıyorsa 480

# --- Kamera geometrisi (kalibrasyon bunları günceller) ---
KAMERA_YUKSEKLIK_M = arg_deger("--yukseklik", 1.30)  # yerden yükseklik, göğüs ~1.2-1.4
EGIM_DERECE = 15.0         # kameranın yere doğru eğimi (aşağı = pozitif)
F_PIKSEL = 690.0           # C270 (60° çapraz görüş) için 640x480'de teorik değer
F_GENISLIK = 640
KALIBRASYON_DOSYASI = Path(__file__).with_name("kalibrasyon_v3.json")

# --- Davranış ---
ONAY_KARE = 2              # bir nesne kaç ardışık karede görülünce duyurulsun
TEKRAR_SN = 10.0           # aynı nesne için en geç şu kadar sn'de bir tekrar
YAKLASMA_M = 0.7           # bu kadar yaklaşırsa erken tekrar uyar
YOL_YARI_GENISLIK_M = 0.45 # yürüyüş koridoru: merkezden sağa/sola
IZ_OMRU_SN = 3.0           # görünmeyen iz ne kadar hatırlansın
GENEL_BEKLEME_SN = 1.2     # iki konuşma arası minimum süre
BT_KONTROL_SN = 10.0
YOL_TEMIZ_MESAJI = True

# Duyuru uzaklık sınırı (m) ve minimum güven, türe göre
MAKS_DUYURU = {"arac": 8.0, "engel": 5.0, "esya": 2.5, "levha": 99.0}
GUVEN_ESIGI = {"arac": 0.45, "engel": 0.45, "esya": 0.55, "levha": 0.50}

# =====================================================================
#  NESNE KATALOĞU
#  "ad": (Türkçe, tür, gerçek_boy_m, zemin_nesnesi_mi)
#  tür: arac / engel / esya / levha
#  zemin_nesnesi_mi: yerde duran şey (mesafe yer geometrisiyle hesaplanır)
#  Eklemek için sadece yeni satır yazın (YOLO COCO 80 sınıf adlarıyla).
# =====================================================================
SINIFLAR = {
    "person":        ("insan", "engel", 1.70, True),
    "bicycle":       ("bisiklet", "arac", 1.00, True),
    "car":           ("araba", "arac", 1.50, True),
    "motorcycle":    ("motosiklet", "arac", 1.20, True),
    "bus":           ("otobüs", "arac", 3.00, True),
    "train":         ("tren", "arac", 3.50, True),
    "truck":         ("kamyon", "arac", 3.00, True),
    "traffic light": ("trafik ışığı", "levha", None, False),
    "stop sign":     ("dur levhası", "levha", None, False),
    "fire hydrant":  ("yangın musluğu", "engel", 0.70, True),
    "parking meter": ("park sayacı", "engel", 1.20, True),
    "bench":         ("bank", "engel", 0.85, True),
    "cat":           ("kedi", "engel", 0.28, True),
    "dog":           ("köpek", "engel", 0.50, True),
    "horse":         ("at", "engel", 1.60, True),
    "cow":           ("inek", "engel", 1.40, True),
    "sheep":         ("koyun", "engel", 0.90, True),
    "suitcase":      ("bavul", "engel", 0.65, True),
    "chair":         ("sandalye", "engel", 0.90, True),
    "couch":         ("koltuk", "engel", 0.85, True),
    "potted plant":  ("saksı bitkisi", "engel", 0.50, True),
    "bed":           ("yatak", "engel", 0.55, True),
    "dining table":  ("masa", "engel", 0.75, True),
    "toilet":        ("klozet", "engel", 0.40, True),
    "refrigerator":  ("buzdolabı", "engel", 1.70, True),
    "backpack":      ("sırt çantası", "esya", 0.45, False),
    "umbrella":      ("şemsiye", "esya", 0.90, False),
    "handbag":       ("el çantası", "esya", 0.30, False),
    "bottle":        ("şişe", "esya", 0.25, False),
    "wine glass":    ("kadeh", "esya", 0.20, False),
    "cup":           ("bardak", "esya", 0.10, False),
    "bowl":          ("kase", "esya", 0.08, False),
    "knife":         ("bıçak", "esya", 0.25, False),
    "scissors":      ("makas", "esya", 0.18, False),
    "tv":            ("televizyon", "esya", 0.50, False),
    "laptop":        ("bilgisayar", "esya", 0.25, False),
    "cell phone":    ("telefon", "esya", 0.15, False),
    "remote":        ("kumanda", "esya", 0.18, False),
    "microwave":     ("mikrodalga fırın", "esya", 0.30, False),
    "oven":          ("fırın", "esya", 0.60, False),
    "toaster":       ("ekmek kızartma makinesi", "esya", 0.20, False),
    "sink":          ("lavabo", "esya", 0.25, False),
    "book":          ("kitap", "esya", 0.24, False),
    "clock":         ("saat", "esya", 0.30, False),
    "vase":          ("vazo", "esya", 0.30, False),
    "teddy bear":    ("oyuncak ayı", "esya", 0.30, False),
}

SAYILAR = ["sıfır", "bir", "iki", "üç", "dört", "beş", "altı", "yedi", "sekiz", "dokuz", "on"]


# =====================================================================
#  SES + BLUETOOTH
# =====================================================================
_konusma = None   # paplay süreci (konuşma bitti mi buna bakılır)
_espeak = None    # espeak-ng süreci


def bluetooth_ayarla():
    """Bağlı Bluetooth kulaklık varsa varsayılan ses çıkışı yapar."""
    try:
        cikti = subprocess.run(
            ["pactl", "list", "short", "sinks"],
            capture_output=True, text=True, timeout=5,
        ).stdout
        for satir in cikti.splitlines():
            parca = satir.split()
            if len(parca) > 1 and "bluez" in parca[1]:
                subprocess.run(["pactl", "set-default-sink", parca[1]], timeout=5)
                return True
    except Exception as e:
        print("Bluetooth kontrolü yapılamadı:", e, flush=True)
    return False


def mesgul_mu():
    return _konusma is not None and _konusma.poll() is None


def konus(metin, acil=False):
    """Konuşma sürüyorsa yenisini başlatmaz. acil=True ise mevcut konuşmayı keser."""
    global _konusma, _espeak
    if mesgul_mu():
        if not acil:
            return False
        for p in (_espeak, _konusma):
            try:
                p.terminate()
            except Exception:
                pass
    print("SES:", metin, flush=True)
    try:
        if shutil.which("paplay"):
            # Başındaki virgüller Bluetooth kulaklığın ilk kelimeyi yutmasını azaltır
            _espeak = subprocess.Popen(
                ["espeak-ng", "-v", "tr", "-s", "155", "--stdout", ", , " + metin],
                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )
            _konusma = subprocess.Popen(
                ["paplay"], stdin=_espeak.stdout,
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            _espeak.stdout.close()
        else:
            _espeak = None
            _konusma = subprocess.Popen(
                ["espeak-ng", "-v", "tr", "-s", "155", metin],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
    except Exception as e:
        print("Ses hatası:", e, flush=True)
        return False
    return True


def bekle_konusma():
    while mesgul_mu():
        time.sleep(0.1)


# =====================================================================
#  GEOMETRİ / METİN
# =====================================================================
def mesafe_metni(m):
    if m < 0.75:
        return "yarım metre"
    y = round(m * 2) / 2 if m < 3 else round(m)
    y = min(y, 10)
    tam = int(y)
    if y == tam:
        return f"{SAYILAR[tam]} metre"
    return f"{SAYILAR[tam]} buçuk metre"


def yon_metni(aci):
    if aci < -18:
        return "solunuzda"
    if aci < -6:
        return "hafif solunuzda"
    if aci <= 6:
        return "karşınızda"
    if aci <= 18:
        return "hafif sağınızda"
    return "sağınızda"


def zemin_mesafe(y_alt, h, f, yuk, egim_rad):
    """Zemine basan bir noktanın (nesnenin alt kenarı) yatay uzaklığı."""
    phi = egim_rad + math.atan((y_alt - h / 2) / f)  # ışının ufuk altındaki açısı
    if phi < math.radians(1.0):
        return None
    d = yuk / math.tan(phi)
    return d if d <= 15 else None


def olc(ad, x1, y1, x2, y2, w, h, f):
    """Dönüş: (mesafe_m, yöntem, çok_yakın_mı)"""
    _, _, boy, zemin = SINIFLAR[ad]
    egim = math.radians(EGIM_DERECE)
    alt_kesik = y2 > h - 3
    ust_kesik = y1 < 3
    d = None
    yontem = None
    yakin = False

    if zemin:
        if alt_kesik:
            # Ayakları/altı kadraj dışında: nesne görünür zeminden daha yakın
            yakin = True
            d = zemin_mesafe(h, h, f, KAMERA_YUKSEKLIK_M, egim)
            yontem = "yakin"
        else:
            d = zemin_mesafe(y2, h, f, KAMERA_YUKSEKLIK_M, egim)
            if d is not None:
                yontem = "zemin"
    if d is None and not yakin and boy and not (alt_kesik or ust_kesik):
        d = boy * f / max(1.0, (y2 - y1))
        yontem = "boy"
    return d, yontem, yakin


# =====================================================================
#  KALİBRASYON
# =====================================================================
def kalibrasyon_yukle():
    global F_PIKSEL, F_GENISLIK, KAMERA_YUKSEKLIK_M, EGIM_DERECE
    if KALIBRASYON_DOSYASI.exists():
        try:
            v = json.loads(KALIBRASYON_DOSYASI.read_text())
            F_PIKSEL = float(v["F"])
            F_GENISLIK = int(v["genislik"])
            EGIM_DERECE = float(v["egim"])
            if "--yukseklik" not in sys.argv:
                KAMERA_YUKSEKLIK_M = float(v["yukseklik"])
            print(f"Kalibrasyon yüklendi: F={F_PIKSEL:.0f}, yükseklik={KAMERA_YUKSEKLIK_M:.2f} m, "
                  f"eğim={EGIM_DERECE:.1f}°", flush=True)
            return
        except Exception as e:
            print("Kalibrasyon dosyası okunamadı:", e, flush=True)
    print(f"Kalibrasyon YOK: varsayılan F={F_PIKSEL:.0f}, yükseklik={KAMERA_YUKSEKLIK_M:.2f} m, "
          f"eğim={EGIM_DERECE:.0f}° (mesafeler yaklaşık olur)", flush=True)


def kalibre_et(kamera, model):
    """Kişi KAL_MESAFE metrede (yer üzerinde, kameradan yatay) baştan ayağa görünür."""
    global F_PIKSEL, F_GENISLIK, EGIM_DERECE
    konus(f"Kalibrasyon başlıyor. Kameradan {mesafe_metni(KAL_MESAFE)} uzakta, "
          "baştan ayağa görünecek şekilde durun. Beş saniye sonra ölçüm başlayacak.")
    bekle_konusma()
    time.sleep(5)
    konus("Ölçüm başladı. Kıpırdamayın.")

    kisi_id = [i for i, n in model.names.items() if n == "person"]
    y2_listesi, f_listesi = [], []
    w_son, h_son = 640, 480
    son_sayac = -1
    bitis = time.time() + 8
    while time.time() < bitis:
        sayac, kare = kamera.al()
        if kare is None or sayac == son_sayac:
            time.sleep(0.01)
            continue
        son_sayac = sayac
        h_son, w_son = kare.shape[:2]
        s = model(kare, imgsz=IMGSZ, conf=0.5, classes=kisi_id, verbose=False)[0]
        en = None
        for k in s.boxes:
            x1, y1, x2, y2 = [float(v) for v in k.xyxy[0].tolist()]
            if en is None or (y2 - y1) > (en[3] - en[1]):
                en = (x1, y1, x2, y2)
        if en is None:
            continue
        _, y1, _, y2 = en
        if y2 < h_son - 3:                       # ayaklar görünüyor
            y2_listesi.append(y2)
            if y1 > 3:                           # baş da görünüyor
                f_listesi.append((y2 - y1) * KAL_MESAFE / KAL_BOY)

    if len(y2_listesi) < 5:
        print("Kalibrasyon BAŞARISIZ: yeterli ölçüm yok (ayaklar/kişi görünmedi).", flush=True)
        bekle_konusma()
        konus("Kalibrasyon başarısız. Ayaklarınız görünmüyor, biraz uzaklaşın.")
        bekle_konusma()
        return

    if len(f_listesi) >= 5:
        f_kal = statistics.median(f_listesi)
        f_notu = "ölçüldü"
    else:
        f_kal = F_PIKSEL * w_son / F_GENISLIK
        f_notu = "baş görünmedi, teorik değer kullanıldı (daha uzaktan tekrar deneyin)"

    y2_med = statistics.median(y2_listesi)
    phi = math.atan(KAMERA_YUKSEKLIK_M / KAL_MESAFE)
    rel = math.atan((y2_med - h_son / 2) / f_kal)
    egim = math.degrees(phi - rel)

    kontrol = zemin_mesafe(y2_med, h_son, f_kal, KAMERA_YUKSEKLIK_M, math.radians(egim))
    KALIBRASYON_DOSYASI.write_text(json.dumps({
        "F": f_kal, "genislik": w_son,
        "yukseklik": KAMERA_YUKSEKLIK_M, "egim": egim,
    }))
    print(f"Kalibrasyon KAYDEDİLDİ -> {KALIBRASYON_DOSYASI}", flush=True)
    print(f"  F = {f_kal:.0f} px ({f_notu})", flush=True)
    print(f"  Kamera yüksekliği = {KAMERA_YUKSEKLIK_M:.2f} m (sizin verdiğiniz)", flush=True)
    print(f"  Eğim = {egim:.1f}° aşağı", flush=True)
    print(f"  Kontrol: aynı konum için hesaplanan mesafe = {kontrol:.2f} m (gerçek {KAL_MESAFE} m)", flush=True)
    bekle_konusma()
    konus("Kalibrasyon tamamlandı.")
    bekle_konusma()


# =====================================================================
#  KAMERA (ayrı iş parçacığı: hep en son kareyi verir)
# =====================================================================
class Kamera:
    def __init__(self, no):
        self.cap = cv2.VideoCapture(no, cv2.CAP_V4L2)
        mjpg = ord("M") | (ord("J") << 8) | (ord("P") << 16) | (ord("G") << 24)
        self.cap.set(cv2.CAP_PROP_FOURCC, mjpg)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.kilit = threading.Lock()
        self.kare = None
        self.sayac = 0
        self.son_zaman = time.time()
        self.calisiyor = True
        threading.Thread(target=self._oku, daemon=True).start()

    def acik_mi(self):
        return self.cap.isOpened()

    def _oku(self):
        while self.calisiyor:
            ok, kare = self.cap.read()
            if ok:
                with self.kilit:
                    self.kare = kare
                    self.sayac += 1
                    self.son_zaman = time.time()
            else:
                time.sleep(0.05)

    def al(self):
        with self.kilit:
            return self.sayac, self.kare

    def durdur(self):
        self.calisiyor = False
        time.sleep(0.1)
        self.cap.release()


# =====================================================================
#  BASİT İZLEME (aynı nesneyi kareler arasında takip eder)
# =====================================================================
class Iz:
    _sayac = 0

    def __init__(self, ad, simdi):
        Iz._sayac += 1
        self.id = Iz._sayac
        self.ad = ad
        self.cx = self.cy = 0.0
        self.mesafeler = deque(maxlen=5)
        self.gorulme = 0
        self.son_gorulme = simdi
        self.son_anons = 0.0
        self.son_anons_mesafe = None
        self.son_bolge = None
        self.bilgi = None

    def guncelle(self, t, simdi):
        if simdi - self.son_gorulme > 0.8:
            self.gorulme = 0
        self.gorulme += 1
        self.son_gorulme = simdi
        self.cx, self.cy = t["cx"], t["cy"]
        self.bilgi = t
        if t["yakin"]:
            self.mesafeler.clear()
        elif t["d"] is not None:
            self.mesafeler.append(t["d"])

    def mesafe(self):
        if self.bilgi["yakin"]:
            return self.bilgi["d"]
        if self.mesafeler:
            return statistics.median(self.mesafeler)
        return None


def eslestir(izler, tespitler, simdi, w):
    kullanilan = set()
    for t in tespitler:
        en_iyi, en_d = None, 0.2 * w
        for iz in izler:
            if iz.id in kullanilan or iz.ad != t["ad"]:
                continue
            d = math.hypot(iz.cx - t["cx"], iz.cy - t["cy"])
            if d < en_d:
                en_iyi, en_d = iz, d
        if en_iyi is None:
            en_iyi = Iz(t["ad"], simdi)
            izler.append(en_iyi)
        kullanilan.add(en_iyi.id)
        en_iyi.guncelle(t, simdi)
    izler[:] = [iz for iz in izler if simdi - iz.son_gorulme < IZ_OMRU_SN]


# =====================================================================
#  ANA PROGRAM
# =====================================================================
def cik(sig, frm):
    raise KeyboardInterrupt


def main():
    signal.signal(signal.SIGTERM, cik)
    kalibrasyon_yukle()
    print("Model yükleniyor...", flush=True)
    model = YOLO(MODEL_ADI)
    sinif_idler = [i for i, n in model.names.items() if n in SINIFLAR]

    kamera = Kamera(KAMERA_NO)
    if not kamera.acik_mi():
        print("Kamera açılamadı! KAMERA_NO değerini değiştirin (0/1).", flush=True)
        sys.exit(1)

    bt_ok = bluetooth_ayarla()
    son_bt = time.time()
    print("Bluetooth kulaklık:", "bağlı" if bt_ok else "YOK (varsayılan çıkış kullanılıyor)", flush=True)

    try:
        if KAL_MESAFE is not None:
            kalibre_et(kamera, model)
            return

        konus("Sistem hazır")
        print("Başladı. Çıkmak için Ctrl+C", flush=True)

        izler = []
        son_sayac = -1
        son_genel = 0.0
        son_kamera_uyari = 0.0
        yol_son = 0.0
        yol_bayrak = False
        son_kayit = 0.0
        kare_say, fps_t0 = 0, time.time()
        if KAYDET:
            Path("kayitlar").mkdir(exist_ok=True)

        while True:
            simdi = time.time()
            sayac, kare = kamera.al()
            if kare is None or sayac == son_sayac:
                if simdi - kamera.son_zaman > 5 and simdi - son_kamera_uyari > 15:
                    konus("Kamera görüntüsü alınamıyor")
                    son_kamera_uyari = simdi
                time.sleep(0.01)
                continue
            son_sayac = sayac
            h, w = kare.shape[:2]
            f = F_PIKSEL * w / F_GENISLIK

            # --- Bluetooth kopup bağlandıysa otomatik yakala ---
            if simdi - son_bt > BT_KONTROL_SN:
                son_bt = simdi
                yeni = bluetooth_ayarla()
                if yeni and not bt_ok:
                    konus("Kulaklık bağlandı")
                bt_ok = yeni

            # --- Tespit ---
            sonuc = model(kare, imgsz=IMGSZ, conf=0.35, classes=sinif_idler, verbose=False)[0]
            tespitler = []
            for kutu in sonuc.boxes:
                ad = model.names[int(kutu.cls[0])]
                tr, tur, _, _ = SINIFLAR[ad]
                guven = float(kutu.conf[0])
                if guven < GUVEN_ESIGI[tur]:
                    continue
                x1, y1, x2, y2 = [float(v) for v in kutu.xyxy[0].tolist()]
                d, yontem, yakin = olc(ad, x1, y1, x2, y2, w, h, f)
                tespitler.append({
                    "ad": ad, "guven": guven, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "cx": (x1 + x2) / 2, "cy": (y1 + y2) / 2,
                    "d": d, "yontem": yontem, "yakin": yakin,
                })

            eslestir(izler, tespitler, simdi, w)

            # --- Aday uyarıları hesapla ---
            adaylar = []
            yolda_engel = False
            for iz in izler:
                if iz.son_gorulme != simdi:
                    continue
                b = iz.bilgi
                tr, tur, _, _ = SINIFLAR[iz.ad]
                d = iz.mesafe()
                if d is not None and d > MAKS_DUYURU[tur]:
                    continue
                if d is None and tur == "esya":
                    continue

                cx0 = w / 2
                aci = math.degrees(math.atan((iz.cx - cx0) / f))
                if d is not None:
                    sol = (b["x1"] - cx0) / f * d
                    sag = (b["x2"] - cx0) / f * d
                    yolda = sol < YOL_YARI_GENISLIK_M and sag > -YOL_YARI_GENISLIK_M
                else:
                    yolda = abs(aci) < 8
                yon = "yolunuzda" if yolda else yon_metni(aci)

                acil = 0
                if tur in ("engel", "arac"):
                    if b["yakin"] and yolda:
                        acil = 3
                    elif d is not None:
                        if yolda and d < 1.0:
                            acil = 3
                        elif yolda and d < 2.0:
                            acil = 2
                        elif tur == "arac" and d < 6.0:
                            acil = 2
                    if yolda and (b["yakin"] or (d is not None and d < 3.5)):
                        yolda_engel = True

                if iz.gorulme < ONAY_KARE:
                    continue

                gecen = simdi - iz.son_anons
                ilk = iz.son_anons == 0.0
                yaklasti = (iz.son_anons_mesafe is not None and d is not None
                            and d < iz.son_anons_mesafe - YAKLASMA_M)
                kosul = (ilk or gecen > TEKRAR_SN
                         or (yaklasti and gecen > 1.5)
                         or (iz.son_bolge != yon and gecen > 4)
                         or (acil >= 3 and gecen > 3))
                if not kosul:
                    continue

                parca = [tr, yon]
                if b["yakin"]:
                    parca.append("çok yakın")
                elif d is not None:
                    parca.append(mesafe_metni(d))
                cumle = ", ".join(parca)
                if acil >= 3:
                    cumle = "Dur! " + cumle
                elif acil == 2:
                    cumle = "Dikkat! " + cumle
                adaylar.append((acil, d if d is not None else 99.0, iz, cumle, yon, d))

            # --- Konuş: önce en acil, sonra en yakın; en fazla 2 nesne ---
            if adaylar and simdi - son_genel > GENEL_BEKLEME_SN:
                adaylar.sort(key=lambda a: (-a[0], a[1]))
                secilen = [adaylar[0]] if adaylar[0][0] >= 3 else adaylar[:2]
                metin = ". ".join(a[3] for a in secilen)
                if konus(metin, acil=(adaylar[0][0] >= 3)):
                    son_genel = simdi
                    for _, _, iz, _, yon, d in secilen:
                        iz.son_anons = simdi
                        iz.son_anons_mesafe = d
                        iz.son_bolge = yon

            # --- "Önüm temiz" bildirimi (sadece engel kalktıktan sonra) ---
            if yolda_engel:
                yol_son = simdi
                yol_bayrak = True
            elif YOL_TEMIZ_MESAJI and yol_bayrak and simdi - yol_son > 3:
                if konus("Önünüzde tanıdığım bir engel kalmadı"):
                    yol_bayrak = False

            # --- Hata ayıklama çıktıları ---
            if AYRINTI:
                for t in tespitler:
                    dm = f"{t['d']:.2f} m" if t["d"] is not None else "-"
                    aci = math.degrees(math.atan((t["cx"] - w / 2) / f))
                    print(f"  {t['ad']:<14} güven={t['guven']:.2f} yöntem={str(t['yontem']):<5} "
                          f"mesafe={dm:<8} açı={aci:+.0f}°", flush=True)
                kare_say += 1
                if kare_say % 30 == 0:
                    print(f"[FPS ~ {30 / (time.time() - fps_t0):.1f}]", flush=True)
                    fps_t0 = time.time()

            if KAYDET and simdi - son_kayit > 3 and tespitler:
                son_kayit = simdi
                img = sonuc.plot()
                for t in tespitler:
                    if t["d"] is not None:
                        cv2.putText(img, f"{t['d']:.1f}m", (int(t["x1"]), max(15, int(t["y1"]) - 6)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                cv2.imwrite(f"kayitlar/{int(simdi)}.jpg", img)

    except KeyboardInterrupt:
        pass
    finally:
        kamera.durdur()
        print("Kapatıldı.", flush=True)


if __name__ == "__main__":
    main()
