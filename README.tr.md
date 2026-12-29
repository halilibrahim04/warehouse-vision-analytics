# Warehouse Vision Analytics

[English](README.md) | **Türkçe**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Lisans: MIT](https://img.shields.io/badge/lisans-MIT-green.svg)](LICENSE)
[![Kod Stili: Ruff](https://img.shields.io/badge/kod%20stili-ruff-000000.svg)](https://docs.astral.sh/ruff/)

Depo, endüstriyel İSG (İş Sağlığı ve Güvenliği) ve perakende ortamlarındaki sabit kameralar için modüler video analitik sistemi. Üç sınıflı nesne tespiti (`person`, `forklift`, `pallet_truck`), kimlik korumalı çoklu nesne takibi (BoT-SORT / ByteTrack / CPU IoU), yapılandırılabilir Shapely poligon ROI ve yönlü çizgi sayımı, kopmaya dayanıklı bekleme süresi (dwell time) durum makinesi, homografi destekli yaya–ekipman yakın temas İSG kuralları ile NumPy/SciPy tabanlı MOT değerlendirme ve YAML ablasyon motorunu tek bir çatıda birleştirir.

---

## Görsel Demo

`AI City MTMC_Tracking_2026` (`Camera_0002`, `YOLO11m @ 1280px`, `per_class=true` BoT-SORT) üzerinde çizimli 3 sınıflı çıkarım; eş zamanlı `person` / `forklift` / `pallet_truck` takibi, yönlü giriş-çıkış kapısı (`IN/OUT`), anlık bekleme sayaçları, aktif yasak bölge ihlal uyarıları ve görünmemiş ışık/doku değişimine genelleme performansı:

| Doğrulama Sahnesi (`Warehouse_020 / Camera_0002`) | Görünmemiş Alan Değişimi (`Warehouse_021 / Camera_0002`) |
| :---: | :---: |
| ![Warehouse_020 Camera_0002 Demo](docs/assets/demo_wh020_cam0002_violation.jpg) | ![Warehouse_021 Camera_0002 Alan Değişimi Demo](docs/assets/demo_wh021_cam0002_domain_shift.jpg) |
| *Standart depo aydınlatması: 11 aktif iz, 3 sınıf, çift İSG bölge ihlali (`3.4s` ve `7.4s`), sayım kapısı.* | *Görünmemiş karanlık/sıcak ışık ve doku değişimi: 10 aktif iz, tüm 3 sınıf ve aktif İSG uyarıları korunuyor.* |

---

## Sistem Mimarisi

Tüm bileşenler birbiriyle değiştirilemez Pydantic v2 veri sözleşmeleri (`FramePacket`, `Detection`, `Track`, `ZoneConfig`, `ZoneEvent`, `DwellRecord`) ve YAML yapılandırma dosyaları üzerinden haberleşir; kamera kaynakları, poligon koordinatları, sınıf filtreleri veya eşik değerleri koda gömülmez.

```mermaid
flowchart LR
    A["Video / RTSP / Sentetik Kaynak"] --> B["Dedektör Katmanı (YOLO11 / Mock)"]
    B --> C["Takipçi Katmanı (BoT-SORT / ByteTrack / IoU)"]
    C --> D["ROI ve Çizgi Geometrisi (Shapely)"]
    D --> E["Bekleme Süresi Durum Makinesi (Grace Period)"]
    C --> F["Yakın Temas İSG Kuralı (Homografi m / Piksel)"]
    E --> G["Olay ve Rapor Yazıcılar (JSONL / CSV / Özet / MOT)"]
    F --> G
    C --> H["İsteğe Bağlı Çizim ve MP4 Yazıcı (Tembel OpenCV)"]
    C --> I["MOT Değerlendirici (HOTA / IDF1 / MOTA / IDSW)"]
```

### Temel Özellikler
- **Soyutlanmış Tespit ve Takip Katmanı:** Tembel yüklemeli (lazy import) Ultralytics YOLO11 dedektörü ve BoxMOT 26.x (`ByteTrack` / `BotSort`, sınıf bazlı kimlik izolasyonu `per_class` ve isteğe bağlı Re-ID) yanında yerel CPU geliştirme için hafif IoU takipçisi ve deterministik sentetik senaryolar.
- **Yapılandırılabilir Poligon ROI ve Yönlü Sayım:** Normalize `[0, 1]` veya piksel koordinatlı bölgeler (`restricted_safety`, `dwell_zone`, `counting_zone`) ile sınır titremesini (flapping) engelleyen histerezis destekli yönlü sayım çizgileri (`counting_line`).
- **Kopmaya Dayanıklı Bekleme Süresi Durum Makinesi:** 1–2 karelik anlık örtüşme veya tespit kopmalarında (`grace_period_sec`) bekleme süresini sıfırlamadan korur, gerçek çıkış sonrası yeniden girişte yeni oturum açar ve normal çıkış (`normal`) ile akış sonu kapanışını (`end_of_stream`) ayırır.
- **Yaya–Ekipman Yakın Temas İSG Kuralı:** `calibration.json` homografi matrisi varsa zemin düzleminde metre cinsinden, yoksa ölçek-normalize piksel oranıyla mesafe ölçer; süre eşiği, grace period ve bekleme süresi (`cooldown_sec`) ile `FORKLIFT_NEAR_MISS` olayı üretir.
- **MOT Değerlendirme ve YAML Ablasyon Motoru:** NumPy/SciPy tabanlı `HOTA` (`DetA`, `AssA`, `LocA`), `IDF1`, `MOTA` ve `IDSW` hesaplayıcısı (boş GT sınıflarını doğru yöneten sınıf kırılımı dahil) ile CUDA ısınma karelerini hariç tutan kararlı (`steady`) FPS/gecikme karşılaştırma motoru.

---

## 3 Sınıflı Eğitim ve Mozaiksiz `1280px` Kalibrasyon

### Veri Seti Hazırlığı (`AI City MTMC_Tracking_2026`)
Veri sızıntısını önlemek için zorunlu sahne bazlı ayrım ile 3 sınıflı Ultralytics YOLO formatına (`0: person`, `1: forklift`, `2: pallet_truck`) dönüştürüldü (`frame_stride=60`, `max_frames_per_video=150`, `min_box_area_px=256.0`, `max_empty_ratio=0.05`):

| Küme | Sahneler | Görsel | Toplam Kutu | `person` | `forklift` | `pallet_truck` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Eğitim (`train`)** | 11 sahne (`Warehouse_000`–`007`, `017`–`019`; 89 kamera) | `13.350` | `126.267` | `83.219` | `22.974` | `20.074` |
| **Doğrulama (`val`)** | `Warehouse_020` | `450` | `3.349` | `1.753` | `849` | `747` |
| **Görünmemiş Test** | `Warehouse_021` (ışık/doku değişimli tamamen ayrık sahne) | — | — | — | — | — |

### İki Aşamalı Eğitim ve Kalibrasyon Özeti (`YOLO11m`, 20,06M Parametre)
1. **Temel Eğitim (`configs/training/warehouse_3class.yaml`):** `YOLO11m @ 1280px`, `mosaic=0.8`, `mixup=0.05` ve alan değişimine dayanıklı güçlü renk/ölçek artırmaları (`hsv_h=0.10`, `hsv_s=0.70`, `hsv_v=0.60`, `scale=0.60`). Erken durdurma 46. epoch'ta (en iyi ağırlık 21. epoch) tetiklendiği için `close_mosaic=10` aşaması çalışmadı.
2. **Mozaiksiz Kalibrasyon (`configs/training/warehouse_3class_calibration.yaml`):** `BoxR_curve` teşhisinde `forklift` ↔ `pallet_truck` çapraz karışıklığının **`%0`** olduğu ve `1280px`'te ham `%78,1` `pallet_truck` tespit tavanının mozaik kaynaklı kalibre olmamış güven skorlarıyla baskılandığı görüldü. 12 epoch'luk mozaiksiz kalibrasyon (`mosaic=0.0`, `mixup=0.0`, `close_mosaic=0`, `scale=0.30`, `optimizer=SGD`, `lr0=0.001`, `lrf=0.05`, `warmup_epochs=1.0`, `patience=0`) tam kare güven skorlarını kalibre ederek `1280px` MOT skorlarını belirgin biçimde yükseltti. Model hem PyTorch (`best.pt`) hem ONNX (`best.onnx`, `imgsz=1280`, `opset=17`, `simplify=True`) olarak dışa aktarıldı.

| Sınıf (`Warehouse_020` Val) | Kalibrasyon Öncesi P / R | Kalibrasyon Sonrası P / R | Önceki mAP50 / mAP50-95 | Yeni mAP50 / mAP50-95 |
| :--- | :---: | :---: | :---: | :---: |
| **Genel (`all`)** | `0.926` / `0.757` | **`0.956`** / `0.754` | `0.820` / `0.594` | `0.797` / **`0.599`** |
| `person` | `0.929` / `0.871` | **`0.952`** / **`0.872`** | `0.910` / `0.757` | `0.910` / **`0.767`** |
| `forklift` | `0.953` / `0.835` | **`0.969`** / `0.821` | `0.886` / `0.638` | `0.880` / **`0.645`** |
| `pallet_truck` | `0.898` / `0.564` | **`0.947`** / **`0.568`** | `0.663` / `0.387` | `0.601` / `0.384` |

---

## Çoklu Kamera MOT Benchmark Sonuçları

Başsız (render kapalı) 24 koşuda ölçüldü (`Warehouse_020` doğrulama + görünmemiş `Warehouse_021` ışık/doku değişimi, `Camera_0000`–`Camera_0002`, kamera başı 300 kare, `warmup_frames=5`, Re-ID kapalı BoT-SORT, `track_buffer=45`, `per_class=true`, NVIDIA CUDA GPU):

### Dağıtım Profilleri (`conf=0.15`, `track_high_thresh=0.25`, `new_track_thresh=0.30`)

| Profil | Çözünürlük | 6 Kamera Makro HOTA | `WH_020` Ort. HOTA | `WH_021` (Görünmemiş) Ort. HOTA | 6 Kamera IDF1 | 6 Kamera MOTA | Kararlı FPS |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Doğruluk (Varsayılan)** | `1280px` | **`0.6901`** | `0.7224` | **`0.6579`** | **`0.7594`** | **`0.7436`** | `~13.5 FPS` |
| **Gerçek Zamanlı** | `960px` | `0.6809` | **`0.7249`** | `0.6369` | `0.7644` | `0.7417` | **`~22.8 FPS`** |

### Kamera Bazlı Karşılaştırma (`1280px` Kalibrasyon Öncesi vs Sonrası ve `960px`)

Mozaiksiz kalibrasyon, hem doğrulama hem görünmemiş alanda **6 kameranın 6'sında da `1280px` HOTA skorunu yükseltti**:

| Sahne / Kamera | `1280px` Önceki HOTA | `1280px` Yeni HOTA | Δ HOTA | `1280px` Yeni IDF1 | `1280px` Yeni MOTA | `960px` Yeni HOTA | `960px` Kararlı FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `WH_020 / Camera_0000` | `0.6788` | **`0.7057`** | `+0.0269` | `0.8076` | `0.7241` | `0.6690` | `23.49` |
| `WH_020 / Camera_0001` | `0.7590` | **`0.7613`** | `+0.0023` | `0.7585` | `0.9350` | **`0.8259`** *(0 IDSW)* | `23.30` |
| `WH_020 / Camera_0002` | `0.6660` | **`0.7001`** | `+0.0341` | `0.8053` | `0.7220` | `0.6798` | `21.24` |
| `WH_021 / Camera_0000` | `0.6202` | **`0.6372`** | `+0.0170` | `0.7443` | `0.6693` | `0.6215` | `23.35` |
| `WH_021 / Camera_0001` | `0.7276` | **`0.7279`** | `+0.0003` | `0.7522` | `0.8977` | `0.7197` | `23.78` |
| `WH_021 / Camera_0002` | `0.5930` | **`0.6085`** | `+0.0155` | `0.6883` | `0.5132` | `0.5696` | `21.91` |
| **6 Kamera Makro Ort.** | `0.6741` | **`0.6901`** | **`+0.0160`** | **`0.7594`** | **`0.7436`** | `0.6809` | **`22.85`** |

### Öne Çıkan Sınıf Bazlı Kalibrasyon Kazanımları (`1280px`)
- **`WH_020 / Camera_0002` `pallet_truck` (`1.495` GT):** HOTA `0.5458` → **`0.6181`** (`+7.23`), IDF1 `0.6151` → **`0.7237`** (`+10.86`), Recall `0.4441` → **`0.5686`** (`+12.45`), Precision `0.9953`, `0` IDSW.
- **`WH_021 / Camera_0002` `pallet_truck` (Görünmemiş Alan):** HOTA `0.5356` → **`0.5547`** (`+1.91`), Recall `0.5258` → **`0.5458`**, Precision `0.9189`, `0` IDSW.
- **`WH_020 / Camera_0000` `forklift` (`300` GT):** HOTA `0.4446` → **`0.5857`** (`+14.11`), IDF1 `0.4444` → **`0.7351`** (`+29.07`).
- **`WH_020 / Camera_0002` `forklift` (`1.132` GT):** HOTA `0.7544` → **`0.7686`**, Recall `0.8631` → **`0.8966`**, IDF1 **`0.9056`**.
- **`WH_020 / Camera_0002` `person` (`1.744` GT):** HOTA `0.6897` → **`0.7142`**, Recall `0.7339` → **`0.7706`**, Precision `0.9868`.

---

## Depo Yapısı

```text
├── configs/
│   ├── default_warehouse.yaml                # Standart depo ROI + dwell + kapı yapılandırması
│   ├── safety_factory.yaml                   # Fabrika yasak bölge İSG yapılandırması
│   ├── retail_dwell.yaml                     # Perakende raf/kasa bekleme süresi senaryosu
│   ├── synthetic_demo.yaml                   # GPU gerektirmeyen sentetik duman testi
│   ├── warehouse_020_3class.yaml             # 3 sınıflı kalibre çıkarım + yakın temas İSG
│   ├── warehouse_026_3class.yaml             # Warehouse_026 için 3 sınıflı çıkarım ayarları
│   ├── benchmarks/                           # YAML ablasyon ve çoklu kamera tarama şemaları
│   └── training/                             # 3 sınıflı eğitim ve mozaiksiz kalibrasyon ayarları
├── docs/assets/                              # Çizimli demo ekran görüntüleri
├── notebooks/
│   ├── colab_runner.ipynb                    # İnce Colab GPU çıkarım ve benchmark çalıştırıcısı
│   └── colab_train.ipynb                     # İnce Colab GPU veri önbelleği ve eğitim çalıştırıcısı
├── src/
│   ├── cli/                                  # `python -m src.cli.*` uyumluluk giriş noktaları
│   └── warehouse_vision/
│       ├── analytics/                        # Bekleme süresi, sayım, yakın temas İSG ve motor
│       ├── config/                           # Ortam değişkeni destekli YAML yükleyici
│       ├── contracts/                        # Değiştirilemez Pydantic v2 veri sözleşmeleri
│       ├── detectors/                        # Dedektör arayüzü, YOLO11 ve mock adaptörleri
│       ├── evaluation/                       # AI City / MOT GT okuyucu, HOTA/IDF1/MOTA, benchmark
│       ├── geometry/                         # Shapely poligon ROI ve yönlü çizgi motoru
│       ├── io/                               # Video/RTSP/sentetik kaynak ve MP4 yazıcı
│       ├── pipeline/                         # Uçtan uca PipelineRunner ve çalışma zamanı ayarları
│       ├── presentation/                     # Tembel OpenCV çizim katmanı
│       ├── reporting/                        # JSONL/CSV/MOT/summary.json yazıcılar ve gecikme
│       ├── synthetic/                        # Deterministik CPU test senaryoları
│       ├── trackers/                         # Takipçi arayüzü, CPU IoU ve BoxMOT 26 adaptörü
│       └── training/                         # AI City -> YOLO dönüştürücü, indirici, eğitim, log
└── tests/                                    # 105 adet CPU üzerinde çalışan birim/entegrasyon testi
```

---

## Kurulum ve Hızlı Başlangıç

### 1. Yerel CPU Ortamı (Geliştirme, Testler ve Sentetik Doğrulama)
Python `3.11+` gerektirir:

```bash
python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1

pip install -e ".[dev]"
```

GPU veya harici video gerektirmeden uçtan uca sentetik akışı (tespit → IoU takibi → poligon ROI ihlali → grace-period bekleme süresi → JSONL/CSV/summary çıktıları) doğrulayın:

```bash
warehouse-vision validate-config --config configs/synthetic_demo.yaml
warehouse-vision synthetic-check --config configs/synthetic_demo.yaml
```

### 2. GPU Ortamı (Ultralytics YOLO11 + BoxMOT 26.x)
`[vision]` opsiyonel bağımlılık grubu, Colab veya CUDA kapsayıcılarındaki mevcut GPU destekli `torch`/`torchvision` kurulumunu bozmamak için PyTorch sürümünü sabitlemez:

```bash
pip install --upgrade-strategy only-if-needed -e ".[vision]"
```

---

## CLI Kullanım Kılavuzu

Tüm komutlar `warehouse-vision <komut>` (veya `python -m warehouse_vision.cli <komut>`) üzerinden çalışır:

```bash
# Video veya RTSP akışı üzerinde çıkarım, isteğe bağlı GT değerlendirmesi ve çizimli MP4 üretimi
warehouse-vision run \
  --config configs/warehouse_020_3class.yaml \
  --source data/MTMC_Tracking_2026/val/Warehouse_020/videos/Camera_0002.mp4 \
  --camera-id Camera_0002 \
  --ground-truth data/MTMC_Tracking_2026/val/Warehouse_020/ground_truth.json \
  --device cuda \
  --render-video \
  --out outputs/wh020_cam0002

# Kaydedilmiş MOTChallenge tahminlerini AI City JSON veya MOTChallenge TXT ile değerlendirme
warehouse-vision evaluate \
  --ground-truth data/MTMC_Tracking_2026/val/Warehouse_020/ground_truth.json \
  --pred-path outputs/wh020_cam0002/tracks_mot.txt \
  --camera-id Camera_0002 \
  --out outputs/wh020_cam0002/metrics.json

# Başsız çoklu kamera YAML ablasyon / benchmark taraması
warehouse-vision benchmark \
  --sweep-config configs/benchmarks/warehouse_3class_eval.yaml \
  --data-root data/aicity \
  --device cuda \
  --max-frames 300 \
  --out outputs/benchmarks/warehouse_3class_eval

# AI City sahnelerinden 3 sınıflı YOLO veri seti oluşturma
warehouse-vision prepare-dataset \
  --config configs/training/warehouse_3class.yaml \
  --raw-root /content/raw_aicity \
  --out /content/datasets/warehouse_3class

# Temel eğitim veya mozaiksiz 1280px kalibrasyon (--resume ve --checkpoint-sync-dir destekli)
warehouse-vision train \
  --config configs/training/warehouse_3class_calibration.yaml \
  --dataset-yaml /content/datasets/warehouse_3class/dataset.yaml \
  --device 0 \
  --export-onnx \
  --out outputs/training/calib
```

### Colab GPU Akışları
- **`notebooks/colab_runner.ipynb`:** Uzak GPU çıkarımı, çizimli video üretimi ve Bölüm 7 çoklu kamera benchmark taraması (`warehouse_3class_eval.yaml` / `warehouse_ablation.yaml`).
- **`notebooks/colab_train.ipynb`:** Drive `.tar` veri önbelleği, seçici 89 kamera indirme, her epoch sonu atomic checkpoint senkronizasyonu, `--resume` ile devam ve `calibration_1280_nomosaic` / `full_1280` eğitim profilleri.

---

## Test ve Kalite Kapıları

105 birim ve entegrasyon testinin tamamı yerel CPU ortamında harici video veya GPU olmadan çalışır:

```bash
ruff check .
ruff format --check .
pytest -v
```

---

## Bilinen Kısıtlar ve Mühendislik Kapsamı

- **Sim-to-Real (Sentetik → Gerçek Kamera) Boşluğu:** Model ağırlıkları yalnızca sentetik `AI City MTMC_Tracking_2026` depo sekanslarıyla eğitildi. Gerçek fabrika/depo CCTV kameralarına (hareket bulanıklığı, gerçek gece/IR aydınlatması, farklı forklift modelleri) geçişte hedef tesisten 300–500 etiketli gerçek kare ile alan adaptasyonu ince ayarı gerekir.
- **Uzak Alçak Ekipman ve Ağır Örtüşme:** Uzak koridorlardaki alçak profilli çatallar nedeniyle `pallet_truck` Recall değeri `%95–99` Precision yanında `%55–57` bandındadır; görünmemiş ışık altındaki ağır örtüşmeli koridor sonu forkliftlerde (`Warehouse_021 / Camera_0000`) Recall `%34` seviyesindedir.
- **Çalışma Zamanı Kapsamı:** Bu sürüm çekirdek video analitik motoruna, eğitim/kalibrasyon hattına ve tekrarlanabilir değerlendirme altyapısına odaklanır. ONNXRuntime/TensorRT adaptörü, 7/24 RTSP izleme servisi, SQLite/Webhook alarm arka ucu ve tarayıcı tabanlı etkileşimli ROI çizim paneli canlı saha dağıtımı için sıradaki doğal uzantılardır.

---

## Lisans

[MIT Lisansı](LICENSE) altında yayımlanmıştır.
