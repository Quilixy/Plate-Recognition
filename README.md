# Türk Plaka Tanıma: YOLO11n vs RT-DETR + Klasik Görüntü İşleme ile OCR

Trakya Üniversitesi — Sayısal Görüntü İşleme dersi projesi (2. sürüm).

Sistem, görüntüde plakayı derin öğrenme modeliyle (YOLO11n veya RT-DETR-L) bulur,
videoda ByteTrack ile takip eder, plaka kesitini klasik görüntü işleme adımlarıyla
iyileştirir, EasyOCR veya PaddleOCR ile okur ve sonucu Türk plaka formatına göre
düzeltip kimlik başına oylayarak kesinleştirir.

Veri seti: [Turkish License Plate Dataset (Kaggle)](https://www.kaggle.com/datasets/smaildurcan/turkish-license-plate-dataset/data), 1955 görüntü.

## 1. sürüme göre değişenler

| Konu | 1. sürüm | 2. sürüm |
|---|---|---|
| Veri bölme | %80/%20, tohumsuz, test kümesi yok | %70/%15/%15 sabit tohum, kopya görüntüler aynı kümede, sızıntı kontrolü |
| Karşılaştırma | Doğrulama kümesinde, farklı giriş boyutları (640 / 480) | Test kümesinde, ikisi de 640, batch=1, CPU/GPU ve OCR dahil FPS |
| OCR ön işleme | Sabit adımlar, etkisi ölçülmedi | 10 hatlı ablation deneyi (CLAHE, bilateral, Otsu, adaptif, Hough eğiklik, perspektif…) |
| OCR doğruluğu | Ölçülmedi | Etiketli test plakalarında plaka doğruluğu ve CER |
| OCR motoru | EasyOCR ve PaddleOCR ayrı ayrı denendi | İkisi aynı deneyde karşılaştırılıyor |
| Plaka formatı | Yok | İl kodu + harf + rakam kuralıyla konumsal düzeltme (O↔0, I↔1, B↔8…) |
| Dayanıklılık | Yok | Gürültü, bulanıklık, hareket, düşük ışık, JPEG, döndürme (3 şiddet) |
| Uygulama | Tek kare OCR, tüm plakalar için tek metin | ByteTrack takip, kimlik başına oylama, CSV kaydı, video desteği, web arayüzü |

## Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Kaggle verisini indirip `archive/` klasörüne açın (görüntüler ve aynı isimli `.txt` etiketler).

## Çalıştırma sırası

```bash
python split_dataset.py          # 1. %70/%15/%15 bölme -> dataset/, data/split_manifest.csv
python check_leakage.py          # 2. kümeler arası sızıntı kontrolü
python train.py --model all      # 3. YOLO11n ve RT-DETR-L eğitimi -> runs/v2/
python evaluate_detectors.py --cpu --e2e   # 4. test kümesinde doğruluk + hız
python robustness_test.py        # 5. bozulmalara dayanıklılık (tespit)
python label_plates.py           # 6. test plakalarının metnini etiketle -> data/ocr_gt.csv
python ocr_ablation.py           # 7. ön işleme adımlarının OCR'a etkisi
python robustness_test.py --ocr --skip-detection   # 8. bozulmalarda OCR dayanıklılığı
python end_to_end_test.py        # 9. tespit + OCR birlikte, uçtan uca plaka doğruluğu
python check_vehicle_overlap.py   # 10. aynı aracın eğitim ve test kümesinde bulunma oranı
```

Uygulama:

```bash
python main.py                              # web kamerası
python main.py --source video.mp4 --save cikti.mp4
python main.py --detector rtdetr-l --ocr paddleocr --preset tam
python gui.py                               # tarayıcı arayüzü: http://127.0.0.1:7860
```

Arayüzde üç sekme var: **Görüntü** (dosya / web kamerası / pano), **Video** (takip + CSV) ve
**Karşılaştırma** (aynı görüntü veya video YOLO11n ve RT-DETR-L ile aynı anda işlenir;
sonuçlar yan yana, tespit ve OCR süreleriyle birlikte gösterilir).

Birim testleri: `python -m pytest -q`

## Dosyalar

| Dosya | Görev |
|---|---|
| `plate/preprocess.py` | Klasik görüntü işleme adımları (CLAHE, bilateral, Otsu, adaptif eşik, Hough eğiklik, perspektif) |
| `plate/plate_format.py` | Türk plaka formatı doğrulama ve OCR karakter düzeltme |
| `plate/ocr.py` | EasyOCR / PaddleOCR ortak arayüzü, iki satırlı plaka okuma sırası |
| `plate/pipeline.py` | Tespit + takip + OCR + oylama hattı |
| `plate/corruptions.py` | Dayanıklılık testi bozulmaları |
| `plate/dataset_utils.py` | Görüntü-etiket eşleme, md5 + dHash kopya tespiti |
| `split_dataset.py`, `check_leakage.py` | Veri bölme ve sızıntı kontrolü |
| `train.py`, `evaluate_detectors.py` | Eğitim ve test kümesinde karşılaştırma |
| `robustness_test.py`, `ocr_ablation.py`, `label_plates.py`, `end_to_end_test.py`, `check_vehicle_overlap.py` | Deneyler |
| `main.py`, `gui.py` | Komut satırı ve web uygulaması |

Sonuçlar `results/` altına yazılır. 1. sürümün eğitim çıktıları `train11/` ve `runs/detect`, `runs/train` altında karşılaştırma için duruyor.
