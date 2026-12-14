"""Projede kullanılan ortak yollar ve sabitler."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Ham Kaggle verisi (images/ altında .jpg + aynı isimli .txt) ve bölünmüş veri seti
RAW_DIR = ROOT / "archive"
DATASET_DIR = ROOT / "dataset"
DATA_YAML = DATASET_DIR / "data.yaml"

# Tekrarlanabilirlik için tüm betiklerde aynı tohum
SEED = 42

# Eğitim çıktıları ve sonuçlar
RUNS_DIR = ROOT / "runs" / "v2"
RESULTS_DIR = ROOT / "results"
OCR_GT_CSV = ROOT / "data" / "ocr_gt.csv"
OCR_CROPS_DIR = ROOT / "data" / "ocr_crops"

# Her iki model aynı giriş boyutunda eğitilip test edilir (adil karşılaştırma)
IMGSZ = 640

# Model adı -> (Ultralytics sınıfı, başlangıç ağırlığı, eğitilmiş ağırlık yolu)
MODELS = {
    "yolo11n": ("YOLO", "yolo11n.pt", RUNS_DIR / "yolo11n" / "weights" / "best.pt"),
    "rtdetr-l": ("RTDETR", "rtdetr-l.pt", RUNS_DIR / "rtdetr-l" / "weights" / "best.pt"),
}

# Yeni eğitim yoksa geçen yılın ağırlıklarına düşülür (sadece demo için)
LEGACY_WEIGHTS = {
    "yolo11n": ROOT / "train11" / "weights" / "best.pt",
    "rtdetr-l": ROOT / "runs" / "train" / "rtdetr_fast4" / "weights" / "best.pt",
}


def load_detector(name: str, weights: str | None = None):
    """Model adına göre YOLO veya RT-DETR nesnesi döndürür."""
    from ultralytics import RTDETR, YOLO

    cls_name, _, trained = MODELS[name]
    path = Path(weights) if weights else trained
    if not path.exists():
        legacy = LEGACY_WEIGHTS[name]
        if weights or not legacy.exists():
            raise FileNotFoundError(f"Ağırlık bulunamadı: {path}")
        print(f"[uyarı] {path} yok, eski ağırlık kullanılıyor: {legacy}")
        path = legacy
    return (YOLO if cls_name == "YOLO" else RTDETR)(str(path))
