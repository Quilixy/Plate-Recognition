"""YOLO11n ve RT-DETR-L modellerini aynı veri ve aynı giriş boyutuyla eğitir.

Adil karşılaştırma için her iki model de imgsz=640, seed=42 ve aynı
train/val kümesiyle eğitilir. Erken durdurma (patience) doğrulama
mAP'ine bakar; test kümesi eğitimde hiç kullanılmaz.

Kullanım:
  python train.py --model yolo11n
  python train.py --model rtdetr-l            # 8 GB GPU'da bellek yetmezse --batch 2
  python train.py --model all
"""
import argparse

from plate.config import DATA_YAML, IMGSZ, MODELS, RUNS_DIR, SEED

DEFAULTS = {  # model -> (epoch, batch, patience)
    "yolo11n": (200, 16, 50),
    "rtdetr-l": (120, 4, 30),
}


def train(name: str, epochs: int | None, batch: int | None, imgsz: int, workers: int):
    from ultralytics import RTDETR, YOLO

    cls_name, init_weights, _ = MODELS[name]
    d_ep, d_bs, patience = DEFAULTS[name]
    model = (YOLO if cls_name == "YOLO" else RTDETR)(init_weights)
    model.train(
        data=str(DATA_YAML), epochs=epochs or d_ep, batch=batch or d_bs, imgsz=imgsz,
        patience=patience, seed=SEED, deterministic=True, device=0, workers=workers,
        project=str(RUNS_DIR), name=name, exist_ok=True, plots=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=[*MODELS, "all"], default="all")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    for name in (MODELS if args.model == "all" else [args.model]):
        print(f"=== {name} eğitiliyor ===")
        train(name, args.epochs, args.batch, args.imgsz, args.workers)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()
