"""Gerçek zamanlı plaka tanıma (kamera, video dosyası veya tek görüntü).

Hat: tespit (YOLO11n / RT-DETR) -> ByteTrack takip -> %10 kenar payı ->
ön işleme -> OCR (EasyOCR / PaddleOCR) -> Türk plaka formatı düzeltmesi ->
kimlik başına oylama. Kesinleşen plakalar results/logs altına CSV olarak yazılır.

Kullanım:
  python main.py                                   # web kamerası
  python main.py --source video.mp4 --save cikti.mp4
  python main.py --source araba.jpg
  python main.py --detector rtdetr-l --ocr paddleocr
Çıkış: q
"""
import argparse
from datetime import datetime
from pathlib import Path

import cv2

from plate.config import MODELS, RESULTS_DIR
from plate.pipeline import PlateRecognizer, draw
from plate.preprocess import PRESETS

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def fit(frame, max_w=1280):
    h, w = frame.shape[:2]
    return cv2.resize(frame, (max_w, int(h * max_w / w))) if w > max_w else frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0", help="kamera numarası, video veya görüntü yolu")
    ap.add_argument("--detector", choices=list(MODELS), default="yolo11n")
    ap.add_argument("--weights", help="özel ağırlık dosyası (.pt)")
    ap.add_argument("--ocr", choices=["easyocr", "paddleocr"], default="easyocr")
    ap.add_argument("--preset", choices=list(PRESETS), default="klasik")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--ocr-every", type=int, default=5, help="her izlenen plaka için kaç karede bir OCR")
    ap.add_argument("--min-votes", type=int, default=2, help="plakanın kesinleşmesi için gereken oy")
    ap.add_argument("--save", help="işlenmiş videoyu/görüntüyü kaydet")
    ap.add_argument("--no-show", action="store_true", help="pencere açma")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()

    log = RESULTS_DIR / "logs" / f"plakalar_{datetime.now():%Y%m%d_%H%M%S}.csv"
    rec = PlateRecognizer(detector=args.detector, weights=args.weights, ocr=args.ocr,
                          preset=args.preset, conf=args.conf, ocr_every=args.ocr_every,
                          min_votes=args.min_votes, gpu=not args.cpu, log_path=log)

    src = Path(args.source)
    if src.suffix.lower() in IMAGE_EXTS:
        img = cv2.imread(str(src))
        dets = rec.process_image(img)
        for d in dets:
            print(f"{d.text:12s}  format={'geçerli' if d.confirmed else 'geçersiz'}  "
                  f"tespit güveni={d.det_conf:.2f}")
        out = draw(img, dets)
        if args.save:
            cv2.imwrite(args.save, out)
        if not args.no_show:
            cv2.imshow("Plaka Tanima", fit(out))
            cv2.waitKey(0)
        return

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        raise SystemExit(f"Kaynak açılamadı: {args.source}")
    writer = None
    if args.save:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    seen = set()
    tick, fps_disp = cv2.getTickCount(), 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets = rec.process_frame(frame)
        for d in dets:
            if d.confirmed and (d.track_id, d.text) not in seen:
                seen.add((d.track_id, d.text))
                print(f"[#{d.track_id}] {d.text}")
        draw(frame, dets)

        now = cv2.getTickCount()
        fps_disp = 0.9 * fps_disp + 0.1 * cv2.getTickFrequency() / (now - tick)
        tick = now
        cv2.putText(frame, f"FPS {fps_disp:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                    (0, 255, 255), 2)
        if writer:
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("Plaka Tanima", fit(frame))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print(f"\nKesinleşen plakalar ({len(rec.summary())}):")
    for r in rec.summary():
        print(f"  #{r['track_id']:<4} {r['plaka']:12s} oy {r['oy']}/{r['toplam_okuma']}")
    print(f"Kayıt: {log}")


if __name__ == "__main__":
    main()
