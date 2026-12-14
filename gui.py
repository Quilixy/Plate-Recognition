"""Tarayıcı arayüzü (Gradio): görüntü veya video yükleyip plakaları okuma.

Sekmeler:
  Görüntü      : seçilen modelle tek görüntü (dosya, web kamerası, pano)
  Video        : seçilen modelle video; araç takibi, kesinleşen plakalar ve CSV
  Karşılaştırma: aynı görüntü/video YOLO11n ve RT-DETR-L ile aynı anda işlenir,
                 sonuçlar yan yana ve süreleriyle birlikte gösterilir

Kullanım:  python gui.py [--port 7860] [--no-browser]
"""
import argparse
import tempfile
import time
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from plate.config import MODELS, RESULTS_DIR
from plate.ocr import make_ocr
from plate.pipeline import PlateRecognizer, draw
from plate.preprocess import PRESETS

OCRS = ["easyocr", "paddleocr"]
MODEL_TITLES = {"yolo11n": "YOLO11n (CNN)", "rtdetr-l": "RT-DETR-L (Transformer)"}
NO_MIRROR = gr.WebcamOptions(mirror=False)  # web kamerası görüntüsü aynalanmasın


@lru_cache(maxsize=2)
def ocr_engine(name):
    return make_ocr(name)


@lru_cache(maxsize=4)
def recognizer(detector, ocr):
    """Model + OCR çifti bir kez yüklenir; aynı OCR motoru iki model arasında paylaşılır."""
    rec = PlateRecognizer(detector=detector, ocr=ocr, ocr_engine=ocr_engine(ocr))
    # Isınma: ilk çağrıdaki CUDA/cuDNN ve OCR hazırlığı süre karşılaştırmasını bozmasın.
    # Farklı en-boy oranları farklı giriş boyutu demek; yaygın olanların hepsi bir kez çalıştırılır.
    for h, w in [(640, 640), (480, 640), (720, 1280), (1080, 1920), (1464, 1920)]:
        rec.model.predict(np.zeros((h, w, 3), np.uint8), device=rec.device, verbose=False)
    dummy = np.full((60, 240, 3), 255, np.uint8)
    cv2.putText(dummy, "34 ABC 123", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    rec.read_crop(dummy)
    return rec


def get_rec(detector, ocr, preset):
    rec = recognizer(detector, ocr)
    rec.steps = PRESETS[preset]
    return rec


def _rgb_to_bgr(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def _plate_rows(dets):
    return [{"plaka": d.text, "format": "geçerli" if d.confirmed else "geçersiz",
             "tespit_güveni": round(d.det_conf, 3)} for d in dets]


# --- Görüntü ---------------------------------------------------------------
def run_image(image, detector, ocr, preset):
    if image is None:
        return None, pd.DataFrame()
    rec = get_rec(detector, ocr, preset)
    bgr = _rgb_to_bgr(image)
    dets = rec.process_image(bgr)
    out = cv2.cvtColor(draw(bgr, dets), cv2.COLOR_BGR2RGB)
    return out, pd.DataFrame(_plate_rows(dets))


# --- Video -----------------------------------------------------------------
def _to_h264(src: Path) -> Path:
    """OpenCV'nin yazdığı mp4v videoyu tarayıcının oynatabileceği H.264'e çevirir."""
    import subprocess

    import imageio_ffmpeg

    dst = src.with_name(src.stem + "_h264.mp4")
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    try:
        subprocess.run(cmd, check=True)
        return dst
    except (subprocess.CalledProcessError, OSError):
        return src  # çevrilemezse indirilebilir mp4v kalır


def _open_video(video):
    cap = cv2.VideoCapture(video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    return cap, total, fps


def _save_csv(table: pd.DataFrame, prefix: str) -> str:
    path = RESULTS_DIR / "logs" / f"{prefix}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8-sig")
    return str(path)


def run_video(video, detector, ocr, preset, ocr_every, min_votes, progress=gr.Progress()):
    if not video:
        return None, pd.DataFrame(), None
    rec = get_rec(detector, ocr, preset)
    rec.ocr_every, rec.min_votes = int(ocr_every), int(min_votes)
    rec.reset()
    cap, total, fps = _open_video(video)
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    out_path = Path(tempfile.mkdtemp()) / "sonuc.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(draw(frame, rec.process_frame(frame)))
        i += 1
        if i % 10 == 0:
            progress(i / total, desc=f"Kare {i}/{total}")
    cap.release()
    writer.release()
    table = pd.DataFrame(rec.summary())
    return str(_to_h264(out_path)), table, _save_csv(table, "video")


# --- Karşılaştırma -----------------------------------------------------------
def compare_image(image, ocr, preset):
    if image is None:
        return None, None, pd.DataFrame(), pd.DataFrame()
    bgr = _rgb_to_bgr(image)
    outs, rows, plates = [], [], []
    for name in MODELS:
        rec = get_rec(name, ocr, preset)
        dets = rec.process_image(bgr)
        outs.append(cv2.cvtColor(draw(bgr.copy(), dets), cv2.COLOR_BGR2RGB))
        t = rec.last_timing
        rows.append({
            "model": MODEL_TITLES[name],
            "tespit": len(dets),
            "geçerli_plaka": sum(d.confirmed for d in dets),
            "ort_güven": round(float(np.mean([d.det_conf for d in dets])), 3) if dets else 0.0,
            "tespit_ms": round(t["tespit_ms"], 1),
            "ocr_ms": round(t["ocr_ms"], 1),
            "toplam_ms": round(t["toplam_ms"], 1),
        })
        plates += [{"model": MODEL_TITLES[name], **r} for r in _plate_rows(dets)]
    return outs[0], outs[1], pd.DataFrame(rows), pd.DataFrame(plates)


def _title_bar(frame, text, width):
    h, w = frame.shape[:2]
    frame = cv2.resize(frame, (width, int(h * width / w)))
    bar = np.zeros((40, width, 3), np.uint8)
    cv2.putText(bar, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return np.vstack([bar, frame])


def compare_video(video, ocr, preset, ocr_every, min_votes, progress=gr.Progress()):
    if not video:
        return None, pd.DataFrame(), pd.DataFrame()
    recs = {name: get_rec(name, ocr, preset) for name in MODELS}
    for rec in recs.values():
        rec.ocr_every, rec.min_votes = int(ocr_every), int(min_votes)
        rec.reset()
    cap, total, fps = _open_video(video)
    half_w = min(960, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    out_path = Path(tempfile.mkdtemp()) / "karsilastirma.mp4"
    writer, spent, i = None, {n: 0.0 for n in MODELS}, 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        halves = []
        for name, rec in recs.items():
            t0 = time.perf_counter()
            dets = rec.process_frame(frame)
            spent[name] += time.perf_counter() - t0
            halves.append(_title_bar(draw(frame.copy(), dets), MODEL_TITLES[name], half_w))
        combined = np.hstack(halves)
        if writer is None:
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                                     (combined.shape[1], combined.shape[0]))
        writer.write(combined)
        i += 1
        if i % 10 == 0:
            progress(i / total, desc=f"Kare {i}/{total}")
    cap.release()
    if writer is None:
        return None, pd.DataFrame(), pd.DataFrame()
    writer.release()

    summary, plates = [], []
    for name, rec in recs.items():
        s = rec.summary()
        summary.append({"model": MODEL_TITLES[name], "kesinleşen_plaka": len(s),
                        "plakalar": ", ".join(r["plaka"] for r in s),
                        "ort_ms_kare": round(spent[name] / max(i, 1) * 1000, 1),
                        "FPS": round(i / spent[name], 1) if spent[name] else 0.0})
        plates += [{"model": MODEL_TITLES[name], **r} for r in s]
    return str(_to_h264(out_path)), pd.DataFrame(summary), pd.DataFrame(plates)


# --- Arayüz -----------------------------------------------------------------
def build():
    with gr.Blocks(title="Türk Plaka Tanıma") as demo:
        gr.Markdown("## Türk Plaka Tanıma\nYOLO11n / RT-DETR ile tespit, klasik görüntü "
                    "işleme ile iyileştirme, EasyOCR / PaddleOCR ile okuma.")
        with gr.Row():
            detector = gr.Dropdown(list(MODELS), value="yolo11n", label="Tespit modeli")
            ocr = gr.Dropdown(OCRS, value="easyocr", label="OCR motoru")
            preset = gr.Dropdown(list(PRESETS), value="klasik", label="Ön işleme hattı")

        with gr.Tab("Görüntü"):
            with gr.Row():
                img_in = gr.Image(sources=["upload", "webcam", "clipboard"], label="Girdi",
                                  webcam_options=NO_MIRROR)
                img_out = gr.Image(label="Sonuç")
            img_table = gr.Dataframe(label="Okunan plakalar")
            gr.Button("Oku", variant="primary").click(
                run_image, [img_in, detector, ocr, preset], [img_out, img_table])

        with gr.Tab("Video"):
            with gr.Row():
                ocr_every = gr.Slider(1, 15, value=5, step=1, label="OCR aralığı (kare)")
                min_votes = gr.Slider(1, 5, value=2, step=1, label="Kesinleşme için oy")
            with gr.Row():
                vid_in = gr.Video(label="Girdi videosu", webcam_options=NO_MIRROR)
                vid_out = gr.Video(label="İşlenmiş video")
            vid_table = gr.Dataframe(label="Kesinleşen plakalar")
            vid_csv = gr.File(label="CSV kaydı")
            gr.Button("İşle", variant="primary").click(
                run_video, [vid_in, detector, ocr, preset, ocr_every, min_votes],
                [vid_out, vid_table, vid_csv])

        with gr.Tab("Karşılaştırma"):
            gr.Markdown("Aynı girdi **YOLO11n** ve **RT-DETR-L** ile işlenir "
                        "(üstteki OCR motoru ve ön işleme hattı ikisinde de kullanılır).")
            with gr.Tab("Görüntü"):
                cmp_in = gr.Image(sources=["upload", "webcam", "clipboard"], label="Girdi",
                                  webcam_options=NO_MIRROR, height=320)
                cmp_btn = gr.Button("İki modelle oku", variant="primary")
                with gr.Row():
                    cmp_a = gr.Image(label=MODEL_TITLES["yolo11n"])
                    cmp_b = gr.Image(label=MODEL_TITLES["rtdetr-l"])
                cmp_table = gr.Dataframe(label="Özet (süreler ms)")
                cmp_plates = gr.Dataframe(label="Okunan plakalar")
                cmp_btn.click(compare_image, [cmp_in, ocr, preset],
                              [cmp_a, cmp_b, cmp_table, cmp_plates])
            with gr.Tab("Video"):
                with gr.Row():
                    c_every = gr.Slider(1, 15, value=5, step=1, label="OCR aralığı (kare)")
                    c_votes = gr.Slider(1, 5, value=2, step=1, label="Kesinleşme için oy")
                cmpv_in = gr.Video(label="Girdi videosu", webcam_options=NO_MIRROR)
                cmpv_btn = gr.Button("İki modelle işle", variant="primary")
                cmpv_out = gr.Video(label="Yan yana sonuç")
                cmpv_table = gr.Dataframe(label="Özet")
                cmpv_plates = gr.Dataframe(label="Kesinleşen plakalar")
                cmpv_btn.click(compare_video, [cmpv_in, ocr, preset, c_every, c_votes],
                               [cmpv_out, cmpv_table, cmpv_plates])
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    # footer_links=[]: sayfa altındaki "API / Gradio / Ayarlar" bağlantılarını kaldırır
    build().launch(server_port=args.port, inbrowser=not args.no_browser, footer_links=[])


if __name__ == "__main__":
    main()
