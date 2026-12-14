"""Tespit + takip + ön işleme + OCR + oylama hattı (main.py ve gui.py ortak kullanır).

Videoda her araç ByteTrack ile bir kimlik (track id) alır. OCR her karede
değil, her izlenen plaka için `ocr_every` karede bir çalışır. Formata uyan
okumalar o kimlik altında oylanır; en az `min_votes` kez aynı okunan metin
"kesinleşmiş plaka" olur. Böylece tek karelik OCR hataları ekrana yansımaz.
"""
from __future__ import annotations

import csv
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from plate.config import load_detector
from plate.ocr import join_tokens, make_ocr
from plate.plate_format import parse_plate
from plate.preprocess import PRESETS, apply_steps, crop_plate


@dataclass
class TrackState:
    votes: Counter = field(default_factory=Counter)
    last_ocr_frame: int = -10**9
    first_seen: float = 0.0
    last_seen: float = 0.0
    confirmed: str = ""


@dataclass
class Detection:
    box: tuple[int, int, int, int]
    det_conf: float
    track_id: int | None
    text: str          # ekranda gösterilecek metin
    confirmed: bool    # oylamayla kesinleşti mi (tek görüntüde: format geçerli mi)


class PlateRecognizer:
    def __init__(self, detector: str = "yolo11n", weights: str | None = None,
                 ocr: str = "easyocr", preset: str = "klasik", conf: float = 0.4,
                 pad: float = 0.1, ocr_every: int = 5, min_votes: int = 2,
                 min_ocr_conf: float = 0.3, gpu: bool = True,
                 log_path: str | Path | None = None, ocr_engine=None):
        self.model = load_detector(detector, weights)
        # ocr_engine verilirse paylaşılır (iki model aynı OCR'ı kullanırken bellek tasarrufu)
        self.ocr = ocr_engine or make_ocr(ocr, gpu=gpu)
        self.last_timing: dict[str, float] = {}
        self.steps = PRESETS[preset]
        self.conf, self.pad = conf, pad
        self.ocr_every, self.min_votes, self.min_ocr_conf = ocr_every, min_votes, min_ocr_conf
        self.device = 0 if gpu else "cpu"
        self.tracks: dict[int, TrackState] = {}
        self.frame_idx = 0
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["zaman", "kare", "track_id", "plaka", "oy", "toplam_okuma"])

    # --- tek bir plaka kesitini oku ---------------------------------------
    def read_crop(self, crop: np.ndarray):
        """Kesiti ön işler ve okur. (PlateParse, ocr_güveni) döner."""
        img = apply_steps(crop, self.steps)
        text, conf = join_tokens(self.ocr.read(img), self.min_ocr_conf)
        return parse_plate(text), conf

    # --- tek görüntü (takipsiz) --------------------------------------------
    def process_image(self, image: np.ndarray) -> list[Detection]:
        t0 = time.perf_counter()
        res = self.model.predict(image, conf=self.conf, device=self.device, verbose=False)[0]
        t1 = time.perf_counter()
        dets = []
        for box, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy()):
            crop = crop_plate(image, box, self.pad)
            if crop.size == 0:
                continue
            parsed, _ = self.read_crop(crop)
            dets.append(Detection(tuple(map(int, box)), float(c), None, parsed.text, parsed.valid))
        t2 = time.perf_counter()
        self.last_timing = {"tespit_ms": (t1 - t0) * 1000, "ocr_ms": (t2 - t1) * 1000,
                            "toplam_ms": (t2 - t0) * 1000}
        return dets

    # --- video karesi (takipli) --------------------------------------------
    def reset(self):
        """Yeni bir video başlarken takip ve oy durumunu sıfırlar."""
        self.tracks.clear()
        self.frame_idx = 0
        predictor = getattr(self.model, "predictor", None)
        for t in getattr(predictor, "trackers", None) or []:
            t.reset()

    def process_frame(self, frame: np.ndarray) -> list[Detection]:
        res = self.model.track(frame, persist=True, tracker="bytetrack.yaml",
                               conf=self.conf, device=self.device, verbose=False)[0]
        now = time.time()
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        ids = res.boxes.id.int().cpu().tolist() if res.boxes.id is not None else [None] * len(boxes)

        dets = []
        for box, c, tid in zip(boxes, confs, ids):
            box_i = tuple(map(int, box))
            if tid is None:  # takipçi henüz kimlik vermedi
                dets.append(Detection(box_i, float(c), None, "", False))
                continue
            st = self.tracks.setdefault(tid, TrackState(first_seen=now))
            st.last_seen = now
            if self.frame_idx - st.last_ocr_frame >= self.ocr_every:
                st.last_ocr_frame = self.frame_idx
                crop = crop_plate(frame, box, self.pad)
                if crop.size:
                    parsed, _ = self.read_crop(crop)
                    if parsed.valid:
                        st.votes[parsed.text] += 1
                        self._maybe_confirm(tid, st)
            text = st.confirmed or (f"{st.votes.most_common(1)[0][0]}?" if st.votes else "")
            dets.append(Detection(box_i, float(c), tid, text, bool(st.confirmed)))
        self.frame_idx += 1
        return dets

    def _maybe_confirm(self, tid: int, st: TrackState):
        best, n = st.votes.most_common(1)[0]
        if n < self.min_votes or best == st.confirmed:
            return
        st.confirmed = best
        if self.log_path:
            with open(self.log_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([datetime.now().isoformat(timespec="seconds"),
                                        self.frame_idx, tid, best, n, sum(st.votes.values())])

    def summary(self) -> list[dict]:
        """Kesinleşmiş tüm plakaların listesi (arayüzdeki tablo için)."""
        rows = []
        for tid, st in sorted(self.tracks.items()):
            if st.confirmed:
                rows.append({"track_id": tid, "plaka": st.confirmed,
                             "oy": st.votes[st.confirmed], "toplam_okuma": sum(st.votes.values()),
                             "sure_sn": round(st.last_seen - st.first_seen, 1)})
        return rows


def draw(frame: np.ndarray, dets: list[Detection]) -> np.ndarray:
    """Kutuları ve okunan plakaları çizer: yeşil = kesinleşti, kırmızı = okunuyor."""
    for d in dets:
        x1, y1, x2, y2 = d.box
        color = (0, 200, 0) if d.confirmed else (0, 0, 255)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
        label = d.text if d.track_id is None else f"#{d.track_id} {d.text}".strip()
        if not label:
            continue
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        y0 = max(th + 10, y1)
        cv2.rectangle(frame, (x1, y0 - th - 10), (x1 + tw + 10, y0), color, -1)
        cv2.putText(frame, label, (x1 + 5, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)
    return frame
