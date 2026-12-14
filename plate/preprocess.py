"""OCR öncesi klasik görüntü işleme adımları.

Her adım bir görüntü alıp yeni bir görüntü döndürür. Adımlar isimleriyle
listelenip `apply_steps` ile sırayla uygulanır; böylece OCR ablation
deneyinde hangi adımın ne kadar katkı verdiği ayrı ayrı ölçülebilir.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def crop_plate(frame: np.ndarray, box, pad_ratio: float = 0.0) -> np.ndarray:
    """Kutuyu (x1, y1, x2, y2) kenar payı ekleyerek keser. pad_ratio=0.1 -> %10."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(float, box)
    px, py = (x2 - x1) * pad_ratio, (y2 - y1) * pad_ratio
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(w, int(x2 + px)), min(h, int(y2 + py))
    return frame[y1:y2, x1:x2]


def to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize(img: np.ndarray, target_h: int = 128) -> np.ndarray:
    """Yüksekliği sabit bir değere getirir (küçük plakalar büyütülür)."""
    h = img.shape[0]
    if h == 0:
        return img
    s = target_h / h
    interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
    return cv2.resize(img, None, fx=s, fy=s, interpolation=interp)


def clahe(img: np.ndarray) -> np.ndarray:
    """Kontrast sınırlı uyarlanabilir histogram eşitleme (yerel kontrast artırma)."""
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(to_gray(img))


def bilateral(img: np.ndarray) -> np.ndarray:
    """Kenarları koruyarak gürültüyü azaltır."""
    return cv2.bilateralFilter(img, 9, 75, 75)


def sharpen(img: np.ndarray) -> np.ndarray:
    """Unsharp masking: bulanık kopya çıkarılarak kenarlar keskinleştirilir."""
    blur = cv2.GaussianBlur(img, (0, 0), 3)
    return cv2.addWeighted(img, 1.5, blur, -0.5, 0)


def _dark_text_on_white(binary: np.ndarray) -> np.ndarray:
    # Türk plakası beyaz zemin üzerine siyah yazıdır; çoğunluk siyahsa ters çevir
    return 255 - binary if binary.mean() < 127 else binary


def otsu(img: np.ndarray) -> np.ndarray:
    """Global eşik değerini histogramdan otomatik seçer."""
    _, th = cv2.threshold(to_gray(img), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return _dark_text_on_white(th)


def adaptive(img: np.ndarray) -> np.ndarray:
    """Her piksel için komşuluğuna göre eşik; düzensiz aydınlatmada daha dayanıklı."""
    th = cv2.adaptiveThreshold(to_gray(img), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY, 31, 10)
    return _dark_text_on_white(th)


def estimate_skew(img: np.ndarray) -> float:
    """Canny + olasılıksal Hough ile plakanın yatay kenarlarının açısını (derece) bulur."""
    g = to_gray(img)
    w = g.shape[1]
    edges = cv2.Canny(g, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=30,
                            minLineLength=max(20, w // 3), maxLineGap=10)
    if lines is None:
        return 0.0
    angles = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):  # OpenCV sürümüne göre (N,1,4) veya (N,4)
        a = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if abs(a) < 30:  # sadece yataya yakın çizgiler
            angles.append(a)
    return float(np.median(angles)) if angles else 0.0


def deskew(img: np.ndarray) -> np.ndarray:
    """Hough ile bulunan açı kadar döndürerek plakayı yataya getirir."""
    a = estimate_skew(img)
    if abs(a) < 1.0:
        return img
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), a, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def _order_corners(pts: np.ndarray) -> np.ndarray:
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]],
                    dtype=np.float32)  # sol-üst, sağ-üst, sağ-alt, sol-alt


def perspective(img: np.ndarray) -> np.ndarray:
    """Plaka çerçevesini dörtgen olarak bulup perspektif dönüşümüyle düzleştirir.

    Dörtgen bulunamazsa görüntü değiştirilmeden döner.
    """
    g = to_gray(img)
    h, w = g.shape
    edges = cv2.dilate(cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), 50, 150), None)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < 0.3 * w * h:
        return img
    approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
    if len(approx) != 4:
        return img
    src = _order_corners(approx.reshape(4, 2).astype(np.float32))
    tw = int(max(np.linalg.norm(src[0] - src[1]), np.linalg.norm(src[3] - src[2])))
    th = int(max(np.linalg.norm(src[0] - src[3]), np.linalg.norm(src[1] - src[2])))
    if tw < 10 or th < 5:
        return img
    dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
    return cv2.warpPerspective(img, cv2.getPerspectiveTransform(src, dst), (tw, th))


STEPS = {
    "resize": resize,
    "gray": to_gray,
    "clahe": clahe,
    "bilateral": bilateral,
    "sharpen": sharpen,
    "otsu": otsu,
    "adaptive": adaptive,
    "deskew": deskew,
    "perspective": perspective,
}

# Uygulamada seçilebilen hazır hatlar (ocr_ablation.py sonuçlarına göre güncellenir)
PRESETS = {
    "yok": [],
    "klasik": ["resize", "gray", "clahe", "bilateral"],
    "ikili": ["resize", "gray", "clahe", "bilateral", "otsu"],
    "tam": ["deskew", "resize", "gray", "clahe", "bilateral", "otsu"],
}


def apply_steps(img: np.ndarray, steps: list[str]) -> np.ndarray:
    for name in steps:
        img = STEPS[name](img)
    return img
