"""Veri seti gerektirmeyen birim testleri:  python -m pytest -q"""
import cv2
import numpy as np
import pytest

from plate import corruptions
from plate.ocr import Token, join_tokens
from plate.plate_format import normalize, parse_plate
from plate.preprocess import PRESETS, apply_steps, crop_plate, deskew, estimate_skew


@pytest.mark.parametrize("raw, expected", [
    ("34 ABC 123", "34 ABC 123"),
    ("34abc123", "34 ABC 123"),
    ("06 A 1234", "06 A 1234"),
    ("35 AB 12", None),          # 2 harf + 2 rakam geçersiz
    ("O6 AB 123", "06 AB 123"),  # il kodunda O -> 0
    ("34 A8C 123", "34 ABC 123"),  # harf bölümünde 8 -> B
    ("34 ABC I23", "34 ABC 123"),  # rakam bölümünde I -> 1
    ("TR34ABC123", "34 ABC 123"),  # AB bandı
    ("99 ABC 123", None),        # il kodu 81'den büyük
    ("İSTANBUL", None),
])
def test_parse_plate(raw, expected):
    p = parse_plate(raw)
    assert p.valid == (expected is not None)
    if expected:
        assert p.text == expected


def test_strict_mode_does_not_correct():
    assert not parse_plate("O6AB123", correct=False).valid
    assert parse_plate("06AB123", correct=False).valid


def test_normalize():
    assert normalize("34-abc.123 ") == "34ABC123"


def test_join_tokens_two_line_plate():
    # Kare plaka: üst satır "34", alt satır "ABC" + "123"; sıra karışık gelir
    toks = [Token("123", .9, 60, 50, 100, 80), Token("34", .9, 30, 0, 70, 30),
            Token("ABC", .9, 0, 52, 50, 82)]
    assert join_tokens(toks)[0] == "34ABC123"


def _fake_plate(angle=0.0):
    img = np.full((120, 400, 3), 255, np.uint8)
    cv2.rectangle(img, (10, 10), (390, 110), (0, 0, 0), 4)
    cv2.putText(img, "34 ABC 123", (30, 85), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 0), 5)
    if angle:
        m = cv2.getRotationMatrix2D((200, 60), angle, 1.0)
        img = cv2.warpAffine(img, m, (400, 120), borderValue=(255, 255, 255))
    return img


def test_deskew_recovers_angle():
    tilted = _fake_plate(angle=8)
    assert abs(estimate_skew(tilted)) > 5
    assert abs(estimate_skew(deskew(tilted))) < 2


def test_presets_run():
    img = _fake_plate()
    for steps in PRESETS.values():
        out = apply_steps(img, steps)
        assert out.size > 0


def test_crop_plate_padding_clips_to_image():
    img = np.zeros((100, 100, 3), np.uint8)
    assert crop_plate(img, (0, 0, 50, 20), 0.1).shape[:2] == (22, 55)


def test_corruptions_keep_shape_and_rotate_labels():
    img = np.random.default_rng(0).integers(0, 255, (200, 300, 3), dtype=np.uint8)
    labels = [(0, 0.5, 0.5, 0.2, 0.1)]
    rng = np.random.default_rng(0)
    for name in corruptions.LEVELS:
        for lvl in (1, 2, 3):
            out, lab = corruptions.apply(name, lvl, img, labels, rng)
            assert out.shape == img.shape
            assert len(lab) == 1
    _, lab = corruptions.apply("dondurme", 3, img, labels, rng)
    assert lab[0][3] > 0.2 and lab[0][4] > 0.1  # dönen kutunun kapsayıcısı büyür
