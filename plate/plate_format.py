"""Türk plaka formatı doğrulama ve OCR karakter düzeltme.

Türk plakası: il kodu (01-81) + 1-3 harf + 2-4 rakam.
  1 harf  -> 4 rakam   (34 A 1234)
  2 harf  -> 3-4 rakam (34 AB 123, 34 AB 1234)
  3 harf  -> 2-3 rakam (34 ABC 12, 34 ABC 123)

OCR motorları benzer görünen karakterleri karıştırır (O/0, I/1, B/8 ...).
Plakadaki her konumun harf mi rakam mı olacağı bilindiği için bu hatalar
konuma göre düzeltilebilir. En az düzeltme gerektiren yerleşim seçilir.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

LAYOUTS = [(1, 4), (2, 3), (2, 4), (3, 2), (3, 3)]  # (harf sayısı, rakam sayısı)

TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "U": "0", "I": "1", "L": "1", "J": "1",
            "Z": "2", "S": "5", "B": "8", "G": "6", "T": "7", "A": "4"}
TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G",
             "7": "T", "8": "B", "3": "B"}

# Türkçe karakterleri OCR çoğu zaman Latin karşılığıyla verir
TR_MAP = str.maketrans({"İ": "I", "Ş": "S", "Ğ": "G", "Ü": "U", "Ö": "O", "Ç": "C"})


@dataclass
class PlateParse:
    raw: str           # OCR'ın verdiği ham metin
    text: str          # düzeltilmiş metin (geçerliyse "34 ABC 123" biçiminde)
    valid: bool        # Türk plaka formatına uyuyor mu
    corrections: int   # kaç karakter düzeltildi / atıldı

    @property
    def compact(self) -> str:
        return self.text.replace(" ", "")


def normalize(text: str) -> str:
    """Büyük harfe çevirir, harf ve rakam dışındaki her şeyi siler."""
    return re.sub(r"[^A-Z0-9]", "", text.upper().translate(TR_MAP))


def _convert(segment: str, want_digit: bool) -> tuple[str, int] | None:
    out, fixes = [], 0
    for ch in segment:
        if ch.isdigit() == want_digit:
            out.append(ch)
            continue
        table = TO_DIGIT if want_digit else TO_LETTER
        if ch not in table:
            return None
        out.append(table[ch])
        fixes += 1
    return "".join(out), fixes


def _parse_exact(s: str) -> tuple[str, int] | None:
    best = None
    for n_let, n_dig in LAYOUTS:
        if 2 + n_let + n_dig != len(s):
            continue
        il = _convert(s[:2], True)
        let = _convert(s[2:2 + n_let], False)
        dig = _convert(s[2 + n_let:], True)
        if not (il and let and dig) or not 1 <= int(il[0]) <= 81:
            continue
        fixes = il[1] + let[1] + dig[1]
        if best is None or fixes < best[1]:
            best = (f"{il[0]} {let[0]} {dig[0]}", fixes)
    return best


def parse_plate(raw: str, correct: bool = True, max_cost: int = 2) -> PlateParse:
    """OCR metnini Türk plaka formatına göre ayrıştırır ve düzeltir.

    correct=False ise sadece doğrulama yapılır, hiçbir karakter değiştirilmez.
    max_cost: en fazla kaç karakter düzeltilip/atılabilir. Sınır olmazsa
    alakasız metinler de (örn. "ISTANBUL" -> "15 TAN 801") plakaya benzetilir.
    """
    s = normalize(raw)
    candidates = [(s, 0)]
    if s.startswith("TR"):  # plakanın solundaki mavi AB bandı
        candidates.append((s[2:], 0))
    # Kenardaki fazladan karakterleri (çerçeve, vida, nokta) atmayı dene
    for drop_l in range(3):
        for drop_r in range(3):
            if drop_l or drop_r:
                sub = s[drop_l:len(s) - drop_r]
                if len(sub) >= 7:
                    candidates.append((sub, drop_l + drop_r))

    best = None
    for cand, dropped in candidates:
        res = _parse_exact(cand)
        if res is None:
            continue
        text, fixes = res
        if not correct and (fixes or dropped):
            continue
        cost = fixes + dropped
        if cost > max_cost:
            continue
        if best is None or cost < best[1]:
            best = (text, cost)

    if best is None:
        return PlateParse(raw=raw, text=s, valid=False, corrections=0)
    return PlateParse(raw=raw, text=best[0], valid=True, corrections=best[1])
