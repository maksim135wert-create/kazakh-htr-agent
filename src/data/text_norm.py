"""Нормализация текста к единому виду: NFC, унификация похожих символов, фильтр по алфавиту."""
from __future__ import annotations

import collections
import re
import unicodedata

from src.config import load_alphabet

# Латинские и прочие «двойники» -> кириллица / канонические знаки
HOMOGLYPHS = {
    "a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у", "k": "к", "i": "і", "h": "һ",
    "A": "А", "E": "Е", "O": "О", "P": "Р", "C": "С", "X": "Х", "Y": "У", "K": "К", "I": "І", "H": "Н",
    "B": "В", "M": "М", "T": "Т",
    "ә": "ә", "Ә": "Ә",
    "ə": "ә", "Ə": "Ә",          # латинская schwa -> кириллическая
    "ӏ": "і", "ї": "і",          # палочка, ї
    "“": '"', "”": '"', "„": '"', "‟": '"', "’": "'", "‘": "'", "`": "'",
    "−": "-", "‐": "-", "‑": "-", "‒": "-",
    "…": "...", " ": " ", "\t": " ",
}

_SPACES = re.compile(r"\s+")


class TextNormalizer:
    def __init__(self, alphabet: list[str] | None = None):
        self.alphabet = alphabet or load_alphabet()
        self.charset = set(self.alphabet)
        self.oov = collections.Counter()  # символы вне алфавита (для лога)

    def normalize(self, text: str, drop_oov: bool = True) -> str:
        text = unicodedata.normalize("NFC", text)
        text = "".join(HOMOGLYPHS.get(ch, ch) for ch in text)
        text = _SPACES.sub(" ", text).strip()
        if drop_oov:
            kept = []
            for ch in text:
                if ch in self.charset:
                    kept.append(ch)
                else:
                    self.oov[ch] += 1
            text = _SPACES.sub(" ", "".join(kept)).strip()
        return text

    def oov_ratio(self, text: str) -> float:
        if not text:
            return 0.0
        return sum(ch not in self.charset for ch in text) / len(text)

    def oov_report(self, top: int = 30) -> dict:
        return {repr(ch): n for ch, n in self.oov.most_common(top)}
