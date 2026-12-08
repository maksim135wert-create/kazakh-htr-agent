"""Порог уверенности: какие слова передать пользователю на подтверждение.

Слово сомнительное, если:
  * уверенность распознавания (геом. среднее вероятностей его символов) < threshold;
  * это число (содержит цифру);
  * это имя/собственное (начинается с заглавной не в начале предложения);
  * n-граммы и LLM предложили для него разные варианты (disagreement).
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field

_WORD_RE = re.compile(r"\S+")


@dataclass
class Word:
    index: int
    text: str
    start: int
    end: int
    confidence: float
    reasons: list[str] = field(default_factory=list)
    candidates: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def split_words(text: str, char_probs: list[float] | None = None) -> list[Word]:
    words = []
    for i, m in enumerate(_WORD_RE.finditer(text)):
        if char_probs and len(char_probs) >= m.end():
            ps = [max(p, 1e-6) for p in char_probs[m.start():m.end()]]
            conf = math.exp(sum(math.log(p) for p in ps) / len(ps))
        else:
            conf = 1.0
        words.append(Word(i, m.group(), m.start(), m.end(), round(conf, 4)))
    return words


def _core(w: str) -> str:
    return w.strip(".,:;!?\"'«»()-–—")


def is_number(w: str) -> bool:
    return any(ch.isdigit() for ch in w)


def is_name(w: str, prev_word: str | None, line_start_is_sentence: bool) -> bool:
    c = _core(w)
    if not c or not c[0].isupper():
        return False
    if prev_word is None:
        return not line_start_is_sentence      # первое слово строки — имя, только если строка продолжает предложение
    return not prev_word.rstrip().endswith((".", "!", "?", "…", ":"))


def flag_doubtful(words: list[Word], cfg: dict, ngram_choice: dict[int, str] | None = None,
                  llm_choice: dict[int, str] | None = None, prev_line_text: str | None = None) -> list[Word]:
    """Проставляет reasons; возвращает список сомнительных слов."""
    thr = cfg["threshold"]
    ngram_choice, llm_choice = ngram_choice or {}, llm_choice or {}
    starts_sentence = prev_line_text is None or prev_line_text.rstrip().endswith((".", "!", "?", "…"))
    out = []
    for w in words:
        w.reasons = []
        if w.confidence < thr:
            w.reasons.append(f"низкая уверенность {w.confidence:.2f} < {thr}")
        if cfg.get("flag_numbers", True) and is_number(w.text):
            w.reasons.append("число")
        prev = words[w.index - 1].text if w.index > 0 else None
        if cfg.get("flag_names", True) and is_name(w.text, prev, starts_sentence):
            w.reasons.append("имя собственное")
        a, b = ngram_choice.get(w.index), llm_choice.get(w.index)
        if cfg.get("flag_disagreement", True) and a is not None and b is not None and _core(a) != _core(b):
            w.reasons.append("n-граммы и LLM расходятся")
        if w.reasons:
            out.append(w)
    return out
