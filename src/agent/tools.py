"""Инструменты агента. Имена совпадают с UML и отчётом:
preprocess_page, detect_text_regions, segment_lines, recognize_lines, suggest_corrections,
request_user_confirmation, export_document, verify_result.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from src.agent.registry import ToolRegistry
from src.config import load_config
from src.data.text_norm import TextNormalizer
from src.pipeline import export as exp
from src.pipeline.confidence import flag_doubtful, split_words
from src.pipeline.detect import detect_text_regions as _detect
from src.pipeline.llm_correct import LLMCorrector, change_ratio, correct_lines
from src.pipeline.preprocess import load_page, preprocess_page as _preprocess
from src.pipeline.recognize import build_recognizer
from src.pipeline.segment_lines import segment_lines as _segment


class ToolContext:
    """Общие ресурсы инструментов: конфиг, модели (ленивая загрузка)."""

    def __init__(self, cfg: dict | None = None, model: str | None = None, correction: str = "ngram+llm",
                 decode: str | None = None):
        self.cfg = cfg or load_config()
        self.model_name = model or self.cfg["recognize"]["model"]
        self.decode = decode or self.cfg["decode"]["method"]
        self.correction = correction
        self._recognizer = None
        self._lm = None
        self._llm = None
        self.normalizer = TextNormalizer()

    @property
    def recognizer(self):
        if self._recognizer is None:
            kw = {"decode": self.decode} if self.model_name == "crnn" else {}
            self._recognizer = build_recognizer(self.model_name, self.cfg, **kw)
        return self._recognizer

    @property
    def lm(self):
        if self._lm is None:
            from src.pipeline.ngram_lm import load_lm

            self._lm = load_lm(self.cfg)
        return self._lm

    @property
    def llm(self):
        if self._llm is None and self.cfg["llm"]["enabled"] and "llm" in self.correction:
            self._llm = LLMCorrector(self.cfg)
        return self._llm


# --------------------------------------------------------------------------- инструменты
def preprocess_page(ctx: ToolContext, image_path: str, sauvola: str = "auto", window: int | None = None,
                    k: float | None = None, image: np.ndarray | None = None):
    img = image if image is not None else load_page(image_path)
    return _preprocess(img, ctx.cfg["preprocess"], sauvola_mode=sauvola, window=window, k=k)


def detect_text_regions(ctx: ToolContext, enhanced: np.ndarray):
    return _detect(enhanced, ctx.cfg["detect"])


def segment_lines(ctx: ToolContext, gray: np.ndarray, regions: list, binary: np.ndarray | None = None):
    return _segment(gray, regions, ctx.cfg["segment"], binary)


def recognize_lines(ctx: ToolContext, lines: list):
    return ctx.recognizer.predict([ln.image for ln in lines])


def suggest_corrections(ctx: ToolContext, hypotheses: list, mode: str | None = None,
                        protect: list[set] | None = None) -> dict:
    """n-граммы + Qwen3 → исправленные строки, список правок и сомнительные слова с вариантами."""
    mode = mode or ctx.correction
    texts = [h.text for h in hypotheses]
    nbest = [[t for t, _ in h.nbest] for h in hypotheses]
    llm = ctx.llm if "llm" in mode else None
    results = correct_lines(texts, mode, ctx.lm, llm, nbest, protect, ctx.cfg["llm"]["context_lines"])
    lines_out = []
    for i, (h, r) in enumerate(zip(hypotheses, results)):
        words = split_words(h.text, h.char_probs)
        doubtful = flag_doubtful(words, ctx.cfg["confidence"], r.ngram_choice, r.llm_choice,
                                 texts[i - 1] if i > 0 else None)
        corr_words = r.text.split(" ")
        for w in doubtful:
            cands = [corr_words[w.index] if w.index < len(corr_words) else w.text, w.text]
            for alt in nbest[i][1:]:
                aw = alt.split(" ")
                if len(aw) == len(words) and w.index < len(aw):
                    cands.append(aw[w.index])
            if ctx.lm is not None and not any(ch.isdigit() for ch in w.text):
                cands += [s for s, _ in ctx.lm.suggest(w.text, k=3)]
            for src in (r.ngram_choice, r.llm_choice):
                if w.index in src:
                    cands.append(src[w.index])
            w.candidates = list(dict.fromkeys(c for c in cands if c))[:6]
        lines_out.append({"text": r.text, "edits": [e.to_dict() for e in r.edits], "rejected": r.rejected,
                          "doubtful": [w.to_dict() for w in doubtful], "notes": r.notes,
                          "llm_latency_ms": r.latency_ms})
    llm_status = None
    if llm is not None:
        llm_status = {"available": llm.available, "error": llm.error, "model": llm.version}
    return {"mode": mode, "lines": lines_out, "llm": llm_status,
            "n_edits": sum(len(l["edits"]) for l in lines_out),
            "n_doubtful": sum(len(l["doubtful"]) for l in lines_out)}


def request_user_confirmation(ctx: ToolContext, question: dict, ask: Callable[[dict], dict | None] | None):
    """Передаёт вопрос пользователю (UI/CLI/сценарий). None → ответа пока нет (агент ждёт)."""
    if ask is None:
        return None
    return ask(question)


def export_document(ctx: ToolContext, page: dict, fmt: str, out_dir: str | None = None) -> str:
    return str(exp.export_document(page, fmt, out_dir or ctx.cfg["export"]["out_dir"]))


def verify_result(ctx: ToolContext, page: dict, export_path: str | None) -> dict:
    """Проверки результата; ok=True, только если все проверки пройдены."""
    ac, lc = ctx.cfg["agent"], ctx.cfg["llm"]
    lines = page["lines"]
    checks = []

    def add(name, ok, value=None, threshold=None, details=None):
        checks.append({"name": name, "ok": bool(ok), "value": value, "threshold": threshold, "details": details})

    add("найдены строки", len(lines) >= ac["min_lines"], len(lines), ac["min_lines"])
    text = "".join(l["corrected_text"] for l in lines)
    oov = ctx.normalizer.oov_ratio(text.replace(" ", "")) if text else 1.0
    add("доля символов вне алфавита", oov <= ac["max_oov_ratio"], round(oov, 4), ac["max_oov_ratio"])
    conf = float(np.mean([l["confidence"] for l in lines])) if lines else 0.0
    add("средняя уверенность распознавания", conf >= ac["min_mean_confidence"], round(conf, 4),
        ac["min_mean_confidence"])
    over = [l["line_id"] for l in lines
            if l.get("changes") and change_ratio(l["original_text"], l["corrected_text"]) > lc["max_change_ratio"]
            and not all(c["source"] == "user" for c in l["changes"])]
    add("исправления не переписывают строку (защита от галлюцинаций LLM)", not over,
        len(over), lc["max_change_ratio"], over)
    if export_path:
        p = Path(export_path)
        exists = p.exists() and p.stat().st_size > 0
        add("файл экспорта существует", exists, str(p.name))
        if exists:
            try:
                back = exp.read_back(p)
                expected = [l["corrected_text"] for l in lines]
                add("файл открывается и содержит все строки в правильном порядке", back == expected,
                    f"{len(back)} строк", f"{len(expected)} строк",
                    None if back == expected else {"expected": expected[:3], "got": back[:3]})
            except Exception as e:  # noqa: BLE001
                add("файл открывается", False, details=repr(e)[:200])
    failed = [c["name"] for c in checks if not c["ok"]]
    return {"ok": not failed, "checks": checks, "failed": failed, "over_edited_lines": over}


def build_registry() -> ToolRegistry:
    reg = ToolRegistry()
    req = {"required": True}
    reg.register("preprocess_page", preprocess_page, "Предобработка: deskew, бинаризация Сауволы, шумоподавление",
                 {"ctx": req, "image_path": req, "sauvola": {"enum": ["auto", "always", "never"]}, "window": {},
                  "k": {}}, {"type": "PreprocessResult"})
    reg.register("detect_text_regions", detect_text_regions, "DBNet: боксы текстовых областей",
                 {"ctx": req, "enhanced": req}, {"type": "list[TextRegion]"})
    reg.register("segment_lines", segment_lines, "Объединение боксов в строки в порядке чтения",
                 {"ctx": req, "gray": req, "regions": req, "binary": {}}, {"type": "list[Line]"})
    reg.register("recognize_lines", recognize_lines, "CRNN/TrOCR + beam search → гипотезы с n-best и уверенностью",
                 {"ctx": req, "lines": req}, {"type": "list[Hypothesis]"})
    reg.register("suggest_corrections", suggest_corrections, "n-граммы + Qwen3: исправления и сомнительные слова",
                 {"ctx": req, "hypotheses": req, "mode": {"enum": ["none", "ngram", "llm", "ngram+llm"]}},
                 {"type": "dict(lines, n_edits, n_doubtful)"})
    reg.register("request_user_confirmation", request_user_confirmation,
                 "Вопрос пользователю: подтверждение сомнительных слов или выбор формата",
                 {"ctx": req, "question": req, "ask": {}}, {"type": "dict | None"})
    reg.register("export_document", export_document, "Экспорт в TXT/DOCX/JSON в порядке чтения",
                 {"ctx": req, "page": req, "fmt": req, "out_dir": {}}, {"type": "path"})
    reg.register("verify_result", verify_result, "Проверка результата и файла экспорта",
                 {"ctx": req, "page": req, "export_path": {}}, {"type": "dict(ok, checks, failed)"})
    return reg
