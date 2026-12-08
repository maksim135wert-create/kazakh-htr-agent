"""Контекстная коррекция распознанного текста: символьные n-граммы и Qwen3.

Режимы (для эксперимента eval_correction):
  none        — без коррекции;
  ngram       — замена слов вне словаря на лучший вариант NgramLM.suggest;
  llm         — Qwen3 исправляет строку по контексту (соседние строки);
  ngram+llm   — сначала n-граммы, затем Qwen3 проверяет строку, видя варианты n-грамм и n-best распознавателя.

LLM обязана вернуть строгий JSON [{"original", "corrected", "reason"}]. Правится только явная ошибка
распознавания одного слова; правка, меняющая > max_change_ratio символов строки, отклоняется.
Если LLM недоступна (нет модели/памяти/сети), выполняется fallback на n-граммы — это пишется в notes.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field

import editdistance

from src.config import get_device, load_config

SYSTEM_PROMPT = (
    "Сен — қазақ тіліндегі қолжазбаны тану (OCR) нәтижесін түзететін корректорсың. "
    "Ты корректор результатов распознавания казахского рукописного текста. "
    "Исправляй ТОЛЬКО явные ошибки распознавания отдельных слов: перепутанные похожие буквы "
    "(і/и, ү/у, ұ/у, қ/к, ң/н, ғ/г, ө/о, ә/а, һ/х), пропущенную или лишнюю букву. "
    "Не меняй стиль, порядок слов, окончания без необходимости, не добавляй и не удаляй слова, "
    "не исправляй имена и числа, если не уверен. Если ошибок нет — верни []. "
    'Ответ — строго JSON-массив: [{"original": "слово как в строке", "corrected": "исправленное слово", '
    '"reason": "кратко"}] без пояснений.'
)


@dataclass
class Edit:
    word_index: int
    original: str
    corrected: str
    source: str            # ngram | llm | user
    reason: str = ""
    score: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class CorrectionResult:
    text: str
    edits: list[Edit] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    ngram_choice: dict = field(default_factory=dict)   # word_index -> вариант n-грамм
    llm_choice: dict = field(default_factory=dict)     # word_index -> вариант LLM
    notes: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


def _core(w: str) -> str:
    return w.strip(".,:;!?\"'«»()-–—")


def _replace_word(words: list[str], i: int, new_core: str) -> str:
    """Заменяет ядро слова, сохраняя пунктуацию вокруг."""
    w = words[i]
    c = _core(w)
    if not c:
        return w
    s = w.find(c)
    return w[:s] + new_core + w[s + len(c):]


def change_ratio(a: str, b: str) -> float:
    return editdistance.eval(a, b) / max(1, len(a))


# =========================================================================== n-граммы
def ngram_correct(text: str, lm, k: int = 5, max_dist: float = 2.0, protect: set[int] | None = None) -> CorrectionResult:
    words = text.split(" ")
    res = CorrectionResult(text)
    protect = protect or set()
    for i, w in enumerate(words):
        c = _core(w).lower()
        if len(c) < 3 or any(ch.isdigit() for ch in c) or i in protect:
            continue
        if c in lm.words:
            res.ngram_choice[i] = _core(w)
            continue
        sug = lm.suggest(w, k=k, max_dist=max_dist)
        if not sug:
            continue
        best = sug[0][0]
        res.ngram_choice[i] = _core(best)
        if _core(best).lower() != c and _core(best).lower() in lm.words:
            new = _replace_word(words, i, _core(best))
            res.edits.append(Edit(i, w, new, "ngram", "слово вне словаря; ближайший вариант по n-граммам",
                                  sug[0][1]))
            words[i] = new
    res.text = " ".join(words)
    return res


# =========================================================================== LLM
class LLMCorrector:
    _cache: dict = {}

    def __init__(self, cfg: dict | None = None):
        self.cfg = (cfg or load_config())["llm"]
        self.backend = self.cfg["backend"]
        self.available, self.error = True, None
        self.model_name = self.cfg["model"] if self.backend == "transformers" else self.cfg["ollama_model"]

    # ---------------------------------------------------------------- загрузка
    def _load(self):
        key = self.model_name
        if key in self._cache:
            return self._cache[key]
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = get_device()
        tok = AutoTokenizer.from_pretrained(self.model_name)
        model = AutoModelForCausalLM.from_pretrained(
            self.model_name, dtype=torch.float16 if device == "cuda" else torch.float32)
        model = model.to(device).eval()
        self._cache[key] = (tok, model, device)
        return self._cache[key]

    def _chat(self, user: str) -> str:
        if self.backend == "ollama":
            import os
            import urllib.request

            url = os.environ.get("OLLAMA_URL", self.cfg["ollama_url"]) + "/api/chat"
            body = json.dumps({"model": self.model_name, "stream": False, "think": False,
                               "options": {"temperature": self.cfg["temperature"]},
                               "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                            {"role": "user", "content": user}]}).encode()
            req = urllib.request.Request(url, body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())["message"]["content"]
        import torch

        tok, model, device = self._load()
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok(prompt, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=self.cfg["max_new_tokens"], do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

    @property
    def version(self) -> str:
        return f"{self.backend}:{self.model_name}"

    # ---------------------------------------------------------------- коррекция строки
    def correct(self, text: str, context_before: list[str], context_after: list[str],
                hints: dict[int, list[str]] | None = None, protect: set[int] | None = None) -> CorrectionResult:
        res = CorrectionResult(text)
        words = text.split(" ")
        if not text.strip():
            return res
        user = "Контекст (соседние строки, не исправлять):\n"
        user += "\n".join(f"  {l}" for l in context_before[-2:]) or "  —"
        user += f"\n\nСТРОКА ДЛЯ ПРОВЕРКИ:\n{text}\n"
        if context_after:
            user += "\nСледующая строка (не исправлять):\n  " + "\n  ".join(context_after[:2]) + "\n"
        if hints:
            user += "\nВарианты распознавателя и словаря для сомнительных слов:\n"
            for i, cands in hints.items():
                if i < len(words):
                    user += f"  {words[i]}: {', '.join(dict.fromkeys(cands))}\n"
        user += "\nВерни JSON-массив правок."
        t0 = time.perf_counter()
        try:
            raw = self._chat(user)
        except Exception as e:  # noqa: BLE001 — нет модели / памяти / сети
            self.available, self.error = False, repr(e)[:300]
            res.notes.append(f"LLM недоступна: {self.error}")
            return res
        res.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        edits = parse_llm_json(raw)
        if edits is None:
            res.notes.append(f"LLM вернула не-JSON: {raw[:120]!r}")
            return res
        protect = protect or set()
        for e in edits:
            orig, corr = str(e.get("original", "")).strip(), str(e.get("corrected", "")).strip()
            if not orig or not corr or orig == corr:
                continue
            idx = next((i for i, w in enumerate(words) if w == orig or _core(w) == _core(orig)), None)
            if idx is None:
                res.rejected.append({"edit": e, "why": "слова нет в строке"})
                continue
            if " " in corr.strip():
                res.rejected.append({"edit": e, "why": "LLM пытается вставить/объединить слова"})
                continue
            if idx in protect:
                res.rejected.append({"edit": e, "why": "слово подтверждено пользователем"})
                continue
            new_word = _replace_word(words, idx, _core(corr))
            if change_ratio(_core(words[idx]), _core(new_word)) > 0.6:
                res.rejected.append({"edit": e, "why": "правка меняет слово больше чем на 60 %"})
                continue
            res.llm_choice[idx] = _core(new_word)
            res.edits.append(Edit(idx, words[idx], new_word, "llm", str(e.get("reason", ""))[:200]))
            words[idx] = new_word
        new_text = " ".join(words)
        if change_ratio(text, new_text) > self.cfg["max_change_ratio"]:
            res.rejected.append({"edit": [x.to_dict() for x in res.edits],
                                 "why": f"суммарная правка > {self.cfg['max_change_ratio']:.0%} символов строки"})
            res.edits, res.llm_choice = [], {}
            res.notes.append("правка LLM отклонена: защита от галлюцинаций")
            return res
        res.text = new_text
        for i, w in enumerate(words):
            res.llm_choice.setdefault(i, _core(w))
        return res


def parse_llm_json(raw: str) -> list[dict] | None:
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    m = re.search(r"\[.*\]", raw, flags=re.S)
    if not m:
        return [] if raw.strip() in ("", "[]") else None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else None


# =========================================================================== общий интерфейс
def correct_lines(texts: list[str], mode: str, lm=None, llm: LLMCorrector | None = None,
                  nbest: list[list[str]] | None = None, protect: list[set[int]] | None = None,
                  context: int = 1) -> list[CorrectionResult]:
    """Исправляет строки страницы в порядке чтения. nbest[i] — альтернативы распознавателя для строки i."""
    out = []
    protect = protect or [set() for _ in texts]
    for i, text in enumerate(texts):
        cur = CorrectionResult(text)
        if mode in ("ngram", "ngram+llm") and lm is not None:
            cur = ngram_correct(text, lm, protect=protect[i])
        elif mode in ("ngram", "ngram+llm"):
            cur.notes.append("n-граммная модель не загружена")
        if mode in ("llm", "ngram+llm"):
            if llm is not None and llm.available:
                hints = {}
                if mode == "ngram+llm":
                    words = cur.text.split(" ")
                    for e in cur.edits:
                        hints.setdefault(e.word_index, []).extend([_core(e.original), _core(e.corrected)])
                    if nbest and nbest[i]:
                        for alt in nbest[i][1:3]:
                            aw = alt.split(" ")
                            if len(aw) == len(words):
                                for j, (a, b) in enumerate(zip(words, aw)):
                                    if a != b:
                                        hints.setdefault(j, []).extend([_core(a), _core(b)])
                before = [r.text for r in out[-context:]] if context else []
                after = texts[i + 1: i + 1 + context] if context else []
                lr = llm.correct(cur.text, before, after, hints or None, protect[i])
                cur.edits += lr.edits
                cur.rejected += lr.rejected
                cur.llm_choice = lr.llm_choice
                cur.notes += lr.notes
                cur.latency_ms += lr.latency_ms
                cur.text = lr.text
                if not llm.available and lm is not None and mode == "llm":
                    fb = ngram_correct(text, lm, protect=protect[i])
                    cur.text, cur.edits, cur.ngram_choice = fb.text, fb.edits, fb.ngram_choice
                    cur.notes.append("fallback: n-граммы вместо LLM")
            else:
                cur.notes.append("LLM отключена или недоступна — используются только n-граммы")
                if mode == "llm" and lm is not None:
                    fb = ngram_correct(text, lm, protect=protect[i])
                    cur.text, cur.edits, cur.ngram_choice = fb.text, fb.edits, fb.ngram_choice
                    cur.notes.append("fallback: n-граммы вместо LLM")
        out.append(cur)
    return out
