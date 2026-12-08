"""Символьная n-граммная языковая модель (интерполированное сглаживание Кнезера–Нея или add-k)
и подбор вариантов для редких/ошибочно распознанных слов.

    python -m src.pipeline.ngram_lm --train          # обучить на корпусе kk-Википедии и сохранить

Модель работает в нижнем регистре; '\x02' — начало, '\x03' — конец строки.
score(text)        — суммарный натуральный логарифм вероятности текста;
logprob(c, ctx)    — log P(c | последние n-1 символов ctx) — используется в CTC beam search;
suggest(word, k)   — кандидаты из словаря корпуса по взвешенному редакционному расстоянию
                     (замены в казахских парах-двойниках дешевле) + LM-скор + частота.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import pickle
import re
import time
from datetime import datetime
from pathlib import Path

import editdistance

from src.config import load_config, resolve

BOS, EOS = "\x02", "\x03"
# пары, которые рукописный распознаватель путает чаще всего (казахская буква ↔ русская «двойник»)
CONFUSABLE = {frozenset(p) for p in [("і", "и"), ("ү", "у"), ("ұ", "у"), ("ү", "ұ"), ("қ", "к"), ("ң", "н"),
                                     ("ғ", "г"), ("ө", "о"), ("ә", "а"), ("һ", "х"), ("і", "1"), ("о", "0"),
                                     ("з", "3"), ("б", "6"), ("ш", "щ"), ("е", "ё"), ("ь", "ъ"), ("и", "й")]}
_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)


def weighted_edit_distance(a: str, b: str, conf_cost: float = 0.4) -> float:
    """Левенштейн, где замена внутри пары-двойника стоит conf_cost вместо 1."""
    a, b = a.lower(), b.lower()
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [float(i)] + [0.0] * len(b)
        for j, cb in enumerate(b, 1):
            sub = 0.0 if ca == cb else (conf_cost if frozenset((ca, cb)) in CONFUSABLE else 1.0)
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + sub)
        prev = cur
    return prev[-1]


class NgramLM:
    def __init__(self, order: int = 5, smoothing: str = "kneser_ney", discount: float = 0.75, add_k: float = 0.01):
        self.order, self.smoothing, self.D, self.k = order, smoothing, discount, add_k
        self.tables: list[dict[str, dict[str, int]]] = []   # по порядкам 1..n: context -> {char: count}
        self.totals: list[dict[str, int]] = []
        self.n_types: list[dict[str, int]] = []
        self.vocab_chars: set[str] = set()
        self.words: dict[str, int] = {}
        self.meta: dict = {}
        self._cache: dict = {}

    # ------------------------------------------------------------------ обучение
    def fit(self, lines: list[str], min_word_freq: int = 2) -> "NgramLM":
        n = self.order
        raw = collections.Counter()
        words = collections.Counter()
        for line in lines:
            line = line.lower()
            words.update(w for w in _WORD.findall(line) if len(w) >= 2)
            s = BOS * (n - 1) + line + EOS
            for i in range(n - 1, len(s)):
                raw[s[i - n + 1: i + 1]] += 1
        self.vocab_chars = {c for g in raw for c in g if c != BOS}
        # таблица высшего порядка — сырые частоты; низших — continuation counts (число разных левых соседей)
        grams = [collections.Counter() for _ in range(n + 1)]
        grams[n] = raw
        for k in range(n - 1, 0, -1):
            cont = collections.Counter()
            for g in grams[k + 1]:
                cont[g[1:]] += 1
            grams[k] = cont
        self.tables, self.totals, self.n_types = [{}], [{}], [{}]
        for k in range(1, n + 1):
            tab: dict[str, dict[str, int]] = collections.defaultdict(dict)
            for g, c in grams[k].items():
                tab[g[:-1]][g[-1]] = c
            self.tables.append(dict(tab))
            self.totals.append({h: sum(d.values()) for h, d in tab.items()})
            self.n_types.append({h: len(d) for h, d in tab.items()})
        self.words = {w: c for w, c in words.items() if c >= min_word_freq}
        self.meta = {"order": n, "smoothing": self.smoothing, "discount": self.D, "n_lines": len(lines),
                     "n_chars": sum(len(l) for l in lines), "vocab_chars": len(self.vocab_chars),
                     "vocab_words": len(self.words), "created": datetime.now().isoformat(timespec="seconds")}
        return self

    # ------------------------------------------------------------------ вероятности
    def _p(self, c: str, h: str, k: int) -> float:
        """P_k(c | h), len(h) == k-1, рекурсивная интерполяция."""
        V = len(self.vocab_chars) + 1
        if k == 0:
            return 1.0 / V
        tab = self.tables[k].get(h)
        if self.smoothing == "add_k":
            cnt = tab.get(c, 0) if tab else 0
            tot = self.totals[k].get(h, 0)
            if tot == 0:
                return self._p(c, h[1:], k - 1) if k > 1 else 1.0 / V
            return (cnt + self.k) / (tot + self.k * V)
        lower = self._p(c, h[1:], k - 1) if k > 1 else 1.0 / V
        if not tab:
            return lower
        tot = self.totals[k][h]
        cnt = tab.get(c, 0)
        return max(cnt - self.D, 0) / tot + self.D * self.n_types[k][h] / tot * lower

    def logprob(self, c: str, context: str) -> float:
        c = c.lower()
        h = (BOS * (self.order - 1) + context.lower())[-(self.order - 1):]
        key = (c, h)
        v = self._cache.get(key)
        if v is None:
            v = math.log(max(self._p(c, h, self.order), 1e-12))
            if len(self._cache) < 2_000_000:
                self._cache[key] = v
        return v

    def score(self, text: str, eos: bool = True) -> float:
        s, ctx = 0.0, ""
        for ch in text:
            s += self.logprob(ch, ctx)
            ctx += ch
        if eos:
            s += self.logprob(EOS, ctx)
        return s

    def perplexity(self, lines: list[str]) -> float:
        tot, n = 0.0, 0
        for l in lines:
            tot += self.score(l)
            n += len(l) + 1
        return math.exp(-tot / max(1, n))

    # ------------------------------------------------------------------ подбор вариантов
    def suggest(self, word: str, k: int = 5, max_dist: float = 2.0, lam: float = 2.0) -> list[tuple[str, float]]:
        """Кандидаты для слова: [(вариант, скор)] по убыванию; исходное слово включается, если есть в словаре.

        скор = LM(log P слова) / len + 0.3·log(частота) − lam·взвешенное_расстояние."""
        if not word:
            return []
        low = word.lower()
        prefix = "".join(ch for ch in low if not ch.isalpha())  # знаки препинания по краям сохраняем
        core = low.strip(".,:;!?\"'«»()-–—")
        if not core:
            return [(word, 0.0)]
        L = len(core)
        cands = []
        for w, f in self.words.items():
            if abs(len(w) - L) > max_dist:
                continue
            if editdistance.eval(core, w) > max_dist + 1:
                continue
            d = weighted_edit_distance(core, w)
            if d <= max_dist:
                cands.append((w, f, d))
        if core not in {c[0] for c in cands}:
            cands.append((core, self.words.get(core, 0), 0.0))
        scored = []
        for w, f, d in cands:
            lm = self.score(" " + w + " ", eos=False) / (len(w) + 2)
            scored.append((w, lm + 0.3 * math.log(f + 1) - lam * d))
        scored.sort(key=lambda x: -x[1])
        out = []
        for w, s in scored[:k]:
            out.append((_restore(word, core, w), round(s, 4)))
        return out

    # ------------------------------------------------------------------ сохранение
    def save(self, path: str | Path) -> None:
        state = {k: getattr(self, k) for k in ("order", "smoothing", "D", "k", "tables", "totals", "n_types",
                                               "vocab_chars", "words", "meta")}
        with open(path, "wb") as f:
            pickle.dump(state, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: str | Path) -> "NgramLM":
        with open(path, "rb") as f:
            st = pickle.load(f)
        lm = cls(st["order"], st["smoothing"], st["D"], st["k"])
        for k, v in st.items():
            setattr(lm, k, v)
        return lm


def _restore(original: str, core_low: str, cand: str) -> str:
    """Переносит регистр и окружающую пунктуацию исходного слова на кандидата."""
    i = original.lower().find(core_low)
    pre, post = (original[:i], original[i + len(core_low):]) if i >= 0 else ("", "")
    core_orig = original[i: i + len(core_low)] if i >= 0 else original
    if core_orig.isupper() and len(core_orig) > 1:
        cand = cand.upper()
    elif core_orig[:1].isupper():
        cand = cand[:1].upper() + cand[1:]
    return pre + cand + post


_LM_CACHE: dict = {}


def load_lm(cfg: dict | None = None) -> NgramLM | None:
    cfg = cfg or load_config()
    p = resolve(cfg["ngram"]["model_path"])
    if not p.exists():
        return None
    if str(p) not in _LM_CACHE:
        _LM_CACHE[str(p)] = NgramLM.load(p)
    return _LM_CACHE[str(p)]


def corpus_lines(path: Path, max_mb: float, normalizer) -> list[str]:
    lines, size = [], 0
    for l in open(path, encoding="utf-8"):
        doc = json.loads(l)
        for para in doc["text"].split("\n"):
            para = normalizer.normalize(para)
            if len(para) < 20:
                continue
            lines.append(para)
            size += len(para.encode("utf-8"))
        if size >= max_mb * 1e6:
            break
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--max-mb", type=float, default=16.0)  # байты UTF-8: ~2 байта на кириллический символ
    args = ap.parse_args()
    cfg = load_config()
    from src.data.text_norm import TextNormalizer

    if args.train:
        t0 = time.time()
        lines = corpus_lines(resolve(cfg["paths"]["data_raw"]) / "kk_wiki" / "corpus.jsonl", args.max_mb, TextNormalizer())
        held = lines[-500:]
        lm = NgramLM(cfg["ngram"]["order"], cfg["ngram"]["smoothing"], add_k=cfg["ngram"]["add_k"]).fit(lines[:-500])
        lm.meta["heldout_perplexity"] = round(lm.perplexity(held), 3)
        lm.meta["train_time_s"] = round(time.time() - t0, 1)
        out = resolve(cfg["ngram"]["model_path"])
        out.parent.mkdir(parents=True, exist_ok=True)
        lm.save(out)
        json.dump(lm.meta, open(out.with_suffix(".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps(lm.meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
