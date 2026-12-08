"""Декодирование выхода CTC: greedy и CTC prefix beam search с shallow fusion символьной n-граммной LM.

beam search: на каждом шаге t рассматриваются только символы с вероятностью > prune (ускорение);
при добавлении нового символа c к префиксу скор увеличивается на alpha·log P_LM(c | префикс) + beta.
Возвращается n-best: [(текст, лог-скор)], скоры включают LM-слагаемые.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

NEG_INF = -float("inf")


def _lse(*xs: float) -> float:
    m = max(xs)
    if m == NEG_INF:
        return NEG_INF
    return m + math.log(sum(math.exp(x - m) for x in xs))


def greedy_decode(log_probs: np.ndarray, blank: int = 0) -> tuple[list[int], list[float]]:
    """log_probs: (T, C). Возвращает индексы символов (без blank и повторов) и их вероятности."""
    best = log_probs.argmax(axis=1)
    probs = np.exp(log_probs.max(axis=1))
    ids, conf, prev = [], [], blank
    for t, k in enumerate(best):
        if k != blank and k != prev:
            ids.append(int(k))
            conf.append(float(probs[t]))
        elif k != blank and k == prev and conf:
            conf[-1] = max(conf[-1], float(probs[t]))
        prev = k
    return ids, conf


def beam_search(log_probs: np.ndarray, alphabet: list[str], beam_width: int = 10, nbest: int = 5,
                lm=None, alpha: float = 0.5, beta: float = 1.0, prune: float = 1e-3,
                blank: int = 0) -> list[tuple[str, float]]:
    """CTC prefix beam search. alphabet[i-1] — символ класса i (0 — blank).

    Каждому префиксу соответствуют две вероятности: окончания на blank (pb) и на символ (pnb), в логарифмах.
    LM-скор префикса хранится отдельно и добавляется при ранжировании."""
    T, C = log_probs.shape
    log_prune = math.log(prune)
    beams: dict[str, tuple[float, float]] = {"": (0.0, NEG_INF)}
    lm_score: dict[str, float] = {"": 0.0}

    def total(prefix: str) -> float:
        pb, pnb = beams[prefix]
        return _lse(pb, pnb) + lm_score.get(prefix, 0.0)

    for t in range(T):
        lp = log_probs[t]
        cand = np.where(lp > log_prune)[0]
        if len(cand) == 0:
            cand = np.array([int(lp.argmax())])
        nxt: dict[str, list[float]] = defaultdict(lambda: [NEG_INF, NEG_INF])
        for prefix, (pb, pnb) in beams.items():
            p_all = _lse(pb, pnb)
            for k in cand:
                p = float(lp[k])
                if k == blank:
                    e = nxt[prefix]
                    e[0] = _lse(e[0], p_all + p)
                    continue
                c = alphabet[k - 1]
                new = prefix + c
                last = prefix[-1] if prefix else None
                if c == last:
                    # повтор символа: без blank между ними — тот же префикс; через blank — новый символ
                    e = nxt[prefix]
                    e[1] = _lse(e[1], pnb + p)
                    e2 = nxt[new]
                    e2[1] = _lse(e2[1], pb + p)
                else:
                    e2 = nxt[new]
                    e2[1] = _lse(e2[1], p_all + p)
                if new not in lm_score:
                    lm_score[new] = lm_score.get(prefix, 0.0) + (
                        alpha * lm.logprob(c, prefix) + beta if lm is not None else 0.0)
        beams = {k: (v[0], v[1]) for k, v in nxt.items()}
        if len(beams) > beam_width:
            keep = sorted(beams, key=total, reverse=True)[:beam_width]
            beams = {k: beams[k] for k in keep}
    # конец строки: LM-вероятность символа конца
    final = []
    for prefix in beams:
        s = total(prefix)
        if lm is not None:
            from src.pipeline.ngram_lm import EOS

            s += alpha * lm.logprob(EOS, prefix)
        final.append((prefix, s))
    final.sort(key=lambda x: -x[1])
    return final[:nbest]


def align_char_probs(text: str, greedy_text: str, greedy_probs: list[float], fallback: float) -> list[float]:
    """Посимвольная уверенность для текста beam search: совпавшие с greedy символы получают
    вероятность greedy, изменённые/вставленные — fallback (апостериорная доля лучшей гипотезы)."""
    import difflib

    out = [fallback] * len(text)
    sm = difflib.SequenceMatcher(a=greedy_text, b=text, autojunk=False)
    for a, b, n in sm.get_matching_blocks():
        for i in range(n):
            out[b + i] = greedy_probs[a + i]
    return out
