import math

import numpy as np

from src.pipeline.decode import align_char_probs, beam_search, greedy_decode

ALPHA = ["а", "б", "қ"]


def _lp(seq, C=4, p=0.9):
    """Логарифмы вероятностей: на шаге t наиболее вероятен класс seq[t]."""
    out = np.full((len(seq), C), math.log((1 - p) / (C - 1)))
    for t, k in enumerate(seq):
        out[t, k] = math.log(p)
    return out


def test_greedy_collapses_repeats_and_blanks():
    ids, probs = greedy_decode(_lp([1, 1, 0, 1, 2, 2, 0, 3]))
    assert ids == [1, 1, 2, 3]
    assert len(probs) == 4


def test_beam_matches_greedy_on_peaky_input():
    lp = _lp([1, 0, 2, 2, 0, 3])
    nb = beam_search(lp, ALPHA, beam_width=5, nbest=3)
    assert nb[0][0] == "абқ"
    assert len(nb) <= 3 and nb[0][1] >= nb[-1][1]


def test_beam_returns_nbest_alternatives():
    lp = np.log(np.array([[0.1, 0.5, 0.4, 0.0001], [0.9, 0.05, 0.05, 0.0001]]))
    texts = [t for t, _ in beam_search(lp, ALPHA, beam_width=5, nbest=3)]
    assert "а" in texts and "б" in texts


class _LM:
    """Игрушечная LM, которая «любит» букву қ."""

    def logprob(self, c, ctx):
        return 0.0 if c in ("қ", "\x03") else -5.0


def test_beam_lm_fusion_changes_ranking():
    lp = np.log(np.array([[0.05, 0.5, 0.0001, 0.45], [0.98, 0.01, 0.0001, 0.01]]))
    assert beam_search(lp, ALPHA, 5, 3)[0][0] == "а"
    assert beam_search(lp, ALPHA, 5, 3, lm=_LM(), alpha=1.0, beta=0.0)[0][0] == "қ"


def test_align_char_probs():
    assert align_char_probs("абв", "абв", [0.9, 0.8, 0.7], 0.1) == [0.9, 0.8, 0.7]
    assert align_char_probs("абг", "абв", [0.9, 0.8, 0.7], 0.1) == [0.9, 0.8, 0.1]
