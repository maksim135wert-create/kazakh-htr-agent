from src.data.text_norm import TextNormalizer
from src.pipeline.ngram_lm import NgramLM, weighted_edit_distance


def test_normalizer_homoglyphs_spaces_oov():
    n = TextNormalizer()
    assert n.normalize("Kaзaқ  тiлi") == "Казақ тілі"      # латиница → кириллица, лишние пробелы
    assert n.normalize("тест☺") == "тест"                    # символ вне алфавита удалён
    assert n.oov_ratio("абв") == 0


def test_weighted_edit_distance_kazakh_pairs_cheaper():
    assert weighted_edit_distance("казак", "қазақ") < weighted_edit_distance("казак", "базар")


def test_ngram_lm_prefers_seen_text_and_suggests():
    lines = ["қазақстан тарихы", "қазақстан республикасы", "тарихы бай ел"] * 20
    lm = NgramLM(order=4).fit(lines, min_word_freq=1)
    assert lm.score("қазақстан") > lm.score("казакстан")
    assert lm.suggest("казакстан", 3)[0][0] == "қазақстан"
    assert lm.suggest("Казакстан", 1)[0][0] == "Қазақстан"     # регистр сохраняется
