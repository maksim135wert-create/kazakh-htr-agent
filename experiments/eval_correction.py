"""CER/WER для выбранной модели ДО и ПОСЛЕ коррекции + новые ошибки, внесённые коррекцией.

    python -m experiments.eval_correction --base crnn_beam_lm [--modes none ngram llm ngram+llm]

Данные: те же 100 тестовых слов (results/predictions/<base>__test.jsonl из eval_recognizers).
Для контекста слова собираются в строки и страницы по раскладке составных страниц (pages_kk.jsonl):
коррекция видит строку и соседние строки, а метрики считаются по тем же 100 словам.
Пробелы внутри предсказания одного слова удаляются одинаково для всех режимов (единица теста — слово).
«Новая ошибка» — слово, верное до коррекции и неверное после; «исправлено» — наоборот.
Итог: results/correction.json.
"""
from __future__ import annotations

import argparse
import json
import time

from experiments.common import load_predictions, run_meta, save_json
from src.config import load_config, resolve, set_seed
from src.eval.metrics import cer, cer_one, wer
from src.pipeline.llm_correct import LLMCorrector, correct_lines
from src.pipeline.ngram_lm import load_lm


def build_pages(preds: dict[str, dict]) -> list[dict]:
    pages = [json.loads(l) for l in open(resolve("data/processed/pages_kk.jsonl"), encoding="utf-8")]
    out = []
    for p in pages:
        lines = []
        for l in p["lines"]:
            ids = l["word_ids"]
            hyp_words = [preds[i]["hyp"].replace(" ", "") or "?" for i in ids]
            lines.append({"word_ids": ids, "hyp": " ".join(hyp_words), "ref": l["text"],
                          "nbest": [" ".join((preds[i]["nbest"][k] if k < len(preds[i]["nbest"]) else preds[i]["hyp"])
                                             .replace(" ", "") or "?" for i in ids) for k in range(3)]})
        out.append({"page_id": p["page_id"], "lines": lines})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="crnn_beam_lm")
    ap.add_argument("--modes", nargs="*", default=["none", "ngram", "llm", "ngram+llm"])
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    seed = set_seed(args.seed)
    preds = {r["id"]: r for r in load_predictions(args.base, "test")}
    pages = build_pages(preds)
    lm = load_lm(cfg)
    llm = LLMCorrector(cfg) if any("llm" in m for m in args.modes) else None
    word_ids = [i for p in pages for l in p["lines"] for i in l["word_ids"]]
    refs = [preds[i]["ref"] for i in word_ids]
    before = {i: preds[i]["hyp"].replace(" ", "") for i in word_ids}

    res = {"meta": run_meta(seed, base=args.base, llm=llm.version if llm else None,
                            ngram=lm.meta if lm else None, max_change_ratio=cfg["llm"]["max_change_ratio"]),
           "modes": {}}
    for mode in args.modes:
        t0 = time.perf_counter()
        after, edits_log, notes = {}, [], []
        for p in pages:
            texts = [l["hyp"] for l in p["lines"]]
            results = correct_lines(texts, mode, lm, llm if "llm" in mode else None,
                                    [l["nbest"] for l in p["lines"]], context=cfg["llm"]["context_lines"])
            for l, r in zip(p["lines"], results):
                words = r.text.split(" ")
                if len(words) != len(l["word_ids"]):   # коррекция не должна менять число слов
                    words = l["hyp"].split(" ")
                    notes.append(f"{p['page_id']}: число слов изменилось — правка строки отброшена")
                for wid, w in zip(l["word_ids"], words):
                    after[wid] = w
                for e in r.edits:
                    edits_log.append({"page": p["page_id"], **e.to_dict()})
                notes += r.notes
        hyps = [after[i] for i in word_ids]
        new_err = [{"id": i, "ref": preds[i]["ref"], "before": before[i], "after": after[i]}
                   for i in word_ids if before[i] == preds[i]["ref"] and after[i] != preds[i]["ref"]]
        fixed = [{"id": i, "ref": preds[i]["ref"], "before": before[i], "after": after[i]}
                 for i in word_ids if before[i] != preds[i]["ref"] and after[i] == preds[i]["ref"]]
        worse = [{"id": i, "ref": preds[i]["ref"], "before": before[i], "after": after[i]}
                 for i in word_ids if cer_one(preds[i]["ref"], after[i]) > cer_one(preds[i]["ref"], before[i])]
        res["modes"][mode] = {
            "cer": round(cer(refs, hyps), 4), "wer": round(wer(refs, hyps), 4),
            "n_words": len(refs), "n_edits": len(edits_log), "n_fixed": len(fixed),
            "n_new_errors": len(new_err), "n_worse_cer": len(worse),
            "new_errors": new_err, "fixed": fixed, "worse": worse[:20], "edits": edits_log[:60],
            "notes": sorted(set(notes))[:20], "time_s": round(time.perf_counter() - t0, 2),
            "predictions": {i: after[i] for i in word_ids}}
        m = res["modes"][mode]
        print(f"{mode:10s} CER {m['cer']:.4f} WER {m['wer']:.4f} правок {m['n_edits']} исправлено {m['n_fixed']} "
              f"новых ошибок {m['n_new_errors']} ({m['time_s']} с)", flush=True)
    out = save_json(res, "correction.json")
    print("->", out)


if __name__ == "__main__":
    main()
