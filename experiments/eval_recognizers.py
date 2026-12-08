"""Сравнение распознавателей на ОДНОЙ И ТОЙ ЖЕ тестовой выборке.

    python -m experiments.eval_recognizers [--seed 42] [--n-notebooks 500] [--skip-trocr]

Варианты: CRNN greedy, CRNN beam search, CRNN beam search + символьная n-граммная LM, TrOCR.
Выборки: test (100 реальных рукописных казахских слов OCRBench — независимый источник), test_kohtd
(подвыборка слов из отложенных экзаменационных работ KOHTD — другие авторы) и test_notebooks
(подвыборка реальных строк тетрадей — русский текст).
Метрики: CER, WER, задержка на строку (среднее, p95), размер модели. Предсказания сохраняются
в results/predictions/<вариант>__<выборка>.jsonl. Итог: results/recognizers.json.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from experiments.common import load_images, load_json, load_split, run_meta, save_json, save_predictions
from src.config import load_config, resolve, set_seed
from src.eval.metrics import cer, wer
from src.pipeline.recognize import CRNNRecognizer, TrOCRRecognizer

KK = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")


def model_size(rec) -> dict:
    m = rec.model
    params = sum(p.numel() for p in m.parameters())
    if isinstance(rec, CRNNRecognizer):
        mb = Path(rec.ckpt_path).stat().st_size / 1e6
    else:
        mb = params * 4 / 1e6  # fp32-эквивалент
    return {"params": int(params), "size_mb": round(mb, 1)}


def evaluate(rec, recs: list[dict], imgs: list, variant: str, split: str) -> dict:
    t0 = time.perf_counter()
    hyps = rec.predict(imgs)
    total = time.perf_counter() - t0
    refs = [r["text"] for r in recs]
    out = [h.text for h in hyps]
    save_predictions(variant, split, recs, hyps)
    lat = np.array([h.latency_ms for h in hyps])
    # CER на словах/строках, содержащих казахские буквы — отдельно
    kk_idx = [i for i, r in enumerate(refs) if any(c in KK for c in r)]
    return {"n": len(recs), "cer": round(cer(refs, out), 4), "wer": round(wer(refs, out), 4),
            "cer_with_kazakh_letters": round(cer([refs[i] for i in kk_idx], [out[i] for i in kk_idx]), 4) if kk_idx else None,
            "n_with_kazakh_letters": len(kk_idx),
            "exact_match": round(float(np.mean([a == b for a, b in zip(refs, out)])), 4),
            "latency_ms_mean": round(float(lat.mean()), 2), "latency_ms_p95": round(float(np.percentile(lat, 95)), 2),
            "wall_time_s": round(total, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--n-notebooks", type=int, default=500)
    ap.add_argument("--n-kohtd", type=int, default=2000)
    ap.add_argument("--skip-trocr", action="store_true")
    ap.add_argument("--trocr-model", default=None)
    args = ap.parse_args()
    cfg = load_config()
    seed = set_seed(args.seed)
    splits = {"test": load_split("test"), "test_kohtd": load_split("test_kohtd", args.n_kohtd, seed),
              "test_notebooks": load_split("test_notebooks", args.n_notebooks, seed)}
    images = {k: load_images(v) for k, v in splits.items()}

    variants = {
        "crnn_greedy": lambda: CRNNRecognizer(decode="greedy", use_lm=False, cfg=cfg),
        "crnn_beam": lambda: CRNNRecognizer(decode="beam", use_lm=False, cfg=cfg),
        "crnn_beam_lm": lambda: CRNNRecognizer(decode="beam", use_lm=True, cfg=cfg),
    }
    trocr_name = args.trocr_model
    if not trocr_name:
        sel = load_json("trocr_selection.json")
        trocr_name = (sel or {}).get("selected") or cfg["recognize"]["trocr"]["name"]
    if not args.skip_trocr:
        variants["trocr"] = lambda: TrOCRRecognizer(trocr_name, cfg=cfg)

    res = {"meta": run_meta(seed, n_notebooks=args.n_notebooks, n_kohtd=args.n_kohtd, decode_params=cfg["decode"],
                            trocr_model=trocr_name), "variants": {}}
    for name, make in variants.items():
        rec = make()
        info = {"version": rec.version, **model_size(rec)}
        if isinstance(rec, CRNNRecognizer):
            info["checkpoint"] = str(Path(rec.ckpt_path).relative_to(resolve(".")))
            info["checkpoint_meta"] = rec.meta
        for split, recs in splits.items():
            info[split] = evaluate(rec, recs, images[split], name, split)
            print(f"{name:13s} {split:15s} CER {info[split]['cer']:.4f}  WER {info[split]['wer']:.4f}  "
                  f"{info[split]['latency_ms_mean']:.1f} мс/строку", flush=True)
        res["variants"][name] = info
        del rec
    out = save_json(res, "recognizers.json")
    print("->", out)


if __name__ == "__main__":
    main()
