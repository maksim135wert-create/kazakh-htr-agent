"""Выбор готовой модели TrOCR по CER на ВАЛИДАЦИОННОЙ выборке (тест не используется).

    python -m experiments.select_trocr [--n 150 --device cpu]

Кандидаты — recognize.trocr.candidates в конфиге. Подвыборка val: поровну реальные строки тетрадей,
синтетические казахские строки (с казахскими буквами) и реальные казахские слова KOHTD (val-работы). Результат: results/trocr_selection.json.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from datetime import datetime

import cv2

from src.config import load_config, resolve, set_seed
from src.eval.metrics import cer, wer
from src.imgio import imread
from src.pipeline.recognize import TrOCRRecognizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--beams", type=int, default=3)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    seed = set_seed(args.seed)
    rng = random.Random(seed)
    val = [json.loads(l) for l in open(resolve(cfg["paths"]["splits"]) / "val.jsonl", encoding="utf-8")]
    nb = [r for r in val if r["source"] == "school_notebooks_ru"]
    sy = [r for r in val if r["source"] == "synthetic_kk" and any(c in "әғқңөұүһіӘҒҚҢӨҰҮҺІ" for c in r["text"])]
    kh = [r for r in val if r["source"] == "kohtd"]
    k = args.n // 3
    sample = rng.sample(nb, k) + rng.sample(sy, k) + rng.sample(kh, args.n - 2 * k)
    imgs = [imread(resolve(r["image"]), cv2.IMREAD_GRAYSCALE) for r in sample]
    refs = [r["text"] for r in sample]
    res = {"created": datetime.now().isoformat(timespec="seconds"), "seed": seed, "n": len(sample),
           "split": "val", "beams": args.beams, "device": args.device, "candidates": {}}
    for name in cfg["recognize"]["trocr"]["candidates"]:
        t0 = time.time()
        try:
            rec = TrOCRRecognizer(name, num_beams=args.beams, nbest=1, device=args.device, cfg=cfg)
            hyps = [h.text for h in rec.predict(imgs)]
        except Exception as e:  # noqa: BLE001
            res["candidates"][name] = {"error": repr(e)[:300]}
            print(name, "ERROR", e)
            continue
        idx_nb = [i for i, r in enumerate(sample) if r["source"] == "school_notebooks_ru"]
        idx_sy = [i for i, r in enumerate(sample) if r["source"] == "synthetic_kk"]
        idx_kh = [i for i, r in enumerate(sample) if r["source"] == "kohtd"]
        r = {"cer": round(cer(refs, hyps), 4), "wer": round(wer(refs, hyps), 4),
             "cer_notebooks": round(cer([refs[i] for i in idx_nb], [hyps[i] for i in idx_nb]), 4),
             "cer_synth_kk": round(cer([refs[i] for i in idx_sy], [hyps[i] for i in idx_sy]), 4),
             "cer_kohtd": round(cer([refs[i] for i in idx_kh], [hyps[i] for i in idx_kh]), 4),
             "sec_per_line": round((time.time() - t0) / len(sample), 3),
             "examples": [{"ref": refs[i], "hyp": hyps[i]} for i in (idx_nb[:3] + idx_sy[:3] + idx_kh[:3])]}
        res["candidates"][name] = r
        print(name, {k: v for k, v in r.items() if k != "examples"}, flush=True)
        del rec
        TrOCRRecognizer._cache.clear()
    ok = {k: v for k, v in res["candidates"].items() if "cer" in v}
    res["selected"] = min(ok, key=lambda k: ok[k]["cer"]) if ok else None
    out = resolve(cfg["paths"]["results"]) / "trocr_selection.json"
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("selected:", res["selected"], "->", out)


if __name__ == "__main__":
    main()
