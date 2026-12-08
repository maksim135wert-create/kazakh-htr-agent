"""Этап 2: проверка предобработки, DBNet и сегментации строк на эталонных страницах.

    python -m experiments.check_segmentation [--n-notebooks 30] [--sauvola auto]

Страницы: все составные казахские страницы (pages_kk.jsonl) + N страниц тетрадей из test-разбиения.
Метрики: recall/precision строк при IoU ≥ 0.5, доля страниц с правильным порядком чтения, время.
Визуализации: out/debug/<page_id>_lines.png (+ _binary.png, если применялась Саувола).
Результат: results/segmentation.json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime

import cv2
import numpy as np

from src.config import load_config, resolve, set_seed
from src.eval.metrics import segmentation_scores
from src.imgio import imwrite
from src.pipeline.detect import DBNetDetector
from src.pipeline.preprocess import load_page, preprocess_page, rotate
from src.pipeline.segment_lines import draw_lines, segment_lines


def rotate_box(b, angle: float, shape) -> list[int]:
    """Поворачивает bbox так же, как preprocess.rotate поворачивает страницу; возвращает охватывающий bbox."""
    h, w = shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    pts = np.array([[b[0], b[1], 1], [b[2], b[1], 1], [b[0], b[3], 1], [b[2], b[3], 1]], np.float32)
    r = pts @ M.T
    return [int(r[:, 0].min()), int(r[:, 1].min()), int(r[:, 0].max()), int(r[:, 1].max())]


def run(pages: list[dict], cfg: dict, sauvola_mode: str, debug_dir, save_debug: int) -> list[dict]:
    det = DBNetDetector(cfg["detect"]["arch"], min_box_area=cfg["detect"]["min_box_area"])
    rows = []
    for i, p in enumerate(pages):
        t0 = time.perf_counter()
        img = load_page(resolve(p["image"]))
        pre = preprocess_page(img, cfg["preprocess"], sauvola_mode=sauvola_mode)
        t1 = time.perf_counter()
        regions = det.detect(pre.enhanced)
        t2 = time.perf_counter()
        lines = segment_lines(pre.gray, regions, cfg["segment"], pre.binary)
        t3 = time.perf_counter()
        # Найденные строки — в координатах выровненной (deskew) страницы. Эталон тетрадей задан
        # в координатах исходного фото — поворачиваем его тем же углом. Эталон составных страниц
        # задан для ровной страницы (до искусственного наклона) — его не трогаем.
        gt = [l["bbox"] for l in p["lines"]]
        if p.get("gt_frame", "original") == "original" and abs(pre.skew_deg) >= 0.25:
            gt = [rotate_box(b, pre.skew_deg, img.shape[:2]) for b in gt]
        sc = segmentation_scores(gt, [l.bbox for l in lines])
        rows.append({"page_id": p["page_id"], "source": p.get("source", "school_notebooks_ru"),
                     "style": p.get("style", "photo"), "sauvola_used": pre.sauvola_used,
                     "sauvola_reason": pre.params["reason"], "skew_deg": pre.skew_deg,
                     "quality": pre.quality.__dict__, "n_regions": len(regions),
                     **{k: v for k, v in sc.items() if k != "matches"},
                     "t_preprocess_s": round(t1 - t0, 3), "t_detect_s": round(t2 - t1, 3),
                     "t_segment_s": round(t3 - t2, 3)})
        if i < save_debug:
            vis = draw_lines(pre.gray, lines)
            scale = 1600 / max(vis.shape[:2])
            imwrite(debug_dir / f"{p['page_id']}_lines.png", cv2.resize(vis, None, fx=min(1, scale), fy=min(1, scale)))
            if pre.binary is not None:
                b = pre.binary
                imwrite(debug_dir / f"{p['page_id']}_binary.png", cv2.resize(b, None, fx=min(1, scale), fy=min(1, scale)))
            ldir = debug_dir / p["page_id"] / "lines"
            ldir.mkdir(parents=True, exist_ok=True)
            for ln in lines:
                imwrite(ldir / f"{ln.line_id}.png", ln.image)
    return rows


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}
    return {"n_pages": len(rows),
            "line_recall": round(sum(r["tp"] for r in rows) / max(1, sum(r["n_gt"] for r in rows)), 4),
            "line_precision": round(sum(r["tp"] for r in rows) / max(1, sum(r["n_pred"] for r in rows)), 4),
            "pages_all_lines_found": round(sum(r["all_found"] for r in rows) / len(rows), 4),
            "pages_order_ok": round(sum(r["order_ok"] for r in rows) / len(rows), 4),
            "sauvola_used_share": round(sum(r["sauvola_used"] for r in rows) / len(rows), 4),
            "mean_time_s": round(statistics.mean(r["t_preprocess_s"] + r["t_detect_s"] + r["t_segment_s"] for r in rows), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-notebooks", type=int, default=30)
    ap.add_argument("--sauvola", default=None, help="always | never | auto (по умолчанию из конфига)")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--save-debug", type=int, default=6)
    args = ap.parse_args()
    cfg = load_config()
    seed = set_seed(args.seed)
    mode = args.sauvola or cfg["preprocess"]["sauvola"]
    proc = resolve(cfg["paths"]["data_processed"])
    kk = [json.loads(l) for l in open(proc / "pages_kk.jsonl", encoding="utf-8")]
    nb = [json.loads(l) for l in open(proc / "pages_notebooks.jsonl", encoding="utf-8")]
    nb = [p for p in nb if p["split"] == "test"][: args.n_notebooks]
    debug = resolve(cfg["paths"]["out"]) / "debug"
    debug.mkdir(parents=True, exist_ok=True)
    rows_kk = run(kk, cfg, mode, debug, args.save_debug)
    rows_nb = run(nb, cfg, mode, debug, args.save_debug)
    det = DBNetDetector(cfg["detect"]["arch"])
    res = {"created": datetime.now().isoformat(timespec="seconds"), "seed": seed, "detector": det.version,
           "device": det.device, "sauvola_mode": mode, "params": {"preprocess": cfg["preprocess"], "segment": cfg["segment"]},
           "summary": {"kk_composite": summarize(rows_kk), "notebooks_test": summarize(rows_nb)},
           "pages": rows_kk + rows_nb}
    out = resolve(cfg["paths"]["results"]) / f"segmentation_{mode}.json"
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(res["summary"], ensure_ascii=False, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
