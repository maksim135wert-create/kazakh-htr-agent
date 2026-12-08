"""Подготовка данных: вырезание строк, нормализация текста и изображений, синтетика.

    python -m src.data.prepare                       # все источники
    python -m src.data.prepare --only notebooks ocrbench synth --n-synth 60000

Выход: data/processed/<source>/*.png и data/processed/<source>.jsonl с записями
{"id", "page_id", "writer_id", "image", "text", "source", "split"}.
Для страниц тетрадей дополнительно data/processed/pages_notebooks.jsonl — эталон строк страницы
(bbox в порядке чтения + текст) для оценки детекции и сегментации.
Изображения строк: grayscale, высота data.line_height (64 px) с сохранением пропорций;
паддинг до общей ширины выполняется при формировании батча (src/training/dataset.py, pad_line_image).
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.config import load_config, resolve, set_seed
from src.imgio import imread, imwrite
from src.data.text_norm import TextNormalizer

WORD_CATS = {0, 1, 2}  # pupil_text, pupil_comment, teacher_comment
_LATIN_WORD = re.compile(r"[^Ѐ-ӿ]*[A-Za-z]{2,}[^Ѐ-ӿ]*")


def resize_to_height(img: np.ndarray, height: int, max_width: int | None = None) -> np.ndarray:
    h, w = img.shape[:2]
    new_w = max(8, int(round(w * height / h)))
    if max_width and new_w > max_width:
        new_w = max_width
    return cv2.resize(img, (new_w, height), interpolation=cv2.INTER_AREA if h > height else cv2.INTER_CUBIC)


def pad_line_image(img: np.ndarray, width: int, value: int = 255) -> np.ndarray:
    h, w = img.shape[:2]
    if w >= width:
        return img[:, :width]
    return np.pad(img, ((0, 0), (0, width - w)), constant_values=value)


def _rel(p: Path) -> str:
    return str(p.relative_to(resolve("."))).replace("\\", "/")


# --------------------------------------------------------------------------- notebooks
def prepare_notebooks(cfg: dict, norm: TextNormalizer) -> list[dict]:
    raw = resolve(cfg["paths"]["data_raw"]) / "school_notebooks_ru"
    out = resolve(cfg["paths"]["data_processed"]) / "notebooks"
    out.mkdir(parents=True, exist_ok=True)
    H, MAXW = cfg["data"]["line_height"], cfg["data"]["max_line_width"]
    selected = json.load(open(raw / "selected_pages.json", encoding="utf-8"))
    recs, pages = [], []
    skipped = collections.Counter()
    for split in ("train", "val", "test"):
        ann = json.load(open(raw / f"annotations_{split}.json", encoding="utf-8"))
        by_img = collections.defaultdict(list)
        for a in ann["annotations"]:
            if a["category_id"] in WORD_CATS:
                by_img[a["image_id"]].append(a)
        for im in tqdm(ann["images"], desc=f"notebooks/{split}"):
            fn = im["file_name"]
            if selected.get(fn) != split or not (raw / "images" / fn).exists():
                continue
            page = imread(str(raw / "images" / fn), cv2.IMREAD_GRAYSCALE)
            if page is None:
                skipped["bad_image"] += 1
                continue
            page_id = f"nb_{Path(fn).stem}"
            groups = collections.defaultdict(list)
            for a in by_img[im["id"]]:
                groups[a.get("group_id")].append(a)
            page_lines = []
            for gid, words in groups.items():
                polys = []
                for wd in words:
                    seg = wd["segmentation"][0] if wd["segmentation"] and isinstance(wd["segmentation"][0], list) else wd["segmentation"]
                    pts = np.array(seg, np.float32).reshape(-1, 2)
                    if len(pts) >= 3:
                        polys.append((pts, wd))
                if not polys:
                    continue
                if any((wd.get("attributes") or {}).get("occluded") for _, wd in polys):
                    skipped["occluded"] += 1
                    continue
                polys.sort(key=lambda pw: pw[0][:, 0].min())
                raw_text = " ".join(((wd.get("attributes") or {}).get("translation") or "") for _, wd in polys)
                # целиком латинское слово (англ. текст) или служебные пометки [..] — подпись не совпадёт
                # с изображением после фильтра, поэтому строка исключается целиком
                if any(_LATIN_WORD.fullmatch(w) for w in raw_text.split()):
                    skipped["latin_word"] += 1
                    continue
                text = norm.normalize(raw_text, drop_oov=False)
                if norm.oov_ratio(text) > 0:
                    for ch in text:
                        if ch not in norm.charset:
                            norm.oov[ch] += 1
                    skipped["oov_chars"] += 1
                    continue
                if not text:
                    skipped["empty_text"] += 1
                    continue
                allp = np.concatenate([p for p, _ in polys])
                x0, y0 = np.floor(allp.min(0)).astype(int)
                x1, y1 = np.ceil(allp.max(0)).astype(int)
                pad = 6
                x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
                x1, y1 = min(page.shape[1], x1 + pad), min(page.shape[0], y1 + pad)
                if x1 - x0 < 10 or y1 - y0 < 8:
                    skipped["tiny"] += 1
                    continue
                crop = page[y0:y1, x0:x1].copy()
                # маска по полигонам слов: всё вне них заливаем фоном (убираем соседние строки)
                mask = np.zeros_like(crop, np.uint8)
                for p, _ in polys:
                    cv2.fillPoly(mask, [np.round(p - [x0, y0]).astype(np.int32)], 255)
                mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
                bg = int(np.median(crop[mask == 0])) if (mask == 0).any() else 255
                crop[mask == 0] = bg
                line = resize_to_height(crop, H, MAXW)
                lid = f"{page_id}_g{gid}"
                p_out = out / f"{lid}.png"
                imwrite(str(p_out), line)
                rec = {"id": lid, "page_id": page_id, "writer_id": page_id, "image": _rel(p_out),
                       "text": text, "source": "school_notebooks_ru", "split": split,
                       "bbox": [int(x0), int(y0), int(x1), int(y1)]}
                recs.append(rec)
                page_lines.append({"line_id": lid, "bbox": rec["bbox"], "text": text})
            # порядок чтения эталона: сверху вниз по центру строки
            page_lines.sort(key=lambda l: ((l["bbox"][1] + l["bbox"][3]) / 2, l["bbox"][0]))
            pages.append({"page_id": page_id, "image": _rel(raw / "images" / fn), "split": split,
                          "width": im["width"], "height": im["height"], "lines": page_lines})
    with open(resolve(cfg["paths"]["data_processed"]) / "pages_notebooks.jsonl", "w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[notebooks] строк: {len(recs)}, страниц: {len(pages)}, пропущено: {dict(skipped)}")
    return recs


# --------------------------------------------------------------------------- OCRBench-Kazakh (тест)
def prepare_ocrbench(cfg: dict, norm: TextNormalizer) -> list[dict]:
    raw = resolve(cfg["paths"]["data_raw"]) / "ocrbench_kk"
    out = resolve(cfg["paths"]["data_processed"]) / "ocrbench_kk"
    out.mkdir(parents=True, exist_ok=True)
    H = cfg["data"]["line_height"]
    recs = []
    for l in open(raw / "labels.jsonl", encoding="utf-8"):
        r = json.loads(l)
        img = imread(str(resolve(r["image"])), cv2.IMREAD_GRAYSCALE)
        text = norm.normalize(r["text"])
        p_out = out / f"{r['id']}.png"
        imwrite(str(p_out), resize_to_height(img, H, cfg["data"]["max_line_width"]))
        # автор неизвестен — каждое изображение считается отдельной единицей; источник целиком только в test
        recs.append({"id": r["id"], "page_id": r["id"], "writer_id": "ocrbench_unknown", "image": _rel(p_out),
                     "text": text, "source": "ocrbench_kk", "split": "test",
                     "orig_image": r["image"]})
    print(f"[ocrbench] тестовых единиц: {len(recs)}")
    return recs


# --------------------------------------------------------------------------- KOHTD (реальная казахская рукопись)
def kohtd_paper_id(stem: str) -> str:
    """Идентификатор экзаменационной работы (= автора) по имени файла.
    «1538_004_007» → «1538»; «word_croped_<мусор>_20201013_9_9_1» → «wc_20201013_9»."""
    parts = stem.split("_")
    if parts[0] == "word":
        digits = [x for x in parts if x.isdigit()]
        return f"wc_{digits[0]}_{digits[1]}" if len(digits) >= 2 else "wc_" + "_".join(digits)
    return parts[0]


def _kohtd_one(args: tuple) -> dict | None:
    img_path, ann_path, out_dir, H, MAXW = args
    try:
        ann = json.load(open(ann_path, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    img = imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None or img.shape[0] < 5 or img.shape[1] < 5:
        return None
    stem = Path(img_path).stem
    out = Path(out_dir) / f"{stem}.png"
    imwrite(out, resize_to_height(img, H, MAXW))
    return {"stem": stem, "raw_text": ann.get("description", ""), "out": str(out)}


def prepare_kohtd(cfg: dict, norm: TextNormalizer, workers: int) -> list[dict]:
    raw = resolve(cfg["paths"]["data_raw"]) / "kohtd" / "KOHTD_dataset" / "HK_dataset"
    out = resolve(cfg["paths"]["data_processed"]) / "kohtd"
    out.mkdir(parents=True, exist_ok=True)
    H, MAXW = cfg["data"]["line_height"], cfg["data"]["max_line_width"]
    jobs = [(str(p), str(raw / "ann" / f"{p.stem}.json"), str(out), H, MAXW) for p in sorted((raw / "img").glob("*.jpg"))]
    recs, skipped = [], collections.Counter()
    with ProcessPoolExecutor(workers) as ex:
        for r in tqdm(ex.map(_kohtd_one, jobs, chunksize=256), total=len(jobs), desc="kohtd"):
            if r is None:
                skipped["bad_file"] += 1
                continue
            text = norm.normalize(r["raw_text"], drop_oov=False)
            if not text:
                skipped["empty_text"] += 1
                continue
            if norm.oov_ratio(text) > 0:
                for ch in text:
                    if ch not in norm.charset:
                        norm.oov[ch] += 1
                skipped["oov_chars"] += 1
                continue
            pid = kohtd_paper_id(r["stem"])
            recs.append({"id": f"kohtd_{r['stem']}", "page_id": f"kohtd_{pid}", "writer_id": f"kohtd_{pid}",
                         "image": _rel(Path(r["out"])), "text": text, "source": "kohtd", "split": "trainvaltest"})
    print(f"[kohtd] слов: {len(recs)}, работ (авторов): {len({r['page_id'] for r in recs})}, пропущено: {dict(skipped)}")
    return recs


# --------------------------------------------------------------------------- synthetic Kazakh
def prepare_synth(cfg: dict, norm: TextNormalizer, n: int, seed: int, workers: int) -> list[dict]:
    from src.data.synth import generate_one, text_chunks

    raw = resolve(cfg["paths"]["data_raw"])
    out = resolve(cfg["paths"]["data_processed"]) / "synth_kk"
    out.mkdir(parents=True, exist_ok=True)
    fonts = sorted((raw / "fonts").glob("*.ttf"))
    rng = random.Random(seed)
    chunks = text_chunks(raw / "kk_wiki" / "corpus.jsonl", norm, rng, n)
    jobs = [(i, doc, text, str(rng.choice(fonts)), str(out), seed, cfg["data"]["line_height"])
            for i, (doc, text) in enumerate(chunks)]
    recs = []
    with ProcessPoolExecutor(workers) as ex:
        for r in tqdm(ex.map(generate_one, jobs, chunksize=64), total=len(jobs), desc="synth_kk"):
            if r:
                r["image"] = _rel(out / r.pop("image_name"))
                r["source"] = "synthetic_kk"
                r["split"] = "trainval"
                recs.append(r)
    print(f"[synth] строк: {len(recs)} из {len(jobs)}, шрифтов: {len(fonts)}")
    return recs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["notebooks", "ocrbench", "synth"])
    ap.add_argument("--n-synth", type=int, default=None)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    seed = set_seed(args.seed)
    norm = TextNormalizer()
    proc = resolve(cfg["paths"]["data_processed"])
    proc.mkdir(parents=True, exist_ok=True)
    tasks = {
        "notebooks": lambda: prepare_notebooks(cfg, norm),
        "ocrbench": lambda: prepare_ocrbench(cfg, norm),
        "kohtd": lambda: prepare_kohtd(cfg, norm, args.workers),
        "synth": lambda: prepare_synth(cfg, norm, args.n_synth or cfg["data"]["sources"]["synthetic_kk"]["n_lines"],
                                       seed, args.workers),
    }
    for name in args.only:
        recs = tasks[name]()
        with open(proc / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    oov = norm.oov_report()
    json.dump(oov, open(proc / "oov_chars.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[prepare] символы вне алфавита (удалены, топ): {oov}")


if __name__ == "__main__":
    main()
