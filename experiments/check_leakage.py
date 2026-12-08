"""Проверка независимости теста: нет ли изображений тестовой выборки OCRBench-Kazakh среди обучающих данных.

    python -m experiments.check_leakage

Для каждого тестового слова берутся все обучающие/валидационные изображения с той же подписью
(без учёта регистра) и сравниваются по перцептивному хешу (dHash 16×16 → 256 бит) и по корреляции
пикселей после приведения к одному размеру. Дубликат: расстояние Хэмминга ≤ 20 бит или корреляция ≥ 0.9.
Группы (экзаменационные работы KOHTD), в которых найдены дубликаты, записываются в
data/processed/leakage_forced_test_groups.json — split.py отправляет их целиком в test_kohtd.
Порядок: split → check_leakage → split → check_leakage (должно быть 0 дубликатов).
Итог: results/leakage_check.json.
"""
from __future__ import annotations

import collections
import json

import cv2
import numpy as np

from experiments.common import save_json
from src.config import resolve
from src.imgio import imread


def dhash(img: np.ndarray, n: int = 16) -> np.ndarray:
    small = cv2.resize(img, (n + 1, n), interpolation=cv2.INTER_AREA)
    return (small[:, 1:] > small[:, :-1]).flatten()


def norm_img(img: np.ndarray) -> np.ndarray:
    x = cv2.resize(img, (128, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    return (x - x.mean()) / (x.std() + 1e-6)


def main() -> None:
    test = [json.loads(l) for l in open(resolve("data/splits/test.jsonl"), encoding="utf-8")]
    pool = collections.defaultdict(list)
    for split in ("train", "val"):
        for l in open(resolve(f"data/splits/{split}.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            pool[r["text"].lower()].append(r)
    rows, dup = [], []
    for t in test:
        cands = pool.get(t["text"].lower(), [])
        a = imread(resolve(t["image"]), cv2.IMREAD_GRAYSCALE)
        ha, na = dhash(a), norm_img(a)
        best = {"hamming": None, "corr": None, "id": None}
        for c in cands:
            b = imread(resolve(c["image"]), cv2.IMREAD_GRAYSCALE)
            if b is None:
                continue
            ham = int((ha != dhash(b)).sum())
            corr = float((na * norm_img(b)).mean())
            if best["hamming"] is None or ham < best["hamming"]:
                best = {"hamming": ham, "corr": round(corr, 3), "id": c["id"], "source": c["source"]}
        is_dup = best["hamming"] is not None and (best["hamming"] <= 20 or (best["corr"] or 0) >= 0.9)
        rows.append({"test_id": t["id"], "text": t["text"], "n_same_label_in_train": len(cands), "closest": best,
                     "duplicate": is_dup})
        if is_dup:
            dup.append(rows[-1])
    res = {"n_test": len(test), "n_test_with_same_label_in_train": sum(r["n_same_label_in_train"] > 0 for r in rows),
           "n_duplicates": len(dup), "duplicates": dup,
           "rule": "dHash 256 бит: Хэмминг ≤ 20 или корреляция пикселей ≥ 0.9 — дубликат",
           "min_hamming_observed": min((r["closest"]["hamming"] for r in rows if r["closest"]["hamming"] is not None),
                                       default=None),
           "max_corr_observed": max((r["closest"]["corr"] for r in rows if r["closest"]["corr"] is not None), default=None),
           "rows": rows}
    # группы (работы/страницы), содержащие дубликаты тестовых изображений, принудительно уходят в тест
    id2group = {}
    for split in ("train", "val"):
        for l in open(resolve(f"data/splits/{split}.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            id2group[r["id"]] = r["page_id"]
    forced_path = resolve("data/processed/leakage_forced_test_groups.json")
    forced = set(json.load(open(forced_path, encoding="utf-8"))) if forced_path.exists() else set()
    new = {id2group[d["closest"]["id"]] for d in dup if d["closest"]["id"] in id2group}
    json.dump(sorted(forced | new), open(forced_path, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    res["forced_test_groups_added"] = sorted(new)
    res["forced_test_groups_total"] = len(forced | new)
    save_json(res, "leakage_check.json")
    print(f"тестовых слов: {res['n_test']}, с такой же подписью в train/val: {res['n_test_with_same_label_in_train']}, "
          f"дубликатов изображений: {res['n_duplicates']} (мин. Хэмминг {res['min_hamming_observed']}, "
          f"макс. корреляция {res['max_corr_observed']})")


if __name__ == "__main__":
    main()
