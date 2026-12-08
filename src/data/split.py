"""Разбиение train/val/test по страницам/документам/авторам (не по строкам).

    python -m src.data.split [--seed 42]

Правила:
  * school_notebooks_ru — официальное разбиение авторов датасета по страницам (train/val/test);
  * synthetic_kk        — train/val по статьям Википедии (doc_id), строки одной статьи не делятся;
  * ocrbench_kk         — целиком test (реальная казахская рукопись, другой источник и другие авторы);
  * kohtd               — реальная казахская рукопись (экзаменационные работы): разбиение по работам
                          (= авторам) ~85/5/10 % → train / val / test_kohtd.
Выход: data/splits/{train,val,test,test_notebooks}.jsonl и data/splits/stats.json.
test.jsonl — основная (казахская) тестовая выборка; test_notebooks.jsonl — дополнительная
русскоязычная выборка реальных строк (для оценки на реальном почерке и сегментации).
Скрипт завершится ошибкой, если page_id/doc_id/writer_id пересекаются между train и test.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
from datetime import datetime
from pathlib import Path

from src.config import load_config, resolve, set_seed

KK = set("әғқңөұүһіӘҒҚҢӨҰҮҺІ")


def _read(p: Path) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def _bucket(key: str, seed: int) -> float:
    """Детерминированное число [0,1) по ключу группы — не зависит от порядка строк."""
    h = hashlib.sha1(f"{seed}:{key}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def assign(recs_by_src: dict[str, list[dict]], val_fraction: float, seed: int) -> dict[str, list[dict]]:
    splits = collections.defaultdict(list)
    for r in recs_by_src.get("notebooks", []):
        name = {"train": "train", "val": "val", "test": "test_notebooks"}[r["split"]]
        splits[name].append(r)
    for r in recs_by_src.get("synth", []):
        splits["val" if _bucket(r["doc_id"], seed) < val_fraction else "train"].append(r)
    for r in recs_by_src.get("ocrbench", []):
        splits["test"].append(r)
    # KOHTD: по экзаменационным работам (= авторам): ~85 % train, ~5 % val, ~10 % test_kohtd
    # Работы, содержащие копии тестовых изображений OCRBench (см. experiments/check_leakage.py), — только в тест.
    fp = resolve("data/processed/leakage_forced_test_groups.json")
    forced = set(json.load(open(fp, encoding="utf-8"))) if fp.exists() else set()
    for r in recs_by_src.get("kohtd", []):
        b = _bucket(r["page_id"], seed)
        if r["page_id"] in forced:
            splits["test_kohtd"].append(r)
        else:
            splits["test_kohtd" if b < 0.10 else "val" if b < 0.15 else "train"].append(r)
    return splits


def check_independence(splits: dict[str, list[dict]]) -> dict:
    """Пересечения групп между выборками.

    page_id/doc_id проверяются для всех пар; writer_id — только против тестовых выборок
    (у синтетики «автор» — это шрифт, и делить train/val по шрифтам не требуется).
    """
    def groups(name, key):
        return {r.get(key) for r in splits.get(name, []) if r.get(key)}

    pairs = (("train", "val"), ("train", "test"), ("train", "test_notebooks"), ("train", "test_kohtd"),
             ("val", "test"), ("val", "test_notebooks"), ("val", "test_kohtd"))
    report = {}
    for key in ("page_id", "doc_id", "writer_id"):
        for a, b in pairs:
            if key == "writer_id" and b == "val":
                continue
            report[f"{key}:{a}&{b}"] = len(groups(a, key) & groups(b, key))
    bad = {k: v for k, v in report.items() if v and ("test" in k or k.startswith(("page_id", "doc_id")))}
    if bad:
        raise SystemExit(f"Нарушена независимость выборок (пересечение групп): {bad}")
    return report


def stats(splits: dict[str, list[dict]]) -> dict:
    out = {}
    for name, recs in splits.items():
        lens = [len(r["text"]) for r in recs]
        words = [len(r["text"].split()) for r in recs]
        chars = collections.Counter("".join(r["text"] for r in recs))
        out[name] = {
            "n_units": len(recs),
            "by_source": dict(collections.Counter(r["source"] for r in recs)),
            "n_pages_or_docs": len({r.get("doc_id") or r["page_id"] for r in recs}),
            "chars_per_line": {"mean": round(statistics.mean(lens), 2), "median": statistics.median(lens),
                               "min": min(lens), "max": max(lens)} if lens else {},
            "words_per_line": {"mean": round(statistics.mean(words), 2)} if words else {},
            "n_chars": sum(chars.values()),
            "kazakh_letter_share": round(sum(v for c, v in chars.items() if c in KK) / max(sum(chars.values()), 1), 4),
            "kazakh_letter_counts": {c: chars[c] for c in sorted(KK) if chars[c]},
            "top_chars": dict(chars.most_common(40)),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    seed = set_seed(args.seed)
    proc = resolve(cfg["paths"]["data_processed"])
    recs = {k: _read(proc / f"{k}.jsonl") for k in ("notebooks", "synth", "ocrbench", "kohtd")}
    splits = assign(recs, cfg["data"]["val_fraction"], seed)
    indep = check_independence(splits)
    out = resolve(cfg["paths"]["splits"])
    out.mkdir(parents=True, exist_ok=True)
    for name, rs in splits.items():
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    st = {"created": datetime.now().isoformat(timespec="seconds"), "seed": seed,
          "split_rule": "notebooks: официальное по страницам; synth: по статьям (doc_id); ocrbench: только test; "
                        "kohtd: по работам ~85/5/10 + работы с копиями тестовых изображений OCRBench → test_kohtd",
          "independence_overlaps": indep, "splits": stats(splits)}
    json.dump(st, open(out / "stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for name, s in st["splits"].items():
        print(f"{name:15s} единиц: {s['n_units']:6d}  страниц/док.: {s['n_pages_or_docs']:5d}  {s['by_source']}")
    print("пересечения групп:", {k: v for k, v in indep.items() if v} or "нет")


if __name__ == "__main__":
    main()
