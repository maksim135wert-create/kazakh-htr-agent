"""Общие функции экспериментов: загрузка выборок, сохранение результатов с метаданными."""
from __future__ import annotations

import json
import platform
import random
from datetime import datetime
from pathlib import Path

import cv2

from src.config import get_device, load_config, resolve
from src.imgio import imread


def load_split(name: str, n: int | None = None, seed: int = 42) -> list[dict]:
    recs = [json.loads(l) for l in open(resolve(load_config()["paths"]["splits"]) / f"{name}.jsonl", encoding="utf-8")]
    if n and n < len(recs):
        recs = random.Random(seed).sample(recs, n)
    return recs


def load_images(recs: list[dict]) -> list:
    return [imread(resolve(r["image"]), cv2.IMREAD_GRAYSCALE) for r in recs]


def run_meta(seed: int, **extra) -> dict:
    import torch

    dev = get_device()
    return {"created": datetime.now().isoformat(timespec="seconds"), "seed": seed, "device": dev,
            "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None, "cpu": platform.processor(),
            "python": platform.python_version(), "torch": torch.__version__, **extra}


def save_json(obj: dict, name: str) -> Path:
    out = resolve(load_config()["paths"]["results"]) / name
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(obj, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    return out


def load_json(name: str) -> dict | None:
    p = resolve(load_config()["paths"]["results"]) / name
    return json.load(open(p, encoding="utf-8")) if p.exists() else None


def save_predictions(variant: str, split: str, recs: list[dict], hyps: list) -> Path:
    out = resolve(load_config()["paths"]["results"]) / "predictions" / f"{variant}__{split}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r, h in zip(recs, hyps):
            f.write(json.dumps({"id": r["id"], "ref": r["text"], "hyp": h.text, "confidence": round(h.confidence, 4),
                                "nbest": [t for t, _ in h.nbest[:5]], "char_probs": [round(p, 4) for p in h.char_probs],
                                "latency_ms": h.latency_ms, "image": r["image"]}, ensure_ascii=False) + "\n")
    return out


def load_predictions(variant: str, split: str) -> list[dict]:
    p = resolve(load_config()["paths"]["results"]) / "predictions" / f"{variant}__{split}.jsonl"
    return [json.loads(l) for l in open(p, encoding="utf-8")]
