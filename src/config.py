"""Загрузка конфига, корень проекта, выбор устройства, алфавит."""
from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=4)
def load_config(path: str | Path = "configs/config.yaml") -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(rel: str | Path) -> Path:
    """Путь из конфига (относительный к корню проекта) -> абсолютный."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p


def get_device(pref: str | None = None) -> str:
    import os

    import torch

    # KHTR_DEVICE=cpu — принудительно CPU (например, пока GPU занят обучением)
    pref = pref or os.environ.get("KHTR_DEVICE") or load_config().get("device", "auto")
    if pref == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return pref


def load_alphabet(path: str | Path | None = None) -> list[str]:
    path = resolve(path or load_config()["paths"]["alphabet"])
    chars = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line == "":
            continue
        chars.append(" " if line == "<space>" else line)
    return chars


def set_seed(seed: int | None = None) -> int:
    import numpy as np

    seed = load_config()["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed
