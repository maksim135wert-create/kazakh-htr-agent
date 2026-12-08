"""Чтение/запись изображений, безопасные для не-ASCII путей (cv2.imread/imwrite на Windows их не поддерживают)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def imread(path: str | Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except (FileNotFoundError, OSError):
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def imwrite(path: str | Path, img: np.ndarray, params: list[int] | None = None) -> bool:
    path = Path(path)
    ok, enc = cv2.imencode(path.suffix or ".png", img, params or [])
    if ok:
        enc.tofile(str(path))
    return bool(ok)
