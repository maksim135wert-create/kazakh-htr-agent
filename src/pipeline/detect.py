"""Обнаружение текстовых областей моделью DBNet (doctr, db_resnet50, предобучена авторами doctr)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import get_device


@dataclass
class TextRegion:
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1 в пикселях
    score: float


class DBNetDetector:
    """Обёртка над doctr.detection_predictor. Модель загружается лениво и кешируется."""

    _cache: dict = {}

    def __init__(self, arch: str = "db_resnet50", device: str | None = None, min_box_area: int = 50):
        self.arch = arch
        self.device = get_device(device)
        self.min_box_area = min_box_area

    @property
    def model(self):
        key = (self.arch, self.device)
        if key not in self._cache:
            import os

            os.environ.setdefault("DOCTR_MULTIPROCESSING_DISABLE", "TRUE")
            from doctr.models import detection_predictor

            m = detection_predictor(arch=self.arch, pretrained=True, assume_straight_pages=True)
            self._cache[key] = m.cuda() if self.device == "cuda" else m
        return self._cache[key]

    @property
    def version(self) -> str:
        import doctr

        return f"doctr {doctr.__version__} / {self.arch}"

    def detect(self, rgb: np.ndarray) -> list[TextRegion]:
        h, w = rgb.shape[:2]
        out = self.model([rgb])[0]
        boxes = out["words"] if isinstance(out, dict) else out
        regions = []
        for x0, y0, x1, y1, s in np.asarray(boxes):
            bx = (int(x0 * w), int(y0 * h), int(np.ceil(x1 * w)), int(np.ceil(y1 * h)))
            if (bx[2] - bx[0]) * (bx[3] - bx[1]) >= self.min_box_area:
                regions.append(TextRegion(bx, float(s)))
        return regions


def detect_text_regions(rgb: np.ndarray, cfg: dict) -> list[TextRegion]:
    return DBNetDetector(cfg["arch"], min_box_area=cfg["min_box_area"]).detect(rgb)
