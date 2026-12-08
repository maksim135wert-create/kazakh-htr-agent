"""Сборка тестовых казахских страниц из реальных рукописных слов OCRBench-Kazakh.

    python -m src.data.make_pages [--n-pages 12 --seed 42]

Своих фотографий страниц нет, поэтому страницы для оценки агента собираются из 100 реальных
рукописных слов (только тестовые данные, в обучении не участвуют). Каждое слово используется
ровно один раз. Слова вклеиваются на «бумагу» умножением (белый фон слова становится фоном бумаги),
строки идут сверху вниз. Часть страниц — с тёмным фоном / неравномерным освещением / наклоном
(для демонстрации Сауволы и deskew).

Выход:
  data/processed/pages_kk/*.png, data/processed/pages_kk.jsonl — эталон: строки в порядке чтения (bbox, text);
  examples/ — несколько страниц для повторной проверки + страницы для сценария ошибки.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil

import cv2
import numpy as np

from src.config import load_config, resolve, set_seed
from src.imgio import imread, imwrite

STYLES = ["clean", "clean", "warm", "shadow", "dark", "grid"]


def make_paper(h: int, w: int, style: str, rng: random.Random) -> np.ndarray:
    base = {"clean": 245, "warm": 228, "shadow": 235, "dark": 150, "grid": 240}[style]
    paper = np.full((h, w, 3), base, np.float32)
    if style == "warm":
        paper[..., 0] -= 25  # желтоватая бумага (BGR)
    if style == "grid":
        for x in range(0, w, 40):
            paper[:, x] = (230, 200, 170)
        for y in range(0, h, 40):
            paper[y, :] = (230, 200, 170)
    if style in ("shadow", "dark"):
        gx = np.linspace(0, 1, w)[None, :, None]
        gy = np.linspace(0, 1, h)[:, None, None]
        paper *= 1 - 0.55 * (gx * 0.7 + gy * 0.3) if style == "shadow" else 1 - 0.25 * gx
    paper += np.random.normal(0, 3, paper.shape)
    return np.clip(paper, 0, 255)


def build_page(words: list[dict], rng: random.Random, style: str, width: int = 1600) -> tuple[np.ndarray, list[dict]]:
    word_h = rng.randint(70, 95)
    margin, gap_x, gap_y = 110, rng.randint(35, 60), rng.randint(45, 80)
    imgs = {}
    for w in words:
        g = imread(resolve(w["orig_image"]), cv2.IMREAD_GRAYSCALE)
        s = word_h / g.shape[0]
        imgs[w["id"]] = cv2.resize(g, (max(8, int(g.shape[1] * s)), word_h), interpolation=cv2.INTER_AREA)
    # раскладка слов по строкам: 1–3 слова; слово, не влезающее по ширине, переносится в следующую строку
    rows, i, max_w = [], 0, width - 2 * margin - 60
    while i < len(words):
        k, row, used = rng.choice([1, 2, 2, 3, 3]), [], 0
        while i < len(words) and len(row) < k:
            need = imgs[words[i]["id"]].shape[1] + (gap_x if row else 0)
            if row and used + need > max_w:
                break
            row.append(words[i])
            used += need
            i += 1
        rows.append(row)
    height = margin * 2 + len(rows) * (word_h + gap_y)
    paper = make_paper(height, width, style, rng)
    lines, y = [], margin
    for r, row in enumerate(rows):
        x = margin + rng.randint(0, 60)
        boxes = []
        for w in row:
            im = imgs[w["id"]]
            yy = y + rng.randint(-6, 6)
            region = paper[yy:yy + im.shape[0], x:x + im.shape[1]]
            ink = 0.15 if style == "dark" else 0.0  # на тёмной бумаге чернила чуть светлее «чёрного»
            region *= (im.astype(np.float32) / 255)[..., None] * (1 - ink) + ink
            boxes.append((x, yy, x + im.shape[1], yy + im.shape[0], w))
            x += im.shape[1] + gap_x
        if boxes:
            text = " ".join(b[4]["text"] for b in boxes)
            bbox = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
            lines.append({"line_id": f"L{len(lines) + 1:03d}", "bbox": bbox, "text": text,
                          "word_ids": [b[4]["id"] for b in boxes]})
        y += word_h + gap_y
    page = np.clip(paper, 0, 255).astype(np.uint8)
    if style in ("shadow", "grid") and rng.random() < 0.7:
        ang = rng.uniform(-3, 3)  # лёгкий наклон страницы для демонстрации deskew; эталон bbox — до поворота
        M = cv2.getRotationMatrix2D((width / 2, height / 2), ang, 1.0)
        page = cv2.warpAffine(page, M, (width, height), borderValue=(235, 235, 235))
    return page, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pages", type=int, default=12)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    seed = set_seed(args.seed)
    rng = random.Random(seed)
    np.random.seed(seed)
    proc = resolve(cfg["paths"]["data_processed"])
    words = [json.loads(l) for l in open(proc / "ocrbench.jsonl", encoding="utf-8")]
    rng.shuffle(words)
    out = proc / "pages_kk"
    out.mkdir(parents=True, exist_ok=True)
    chunks = np.array_split(np.arange(len(words)), args.n_pages)
    pages = []
    for p, idx in enumerate(chunks):
        style = STYLES[p % len(STYLES)]
        page, lines = build_page([words[i] for i in idx], rng, style)
        pid = f"kk_page_{p + 1:02d}"
        imwrite(out / f"{pid}.png", page)
        pages.append({"page_id": pid, "image": f"data/processed/pages_kk/{pid}.png", "style": style,
                      "source": "ocrbench_kk (composite)", "gt_frame": "flat", "lines": lines})
    with open(proc / "pages_kk.jsonl", "w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[pages] собрано страниц: {len(pages)}, строк: {sum(len(p['lines']) for p in pages)}, "
          f"слов: {sum(len(l['word_ids']) for p in pages for l in p['lines'])}")

    # ----- examples/ для повторной проверки и демонстрационных сценариев
    ex = resolve("examples")
    ex.mkdir(exist_ok=True)
    by_style = {}
    for p in pages:
        by_style.setdefault(p["style"], p)
    picked = [by_style[s] for s in ("clean", "shadow", "dark", "grid") if s in by_style]
    for p in picked:
        shutil.copy(resolve(p["image"]), ex / f"{p['page_id']}_{p['style']}.png")
    nb = [json.loads(l) for l in open(proc / "pages_notebooks.jsonl", encoding="utf-8")]
    nb_test = [p for p in nb if p["split"] == "test"]
    if nb_test:
        img = imread(resolve(nb_test[0]["image"]))
        imwrite(ex / f"notebook_{nb_test[0]['page_id']}.jpg", cv2.resize(img, None, fx=0.5, fy=0.5))
    # сценарий ошибки: пустая, засвеченная, повреждённая страница
    imwrite(ex / "error_blank.png", np.full((1200, 900, 3), 250, np.uint8))
    over = cv2.convertScaleAbs(imread(resolve(picked[0]["image"])), alpha=0.25, beta=215)
    imwrite(ex / "error_overexposed.png", over)
    (ex / "error_corrupted.jpg").write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg " + bytes(range(64)))
    (ex / "error_wrong_format.txt").write_text("это не изображение", encoding="utf-8")
    with open(ex / "README.md", "w", encoding="utf-8") as f:
        f.write("# Примеры для повторной проверки\n\n"
                "| Файл | Что это | Ожидаемое поведение агента |\n|---|---|---|\n")
        for p in picked:
            f.write(f"| `{p['page_id']}_{p['style']}.png` | составная страница из реальных рукописных слов "
                    f"OCRBench-Kazakh, фон `{p['style']}` | распознавание, исправления, экспорт |\n")
        f.write(f"| `notebook_{nb_test[0]['page_id']}.jpg` | реальная страница тетради (рус.), test-разбиение | "
                "детекция и сегментация многострочной страницы |\n")
        f.write("| `error_blank.png` | пустая страница | повтор с другими параметрами → сообщение об ошибке, без экспорта |\n"
                "| `error_overexposed.png` | сильно засвеченная страница | Саувола/повтор → либо восстановление, либо ошибка |\n"
                "| `error_corrupted.jpg` | повреждённый файл | ошибка чтения, без экспорта |\n"
                "| `error_wrong_format.txt` | неверный формат | отказ на этапе анализа ввода |\n\n"
                "Эталонный текст составных страниц: `data/processed/pages_kk.jsonl`.\n")
    print(f"[examples] -> {ex}")


if __name__ == "__main__":
    main()
