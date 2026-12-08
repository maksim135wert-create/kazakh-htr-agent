"""Загрузка данных проекта.

    python -m src.data.download                 # всё
    python -m src.data.download --only ocrbench notebooks wiki fonts

Источники (см. data/README.md):
  * issai/OCRBench-Kazakh              — реальная казахская рукопись (100 слов), ТОЛЬКО тест;
  * ai-forever/school_notebooks_RU     — страницы рукописных тетрадей (кириллица) + разметка слов;
  * wikimedia/wikipedia 20231101.kk    — казахский корпус для n-грамм и синтетики;
  * Google Fonts (OFL)                 — рукописные шрифты с полным казахским алфавитом.
Скрипт идемпотентен: уже скачанные файлы пропускаются, размеры сверяются.
"""
from __future__ import annotations

import argparse
import io
import json
import random
import threading
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm

from src.config import load_config, resolve

HF = "https://huggingface.co/datasets"
OCRBENCH_URL = f"{HF}/issai/OCRBench-Kazakh/resolve/main/data/test-00000-of-00001.parquet"
NOTEBOOKS = f"{HF}/ai-forever/school_notebooks_RU/resolve/main"
WIKI_URL = f"{HF}/wikimedia/wikipedia/resolve/main/20231101.kk/train-00000-of-00001.parquet"
FONTS_BASE = "https://github.com/google/fonts/raw/main/ofl"
FONTS = {
    "BadScript-Regular.ttf": "badscript/BadScript-Regular.ttf",
    "BalsamiqSans-Regular.ttf": "balsamiqsans/BalsamiqSans-Regular.ttf",
    "Caveat.ttf": "caveat/Caveat%5Bwght%5D.ttf",
    "Lobster-Regular.ttf": "lobster/Lobster-Regular.ttf",
    "Marmelad-Regular.ttf": "marmelad/Marmelad-Regular.ttf",
    "Pacifico-Regular.ttf": "pacifico/Pacifico-Regular.ttf",
    "Pangolin-Regular.ttf": "pangolin/Pangolin-Regular.ttf",
    "PlaypenSans.ttf": "playpensans/PlaypenSans%5Bwght%5D.ttf",
    "ShantellSans.ttf": "shantellsans/ShantellSans%5BBNCE,INFM,SPAC,wght%5D.ttf",
}
KK_CHARS = "әғқңөұүһіӘҒҚҢӨҰҮҺІ"
RU_CHARS = "абвгдеёжзийклмнопрстуфхцчшщъыьэюяАБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"


def fetch(url: str, dst: Path, min_size: int = 1) -> Path:
    if dst.exists() and dst.stat().st_size >= min_size:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "kazakh-htr-agent/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        with tqdm(total=total, unit="B", unit_scale=True, desc=dst.name, leave=False) as bar:
            while chunk := r.read(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    if total and tmp.stat().st_size != total:
        raise IOError(f"{dst.name}: размер {tmp.stat().st_size} != {total}")
    tmp.replace(dst)
    return dst


# --------------------------------------------------------------------------- OCRBench-Kazakh
def download_ocrbench(raw: Path) -> None:
    import pandas as pd

    out = raw / "ocrbench_kk"
    pq = fetch(OCRBENCH_URL, out / "test.parquet", min_size=28_000_000)
    df = pd.read_parquet(pq)
    hw = df[df.question_type == "Handwritten Text Recognition"].reset_index(drop=True)
    (out / "images").mkdir(parents=True, exist_ok=True)
    recs = []
    for i, r in hw.iterrows():
        name = f"ocrbench_hw_{i:03d}.png"
        p = out / "images" / name
        if not p.exists():
            from PIL import Image

            Image.open(io.BytesIO(r.image["bytes"])).convert("RGB").save(p)
        recs.append({"id": f"ocrbench_hw_{i:03d}", "image": str(p.relative_to(resolve("."))).replace("\\", "/"),
                     "text": unicodedata.normalize("NFC", r.answer.strip())})
    with open(out / "labels.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[ocrbench] рукописных образцов: {len(recs)} -> {out / 'labels.jsonl'}")


# --------------------------------------------------------------------------- School notebooks
def download_notebooks(raw: Path, cfg: dict, seed: int) -> None:
    from remotezip import RemoteZip

    out = raw / "school_notebooks_ru"
    for s in ("train", "val", "test"):
        fetch(f"{NOTEBOOKS}/annotations_{s}.json", out / f"annotations_{s}.json", min_size=1_000_000)
    limits = {"train": cfg["max_pages_train"], "val": cfg.get("max_pages_val", 10**9), "test": cfg["max_pages_test"]}
    wanted: dict[str, str] = {}
    rng = random.Random(seed)
    for s in ("train", "val", "test"):
        ann = json.load(open(out / f"annotations_{s}.json", encoding="utf-8"))
        names = sorted(im["file_name"] for im in ann["images"])
        rng.shuffle(names)
        for n in names[: limits[s]]:
            wanted[n] = s
    (out / "images").mkdir(parents=True, exist_ok=True)
    todo = [n for n in wanted if not (out / "images" / n).exists()]
    print(f"[notebooks] страниц выбрано: {len(wanted)}, к загрузке: {len(todo)}")
    if todo:
        local = threading.local()

        def get_zip():
            if not hasattr(local, "z"):
                local.z = RemoteZip(f"{NOTEBOOKS}/images.zip")
            return local.z

        def grab(n: str) -> None:
            for attempt in range(3):
                try:
                    data = get_zip().read(f"images/{n}")
                    (out / "images" / n).write_bytes(data)
                    return
                except Exception:  # noqa: BLE001 — сетевые сбои: пересоздаём соединение
                    if hasattr(local, "z"):
                        del local.z
            raise IOError(f"не удалось скачать {n}")

        with ThreadPoolExecutor(8) as ex:
            list(tqdm(ex.map(grab, todo), total=len(todo), desc="notebook pages"))
    json.dump(wanted, open(out / "selected_pages.json", "w", encoding="utf-8"), ensure_ascii=False, indent=0)


# --------------------------------------------------------------------------- Kazakh Wikipedia
def download_wiki(raw: Path, cfg: dict, seed: int) -> None:
    import pandas as pd

    out = raw / "kk_wiki"
    pq = fetch(WIKI_URL, out / "kk_wiki.parquet", min_size=150_000_000)
    target = int(cfg["corpus_mb"] * 1_000_000)
    corpus = out / "corpus.jsonl"
    if corpus.exists() and corpus.stat().st_size > target * 0.8:
        print(f"[wiki] корпус уже есть: {corpus}")
        return
    df = pd.read_parquet(pq, columns=["id", "title", "text"])
    df = df[df.text.str.len() > 500].sample(frac=1.0, random_state=seed)
    size, n = 0, 0
    with open(corpus, "w", encoding="utf-8") as f:
        for r in df.itertuples():
            text = unicodedata.normalize("NFC", r.text)
            # оставляем статьи, где действительно есть казахские буквы (а не только русские заимствования)
            if sum(ch in KK_CHARS for ch in text) / max(len(text), 1) < 0.01:
                continue
            f.write(json.dumps({"doc_id": str(r.id), "title": r.title, "text": text}, ensure_ascii=False) + "\n")
            size += len(text.encode("utf-8"))
            n += 1
            if size >= target:
                break
    print(f"[wiki] статей: {n}, {size / 1e6:.1f} МБ -> {corpus}")


# --------------------------------------------------------------------------- Fonts
def download_fonts(raw: Path) -> None:
    from fontTools.ttLib import TTFont

    out = raw / "fonts"
    ok = []
    for name, rel in FONTS.items():
        p = fetch(f"{FONTS_BASE}/{rel}", out / name, min_size=10_000)
        cmap = TTFont(p).getBestCmap()
        missing = [c for c in KK_CHARS + RU_CHARS if ord(c) not in cmap]
        if missing:
            print(f"[fonts] {name}: нет глифов {''.join(missing)} — пропущен")
        else:
            ok.append(name)
    print(f"[fonts] шрифтов с полным казахским алфавитом: {len(ok)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["ocrbench", "notebooks", "wiki", "fonts"])
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    seed = cfg["seed"] if args.seed is None else args.seed
    raw = resolve(cfg["paths"]["data_raw"])
    src = cfg["data"]["sources"]
    if "ocrbench" in args.only:
        download_ocrbench(raw)
    if "fonts" in args.only:
        download_fonts(raw)
    if "wiki" in args.only:
        download_wiki(raw, src["synthetic_kk"], seed)
    if "notebooks" in args.only:
        download_notebooks(raw, src["school_notebooks_ru"], seed)


if __name__ == "__main__":
    main()
