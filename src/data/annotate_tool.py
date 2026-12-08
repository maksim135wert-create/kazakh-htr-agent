"""Инструмент ручной разметки строк (Streamlit).

    streamlit run src/data/annotate_tool.py -- --images out/lines --out data/test/labels.jsonl

Показывает изображение строки, поле ввода текста и метаданные (page_id, writer_id).
Сохраняет записи формата {"id","page_id","writer_id","image","text"} в JSONL; уже размеченные
строки пропускаются, разметку можно продолжать с места остановки. Источник — папка с PNG/JPG
(например, строки, вырезанные конвейером: out/debug/<page>/lines) или JSONL с полем image
(для проверки существующей разметки: --images data/splits/test.jsonl).
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from src.data.text_norm import TextNormalizer  # noqa: E402


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="out/lines")
    ap.add_argument("--out", default="data/test/labels.jsonl")
    ap.add_argument("--writer", default="writer_01")
    return ap.parse_args(sys.argv[1:])


def load_items(src: Path) -> list[dict]:
    if src.suffix == ".jsonl":
        return [json.loads(l) for l in open(src, encoding="utf-8")]
    items = []
    for p in sorted(src.rglob("*")):
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            page = p.parent.name
            items.append({"id": f"{page}_{p.stem}", "page_id": page, "image": str(p.relative_to(ROOT)).replace("\\", "/")})
    return items


def main() -> None:
    args = parse_args()
    st.set_page_config(page_title="Разметка строк", layout="wide")
    st.title("Разметка рукописных строк")
    src, out = ROOT / args.images, ROOT / args.out
    if not src.exists():
        st.error(f"Источник не найден: {src}")
        return
    items = load_items(src)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"]: json.loads(l) for l in open(out, encoding="utf-8")} if out.exists() else {}
    todo = [it for it in items if it["id"] not in done]
    st.progress(len(done) / max(len(items), 1), text=f"Размечено {len(done)} из {len(items)}")
    if not todo:
        st.success(f"Все строки размечены → {out}")
        return
    norm = TextNormalizer()
    it = todo[0]
    st.image(str(ROOT / it["image"]), caption=f"{it['id']}  (страница {it['page_id']})")
    writer = st.text_input("ID автора (writer_id)", value=it.get("writer_id", args.writer))
    with st.form("label", clear_on_submit=True):
        text = st.text_input("Текст строки (как написано, с казахскими буквами)", value=it.get("text", ""))
        c1, c2 = st.columns(2)
        save = c1.form_submit_button("Сохранить и далее", type="primary")
        skip = c2.form_submit_button("Пропустить (нечитаемо)")
    if save or skip:
        rec = {"id": it["id"], "page_id": it["page_id"], "writer_id": writer, "image": it["image"],
               "text": "" if skip else unicodedata.normalize("NFC", text.strip()), "skipped": bool(skip)}
        if not skip and norm.oov_ratio(rec["text"]) > 0:
            st.warning("В тексте есть символы вне алфавита (configs/alphabet.txt) — проверьте раскладку.")
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        st.rerun()


main()
