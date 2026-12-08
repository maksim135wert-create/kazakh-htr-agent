"""Структурированный экспорт подтверждённого текста в порядке чтения: TXT, DOCX, JSON.

Модель страницы (dict), общая для агента, интерфейса и экспорта:
{
  "page_id", "source_image", "model", "created",
  "lines": [{"line_id", "bbox", "original_text", "corrected_text", "confidence",
             "changes": [{"word_index","original","corrected","source","reason"}],
             "doubtful": [{"index","text","confidence","reasons","candidates"}],
             "confirmed_by": "auto" | "user"}]
}
DOCX: исправленный текст; изменённые слова выделены цветом (n-граммы — жёлтым, LLM — голубым,
пользователь — зелёным) с пометкой исходного слова; второй раздел — исходный распознанный текст.
"""
from __future__ import annotations

import json
from pathlib import Path

HIGHLIGHT = {"ngram": "YELLOW", "llm": "TURQUOISE", "user": "BRIGHT_GREEN"}


def export_txt(page: dict, path: Path) -> Path:
    path.write_text("\n".join(l["corrected_text"] for l in page["lines"]) + "\n", encoding="utf-8")
    return path


def export_json(page: dict, path: Path) -> Path:
    path.write_text(json.dumps(page, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def export_docx(page: dict, path: Path) -> Path:
    from docx import Document
    from docx.enum.text import WD_COLOR_INDEX
    from docx.shared import Pt, RGBColor

    doc = Document()
    doc.core_properties.title = f"Распознанный документ {page.get('page_id', '')}"
    doc.add_heading("Распознанный и проверенный текст", level=1)
    meta = doc.add_paragraph()
    meta.add_run(f"Источник: {Path(page.get('source_image', '')).name}   Модель: {page.get('model', '')}").italic = True
    for line in page["lines"]:
        p = doc.add_paragraph()
        changed = {c["word_index"]: c for c in line.get("changes", [])}
        words = line["corrected_text"].split(" ")
        for i, w in enumerate(words):
            run = p.add_run(w)
            if i in changed:
                c = changed[i]
                run.font.highlight_color = getattr(WD_COLOR_INDEX, HIGHLIGHT.get(c["source"], "YELLOW"))
                note = p.add_run(f" [было: {c['original']}; {c['source']}]")
                note.font.size = Pt(7)
                note.font.color.rgb = RGBColor(0x80, 0x80, 0x80)
            if i < len(words) - 1:
                p.add_run(" ")
    doc.add_heading("Исходный распознанный текст (до исправлений)", level=2)
    for line in page["lines"]:
        doc.add_paragraph(line["original_text"])
    leg = doc.add_paragraph()
    leg.add_run("Цвет выделения: жёлтый — n-граммы, голубой — Qwen3, зелёный — подтверждено пользователем.").font.size = Pt(8)
    doc.save(str(path))
    return path


def export_document(page: dict, fmt: str, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = page.get("page_id", "page")
    fmt = fmt.lower().lstrip(".")
    fn = {"txt": export_txt, "json": export_json, "docx": export_docx}.get(fmt)
    if fn is None:
        raise ValueError(f"неподдерживаемый формат экспорта: {fmt}")
    return fn(page, out_dir / f"{stem}.{fmt}")


def read_back(path: Path) -> list[str]:
    """Читает экспортированный файл обратно (для verify_result): список строк основного текста."""
    path = Path(path)
    if path.suffix == ".txt":
        return path.read_text(encoding="utf-8").rstrip("\n").split("\n")
    if path.suffix == ".json":
        return [l["corrected_text"] for l in json.loads(path.read_text(encoding="utf-8"))["lines"]]
    if path.suffix == ".docx":
        from docx import Document

        paras = [p.text for p in Document(str(path)).paragraphs]
        # основной текст: между первым заголовком+метой и заголовком «Исходный…»
        end = next((i for i, t in enumerate(paras) if t.startswith("Исходный распознанный текст")), len(paras))
        import re

        return [re.sub(r" \[было: [^\]]*\]", "", t) for t in paras[2:end]]
    raise ValueError(path.suffix)
