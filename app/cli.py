"""CLI: python -m app.cli --input page.jpg --model crnn --export docx --out out/

Сомнительные слова подтверждаются интерактивно в терминале (Enter — принять предложенный вариант,
номер — выбрать кандидата, любой текст — ввести своё слово). --yes — принять всё автоматически.
"""
from __future__ import annotations

import argparse
import sys

from src.agent.document_agent import DocumentAgent


def ask_terminal(auto: bool):
    def ask(q: dict) -> dict:
        if q["kind"] == "export_format":
            if auto:
                return {"format": "docx"}
            ans = input(f"\n{q['text']} {q['options']} [docx]: ").strip().lower()
            return {"format": ans or "docx"}
        print(f"\n{q['text']}")
        answers = {}
        for it in q["items"]:
            cands = it["candidates"]
            print(f"\n  строка {it['line_id']}: «{it['line_text']}»")
            print(f"  слово «{it['word']}» (уверенность {it['confidence']:.2f}; {', '.join(it['reasons'])})")
            for i, c in enumerate(cands, 1):
                print(f"    {i}) {c}")
            if auto:
                continue
            ans = input("  выбор [Enter = 1]: ").strip()
            if not ans:
                continue
            if ans.isdigit() and 1 <= int(ans) <= len(cands):
                answers[it["key"]] = cands[int(ans) - 1]
            else:
                answers[it["key"]] = ans
        return {"words": answers}

    return ask


def main() -> int:
    ap = argparse.ArgumentParser(description="Распознавание и оцифровка рукописной страницы (казахский язык)")
    ap.add_argument("--input", required=True, help="JPG/PNG/TIFF/PDF страницы")
    ap.add_argument("--model", default=None, choices=["crnn", "trocr"])
    ap.add_argument("--decode", default=None, choices=["greedy", "beam"])
    ap.add_argument("--correction", default="ngram+llm", choices=["none", "ngram", "llm", "ngram+llm"])
    ap.add_argument("--export", default=None, choices=["docx", "txt", "json"], help="не указан — агент спросит")
    ap.add_argument("--out", default="out")
    ap.add_argument("--sauvola", default=None, choices=["auto", "always", "never"])
    ap.add_argument("--yes", action="store_true", help="принимать предложенные варианты без вопросов")
    args = ap.parse_args()
    agent = DocumentAgent(args.model, args.correction, ask_terminal(args.yes), args.export, args.sauvola, args.out,
                          run_name="cli", decode=args.decode)
    res = agent.run(args.input)
    print("\n" + "=" * 70)
    if res.page:
        print("Исходный распознанный текст:")
        for l in res.page["lines"]:
            print("   ", l["original_text"])
        print("Исправленный текст:")
        for l in res.page["lines"]:
            print("   ", l["corrected_text"])
        for l in res.page["lines"]:
            for c in l["changes"]:
                print(f"    [{l['line_id']}] {c['original']} → {c['corrected']} ({c['source']}: {c['reason']})")
    print(f"\nСтатус: {res.status} — {res.message}")
    if res.export_path:
        print(f"Файл: {res.export_path}")
    print(f"Журнал агента: {res.log_path}")
    return 0 if res.status == "success" else 1


if __name__ == "__main__":
    sys.exit(main())
