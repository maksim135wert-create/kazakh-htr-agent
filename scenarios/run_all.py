"""Прогон трёх демонстрационных сценариев агента: success, clarification, error.

    python -m scenarios.run_all [--model crnn] [--correction ngram+llm]

Ответы пользователя имитируются:
  accept_proposed — пользователь принимает предложенные агентом варианты;
  oracle          — «внимательный пользователь»: знает настоящий текст страницы (эталон) и выбирает
                    верный вариант, а если его нет среди предложенных — вводит вручную.
Журналы агента — logs/agent_*_<scenario>.jsonl; сводка — results/scenarios.json.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from src.agent.document_agent import DocumentAgent
from src.agent.tools import ToolContext
from src.config import load_config, resolve
from src.eval.metrics import match_lines

SCEN_DIR = Path(__file__).resolve().parent


def load_gt(page_id: str) -> dict | None:
    for l in open(resolve("data/processed/pages_kk.jsonl"), encoding="utf-8"):
        p = json.loads(l)
        if p["page_id"] == page_id:
            return p
    return None


def make_user(strategy: str, gt: dict | None, agent_ref: list, format_answer: str | None = None):
    """Возвращает функцию ask(question) -> answer, имитирующую пользователя."""

    def ask(q: dict) -> dict:
        if q["kind"] == "export_format":
            return {"format": format_answer or "docx"}
        if strategy == "accept_proposed" or gt is None:
            return {"words": {}}
        # oracle: сопоставляем найденные строки с эталонными по IoU и берём эталонное слово
        agent = agent_ref[0]
        lines = agent.state.lines
        m = match_lines([g["bbox"] for g in gt["lines"]], [l.bbox for l in lines], 0.3)
        pred2gt = {pi: gi for gi, pi, _ in m}
        answers = {}
        for it in q["items"]:
            li = next(i for i, l in enumerate(lines) if l.line_id == it["line_id"])
            if li not in pred2gt:
                continue
            gt_words = gt["lines"][pred2gt[li]]["text"].split(" ")
            hyp_words = it["line_text"].split(" ")
            if len(gt_words) == len(hyp_words) and it["word_index"] < len(gt_words):
                answers[it["key"]] = gt_words[it["word_index"]]
        return {"words": answers}

    return ask


def run_case(name: str, inp: str, fmt: str | None, user: str, gt_id: str | None, format_answer: str | None,
             ctx: ToolContext) -> dict:
    gt = load_gt(gt_id) if gt_id else None
    ref: list = []
    agent = DocumentAgent(ask=make_user(user, gt, ref, format_answer), export_format=fmt, run_name=name, ctx=ctx,
                          out_dir=str(resolve("out") / "scenarios"))
    ref.append(agent)
    res = agent.run(resolve(inp))
    tools = [s["tool"] for s in res.steps if s["tool"]]
    out = {"scenario": name, "input": inp, "status": res.status, "message": res.message,
           "export_path": res.export_path, "log": str(Path(res.log_path).relative_to(resolve("."))),
           "n_steps": len(res.steps), "tools_called": tools, "n_distinct_tools": len(set(tools)),
           "questions": [s["tool_input"].get("kind") for s in res.steps
                         if s["action"] == "request_user_confirmation" and isinstance(s["tool_input"], dict)],
           "retries": sum(1 for s in res.steps if s["status"] == "retry"),
           "verification": None if not res.verification else
           {"ok": res.verification["ok"], "failed": res.verification["failed"]}}
    if res.page:
        out["original_text"] = [l["original_text"] for l in res.page["lines"]]
        out["corrected_text"] = [l["corrected_text"] for l in res.page["lines"]]
        out["changes"] = [c for l in res.page["lines"] for c in l["changes"]]
    if gt:
        out["gt_text"] = [l["text"] for l in gt["lines"]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--correction", default="ngram+llm")
    args = ap.parse_args()
    cfg = load_config()
    ctx = ToolContext(cfg, args.model, args.correction)
    results = []
    for name in ("success", "clarification", "error"):
        sc = json.load(open(SCEN_DIR / name / "scenario.json", encoding="utf-8"))
        cases = sc.get("cases") or [{"input": sc["input"]}]
        for i, case in enumerate(cases):
            r = run_case(name if len(cases) == 1 else f"{name}_{i + 1}", case["input"], sc.get("export_format"),
                         sc.get("user", "accept_proposed"), sc.get("page_gt"), sc.get("format_answer"), ctx)
            r["expected_status"] = sc["expected_status"]
            r["passed"] = r["status"] == sc["expected_status"] and (
                r["status"] != "error" or r["export_path"] is None)
            if case.get("note"):
                r["note"] = case["note"]
            results.append(r)
            print(f"[{r['scenario']}] {r['status']} (ожидалось {sc['expected_status']}) — {r['message']}\n"
                  f"   шагов: {r['n_steps']}, инструменты: {sorted(set(r['tools_called']))}, вопросы: {r['questions']}, "
                  f"повторы: {r['retries']}, экспорт: {r['export_path']}\n   журнал: {r['log']}")
    summary = {"created": datetime.now().isoformat(timespec="seconds"), "model": ctx.recognizer.version,
               "correction": args.correction, "llm": ctx.llm.version if ctx.llm else None,
               "passed": sum(r["passed"] for r in results), "total": len(results), "runs": results}
    out = resolve(cfg["paths"]["results"]) / "scenarios.json"
    json.dump(summary, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\nсценариев пройдено: {summary['passed']}/{summary['total']} -> {out}")


if __name__ == "__main__":
    main()
