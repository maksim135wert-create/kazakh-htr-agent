"""Доля задач, успешно выполненных агентом, и задержка на страницу.

    python -m experiments.eval_agent [--correction ngram+llm] [--users accept_proposed oracle]

Задача — составная казахская страница (pages_kk.jsonl, 12 страниц из 100 реальных тестовых слов).
Задача успешна, если: (а) все эталонные строки найдены (IoU ≥ 0.5) и порядок чтения верный;
(б) CER страницы после коррекции < eval.page_cer_threshold; (в) экспорт создан и verify_result пройден.
Пользователь имитируется: accept_proposed (принимает предложения агента, без помощи человека) и
oracle (подтверждает сомнительные слова правильным вариантом — человек в контуре).
Дополнительно: 4 «ошибочных» входа из examples/ — агент должен вернуть error и ничего не экспортировать.
Итог: results/agent_eval.json.
"""
from __future__ import annotations

import argparse
import json
import time

from experiments.common import run_meta, save_json
from scenarios.run_all import make_user
from src.agent.document_agent import DocumentAgent
from src.agent.tools import ToolContext
from src.config import load_config, resolve, set_seed
from src.eval.metrics import cer, segmentation_scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--correction", default="ngram+llm")
    ap.add_argument("--model", default=None)
    ap.add_argument("--users", nargs="*", default=["accept_proposed", "oracle"])
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    cfg = load_config()
    seed = set_seed(args.seed)
    thr = cfg["eval"]["page_cer_threshold"]
    pages = [json.loads(l) for l in open(resolve("data/processed/pages_kk.jsonl"), encoding="utf-8")]
    ctx = ToolContext(cfg, args.model, args.correction)
    res = {"meta": run_meta(seed, model=ctx.recognizer.version, correction=args.correction,
                            page_cer_threshold=thr), "users": {}}
    for user in args.users:
        rows = []
        for p in pages:
            ref: list = []
            agent = DocumentAgent(ask=make_user(user, p, ref), export_format="json", ctx=ctx,
                                  run_name=f"eval_{user}", out_dir=str(resolve("out") / "agent_eval"))
            ref.append(agent)
            t0 = time.perf_counter()
            r = agent.run(resolve(p["image"]))
            latency = time.perf_counter() - t0
            pred_lines = r.page["lines"] if r.page else []
            seg = segmentation_scores([l["bbox"] for l in p["lines"]], [l["bbox"] for l in pred_lines])
            gt_text = "\n".join(l["text"] for l in p["lines"])
            pred_text = "\n".join(l["corrected_text"] for l in pred_lines)
            orig_text = "\n".join(l["original_text"] for l in pred_lines)
            page_cer = cer([gt_text], [pred_text])
            crit = {"lines_found_in_order": seg["all_found"] and seg["order_ok"],
                    "page_cer_below_threshold": page_cer < thr,
                    "export_verified": r.status == "success" and bool(r.verification and r.verification["ok"])}
            rows.append({"page_id": p["page_id"], "style": p["style"], "status": r.status, "message": r.message,
                         "success": all(crit.values()), "criteria": crit, "page_cer": round(page_cer, 4),
                         "page_cer_before_correction": round(cer([gt_text], [orig_text]), 4),
                         "line_recall": round(seg["recall"], 4), "latency_s": round(latency, 2),
                         "n_questions": sum(1 for s in r.steps if s["action"] == "request_user_confirmation"),
                         "n_retries": sum(1 for s in r.steps if s["status"] == "retry"),
                         "timings_ms": {k: round(v, 1) for k, v in r.timings.items()},
                         "log": r.log_path, "gt": gt_text.split("\n"), "pred": pred_text.split("\n")})
            print(f"[{user}] {p['page_id']}: {'OK ' if rows[-1]['success'] else 'FAIL'} CER {page_cer:.3f} "
                  f"{crit} {latency:.1f} с", flush=True)
        n = len(rows)
        res["users"][user] = {
            "task_success_rate": round(sum(r["success"] for r in rows) / n, 4),
            "n_tasks": n, "n_success": sum(r["success"] for r in rows),
            "criteria_rates": {k: round(sum(r["criteria"][k] for r in rows) / n, 4) for k in rows[0]["criteria"]},
            "mean_page_cer": round(sum(r["page_cer"] for r in rows) / n, 4),
            "mean_page_cer_before_correction": round(sum(r["page_cer_before_correction"] for r in rows) / n, 4),
            "mean_latency_s": round(sum(r["latency_s"] for r in rows) / n, 2),
            "max_latency_s": round(max(r["latency_s"] for r in rows), 2),
            "pages": rows}
    # ошибочные входы
    err_rows = []
    for name in ["error_blank.png", "error_overexposed.png", "error_corrupted.jpg", "error_wrong_format.txt"]:
        agent = DocumentAgent(ask=make_user("accept_proposed", None, []), export_format="docx", ctx=ctx,
                              run_name="eval_error", out_dir=str(resolve("out") / "agent_eval"))
        r = agent.run(resolve("examples") / name)
        err_rows.append({"input": name, "status": r.status, "message": r.message, "exported": r.export_path is not None,
                         "handled_correctly": r.status == "error" and r.export_path is None,
                         "n_retries": sum(1 for s in r.steps if s["status"] == "retry")})
        print(f"[error] {name}: {r.status} — {r.message}")
    res["error_inputs"] = {"rate_handled": round(sum(r["handled_correctly"] for r in err_rows) / len(err_rows), 4),
                           "cases": err_rows}
    out = save_json(res, "agent_eval.json")
    print({u: v["task_success_rate"] for u, v in res["users"].items()}, "->", out)


if __name__ == "__main__":
    main()
