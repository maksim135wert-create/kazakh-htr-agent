"""DocumentAgent: цикл «анализ ввода → выбор действия → вызов инструмента → проверка результата».

    agent = DocumentAgent(model="crnn", correction="ngram+llm", ask=my_callback, export_format=None)
    res = agent.run("examples/page.png")        # status: success | error | needs_input
    if res.status == "needs_input":             # интерфейс показывает res.question и вызывает:
        res = agent.resume(answer)

ask(question) -> answer | None. Вопросы:
  {"kind": "doubtful_words", "items": [{"key": "L001:2", "line_id", "word_index", "word", "confidence",
                                         "reasons", "candidates", "line_text"}]}
      ответ: {"words": {"L001:2": "выбранный вариант", ...}}  (не указанные — принимаются как предложено)
  {"kind": "export_format", "options": ["docx", "txt", "json"]}
      ответ: {"format": "docx"}
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

from src.agent.logger import AgentLogger
from src.agent.policy import Action, AgentState, Policy
from src.agent.tools import ToolContext, build_registry
from src.config import load_config, resolve
from src.pipeline.llm_correct import change_ratio
from src.pipeline.preprocess import PageLoadError, assess_quality, decide_sauvola, load_page


@dataclass
class AgentResult:
    status: str                       # success | error | needs_input
    message: str
    page: dict | None = None
    export_path: str | None = None
    verification: dict | None = None
    question: dict | None = None
    log_path: str = ""
    steps: list[dict] = field(default_factory=list)
    timings: dict = field(default_factory=dict)


class DocumentAgent:
    def __init__(self, model: str | None = None, correction: str = "ngram+llm", ask: Callable | None = None,
                 export_format: str | None = None, sauvola: str | None = None, out_dir: str | None = None,
                 cfg: dict | None = None, run_name: str | None = None, ctx: ToolContext | None = None,
                 decode: str | None = None):
        self.cfg = cfg or load_config()
        self.ctx = ctx or ToolContext(self.cfg, model, correction, decode)
        self.registry = build_registry()
        self.policy = Policy(self.cfg)
        self.ask = ask
        self.default_format = export_format
        self.sauvola_override = sauvola
        self.out_dir = out_dir or self.cfg["export"]["out_dir"]
        self.run_name = run_name
        self.logger: AgentLogger | None = None
        self.state: AgentState | None = None
        self.timings: dict = {}

    # ================================================================ публичный API
    def run(self, input_path: str | Path) -> AgentResult:
        self.logger = AgentLogger(self.run_name)
        self.state = AgentState(str(input_path), export_format=self.default_format)
        self.timings = {}
        self.logger.log("start", f"новая задача: {Path(input_path).name}", tool_input={
            "model": self.ctx.model_name, "decode": self.ctx.decode, "correction": self.ctx.correction,
            "export_format": self.default_format}, status="decision")
        return self._loop()

    def resume(self, answer: dict | None) -> AgentResult:
        if self.state is None or self.state.finished:
            raise RuntimeError("нет задачи, ожидающей ответа")
        q = getattr(self, "_pending", None)
        self._pending = None
        self.logger.log("user_answer", "ответ пользователя получен", "request_user_confirmation",
                        q, answer, status="answer", state=self.state.summary())
        self._apply_answer(q, answer)
        return self._loop()

    # ================================================================ основной цикл
    def _loop(self) -> AgentResult:
        st = self.state
        for _ in range(60):  # защита от зацикливания
            action = self.policy.next_action(st)
            if action.name == "finish":
                return self._finish(action)
            res = self._execute(action)
            if isinstance(res, AgentResult):
                return res
        return self._finish(Action("finish", {"status": "error"}, "превышен лимит шагов агента"))

    def _call(self, tool: str, reason: str, log_input: dict, **kwargs):
        st = self.state
        r = self.registry.call(tool, ctx=self.ctx, **kwargs)
        self.timings[tool] = self.timings.get(tool, 0.0) + r.duration_ms
        if not r.ok:
            st.failed_tools[tool] = st.failed_tools.get(tool, 0) + 1
            self.logger.log(tool, reason, tool, log_input, r.error, "error", r.duration_ms, st.summary())
        return r

    def _execute(self, a: Action):
        st, log = self.state, self.logger
        if a.name == "analyze_input":
            t0 = time.perf_counter()
            st.analysis = self._analyze_input(st.input_path)
            st.input_ok = st.analysis["ok"]
            st.sauvola_mode = st.analysis.get("sauvola_mode", "auto")
            log.log("analyze_input", a.reason, None, {"path": st.input_path}, st.analysis,
                    "ok" if st.input_ok else "error", (time.perf_counter() - t0) * 1000, st.summary())
            return None
        if a.name == "retry_note":
            log.log("decision", a.reason, None, a.params, None, "retry", state=st.summary())
            return None
        if a.name == "preprocess_page":
            params = dict(a.params)
            r = self._call("preprocess_page", a.reason, params, image_path=st.input_path, image=self._image, **params)
            if r.ok:
                st.pre = r.output
                params["used_sauvola"] = r.output.sauvola_used
                st.preprocess_attempts.append(params)
                log.log("preprocess_page", a.reason, "preprocess_page", a.params, {
                    "sauvola_used": r.output.sauvola_used, "skew_deg": r.output.skew_deg,
                    "why": r.output.params["reason"], "quality": r.output.quality.__dict__},
                    "retry" if len(st.preprocess_attempts) > 1 else "ok", r.duration_ms, st.summary())
            return None
        if a.name == "detect_text_regions":
            r = self._call("detect_text_regions", a.reason, {"image": st.pre.enhanced}, enhanced=st.pre.enhanced)
            if r.ok:
                st.regions = r.output
                log.log("detect_text_regions", a.reason, "detect_text_regions", {"image": st.pre.enhanced},
                        {"n_regions": len(r.output)}, "ok", r.duration_ms, st.summary())
            return None
        if a.name == "segment_lines":
            r = self._call("segment_lines", a.reason, {"n_regions": len(st.regions)},
                           gray=st.pre.gray, regions=st.regions, binary=st.pre.binary)
            if r.ok:
                st.lines = r.output
                status = "ok" if st.lines else "error"
                log.log("segment_lines", a.reason, "segment_lines", {"n_regions": len(st.regions)},
                        {"n_lines": len(st.lines), "bboxes": [l.bbox for l in st.lines]}, status, r.duration_ms,
                        st.summary())
            return None
        if a.name == "recognize_lines":
            r = self._call("recognize_lines", a.reason, {"n_lines": len(st.lines), "model": self.ctx.model_name},
                           lines=st.lines)
            if r.ok:
                st.hyps = r.output
                mean_conf = sum(h.confidence for h in st.hyps) / max(1, len(st.hyps))
                log.log("recognize_lines", a.reason, "recognize_lines",
                        {"n_lines": len(st.lines), "model": self.ctx.recognizer.version},
                        {"texts": [h.text for h in st.hyps], "mean_confidence": round(mean_conf, 3)},
                        "ok", r.duration_ms, st.summary())
            return None
        if a.name == "suggest_corrections":
            r = self._call("suggest_corrections", a.reason, {"mode": self.ctx.correction}, hypotheses=st.hyps)
            if r.ok:
                st.corrections = r.output
                notes = [n for l in r.output["lines"] for n in l["notes"]]
                log.log("suggest_corrections", a.reason, "suggest_corrections", {"mode": self.ctx.correction},
                        {"n_edits": r.output["n_edits"], "n_doubtful": r.output["n_doubtful"],
                         "llm": r.output["llm"], "notes": notes[:5],
                         "edits": [e for l in r.output["lines"] for e in l["edits"]][:8]},
                        "ok", r.duration_ms, st.summary())
            return None
        if a.name == "request_user_confirmation":
            q = self._question(a.params["kind"])
            r = self._call("request_user_confirmation", a.reason, q, question=q, ask=self.ask)
            if not r.ok:
                return None
            log.log("request_user_confirmation", a.reason, "request_user_confirmation", q, r.output,
                    "question", r.duration_ms, st.summary())
            if a.params["kind"] == "export_format":
                st.format_asked = True
            if r.output is None:
                self._pending = q
                return AgentResult("needs_input", "требуется ответ пользователя", question=q,
                                   log_path=str(self.logger.path), steps=self.logger.records)
            self._apply_answer(q, r.output)
            return None
        if a.name == "set_default_format":
            st.export_format = "docx"
            log.log("decision", a.reason, None, None, {"format": "docx"}, "decision", state=st.summary())
            return None
        if a.name == "build_page":
            st.page = self._build_page()
            log.log("build_page", a.reason, None, None, {"n_lines": len(st.page["lines"]),
                    "n_changes": sum(len(l["changes"]) for l in st.page["lines"])}, "ok", state=st.summary())
            return None
        if a.name in ("export_document", "reexport"):
            if a.name == "reexport":
                st.verify_attempts += 1
            r = self._call("export_document", a.reason, {"fmt": st.export_format}, page=st.page,
                           fmt=st.export_format, out_dir=self.out_dir)
            if r.ok:
                st.export_path, st.verification = r.output, None
                log.log("export_document", a.reason, "export_document", {"fmt": st.export_format},
                        {"path": r.output}, "ok", r.duration_ms, st.summary())
            return None
        if a.name == "verify_result":
            r = self._call("verify_result", a.reason, {"export_path": st.export_path}, page=st.page,
                           export_path=st.export_path)
            if r.ok:
                st.verification = r.output
                log.log("verify_result", a.reason, "verify_result", {"export_path": st.export_path},
                        {"ok": r.output["ok"], "failed": r.output["failed"],
                         "checks": [(c["name"], c["ok"], c["value"]) for c in r.output["checks"]]},
                        "ok" if r.output["ok"] else "error", r.duration_ms, st.summary())
            return None
        if a.name == "rollback_edits":
            ids = set(a.params["lines"])
            for l in st.page["lines"]:
                if l["line_id"] in ids:
                    user = [c for c in l["changes"] if c["source"] == "user"]
                    words = l["original_text"].split(" ")
                    for c in user:
                        if c["word_index"] < len(words):
                            words[c["word_index"]] = c["corrected"]
                    l["corrected_text"], l["changes"] = " ".join(words), user
                    l["notes"] = l.get("notes", []) + ["правки LLM/n-грамм откатаны агентом (verify_result)"]
            st.rolled_back, st.export_path, st.verification = True, None, None
            log.log("rollback_edits", a.reason, None, a.params, {"lines": sorted(ids)}, "retry", state=st.summary())
            return None
        raise ValueError(f"неизвестное действие {a.name}")

    # ================================================================ вспомогательные шаги
    @property
    def _image(self):
        return getattr(self, "_loaded_image", None)

    def _analyze_input(self, path: str) -> dict:
        ac = self.cfg["agent"]
        p = Path(path)
        info = {"file": p.name, "ok": False}
        if not p.exists():
            info["error"] = "файл не найден"
            return info
        info["size_mb"] = round(p.stat().st_size / 1e6, 3)
        if p.suffix.lower() not in ac["allowed_inputs"]:
            info["error"] = f"неподдерживаемый формат {p.suffix} (допустимы: {', '.join(ac['allowed_inputs'])})"
            return info
        if info["size_mb"] > ac["max_file_mb"]:
            info["error"] = f"файл больше {ac['max_file_mb']} МБ"
            return info
        try:
            img = load_page(p)
        except PageLoadError as e:
            info["error"] = str(e)
            return info
        self._loaded_image = img
        import cv2

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        q = assess_quality(gray)
        info.update({"ok": True, "width": img.shape[1], "height": img.shape[0], "quality": q.__dict__})
        mode = self.sauvola_override or self.cfg["preprocess"]["sauvola"]
        if mode == "auto":
            use, why = decide_sauvola("auto", q, self.cfg["preprocess"])
            info["sauvola_mode"], info["sauvola_reason"] = ("always" if use else "never"), why
        else:
            info["sauvola_mode"], info["sauvola_reason"] = mode, "задано пользователем"
        if q.blank:
            info["warning"] = "страница выглядит пустой или засвеченной — возможна ошибка"
        return info

    def _question(self, kind: str) -> dict:
        st = self.state
        if kind == "export_format":
            return {"kind": "export_format", "options": ["docx", "txt", "json"],
                    "text": "В каком формате сохранить документ?"}
        items = []
        for ln, cl in zip(st.lines, st.corrections["lines"]):
            for w in cl["doubtful"]:
                items.append({"key": f"{ln.line_id}:{w['index']}", "line_id": ln.line_id, "word_index": w["index"],
                              "word": w["text"], "confidence": w["confidence"], "reasons": w["reasons"],
                              "candidates": w["candidates"], "line_text": cl["text"]})
        return {"kind": "doubtful_words", "items": items,
                "text": "Подтвердите сомнительные слова: выберите вариант или введите свой."}

    def _apply_answer(self, q: dict | None, answer: dict | None) -> None:
        st = self.state
        answer = answer or {}
        if q and q["kind"] == "export_format":
            fmt = (answer.get("format") or "").lower()
            st.export_format = fmt if fmt in ("docx", "txt", "json") else None
            return
        if q and q["kind"] == "doubtful_words":
            st.user_answers = answer.get("words", {})
            st.words_confirmed = True

    def _build_page(self) -> dict:
        st = self.state
        answers = st.user_answers or {}
        lines = []
        for ln, h, cl in zip(st.lines, st.hyps, st.corrections["lines"]):
            words = cl["text"].split(" ")
            changes = [dict(e) for e in cl["edits"]]
            confirmed = "auto"
            for w in cl["doubtful"]:
                key = f"{ln.line_id}:{w['index']}"
                if key in answers and w["index"] < len(words):
                    chosen = answers[key]
                    confirmed = "user"
                    if chosen != words[w["index"]]:
                        changes = [c for c in changes if c["word_index"] != w["index"]]
                        orig_words = h.text.split(" ")
                        orig = orig_words[w["index"]] if w["index"] < len(orig_words) else w["text"]
                        if chosen != orig:
                            changes.append({"word_index": w["index"], "original": orig, "corrected": chosen,
                                            "source": "user", "reason": "выбор пользователя"})
                        words[w["index"]] = chosen
                    else:
                        for c in changes:
                            if c["word_index"] == w["index"]:
                                c["reason"] += " (подтверждено пользователем)"
            lines.append({"line_id": ln.line_id, "bbox": list(ln.bbox), "original_text": h.text,
                          "corrected_text": " ".join(words), "confidence": round(h.confidence, 4),
                          "nbest": [t for t, _ in h.nbest[:3]], "changes": sorted(changes, key=lambda c: c["word_index"]),
                          "doubtful": cl["doubtful"], "confirmed_by": confirmed, "notes": cl["notes"]})
        return {"page_id": Path(st.input_path).stem, "source_image": str(st.input_path),
                "model": self.ctx.recognizer.version, "correction": self.ctx.correction,
                "created": datetime.now().isoformat(timespec="seconds"),
                "preprocess": {"sauvola_used": st.pre.sauvola_used, "skew_deg": st.pre.skew_deg},
                "lines": lines}

    def _finish(self, a: Action) -> AgentResult:
        st = self.state
        st.finished, st.status, st.message = True, a.params.get("status", "error"), a.reason
        if st.status != "success" and st.export_path and Path(st.export_path).exists():
            Path(st.export_path).unlink()   # непроверенный результат не оставляем
            st.export_path = None
        self.logger.log("finish", a.reason, None, None, {"status": st.status, "export_path": st.export_path,
                        "timings_ms": {k: round(v, 1) for k, v in self.timings.items()}}, "finish",
                        state=st.summary())
        return AgentResult(st.status, st.message, st.page, st.export_path, st.verification, None,
                           str(self.logger.path), self.logger.records, dict(self.timings))
