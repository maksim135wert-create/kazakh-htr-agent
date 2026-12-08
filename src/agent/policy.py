"""Политика выбора действия DocumentAgent: явные правила над состоянием.

Следующее действие — первый шаг конвейера, чьи входы уже есть, а выхода ещё нет, с исключениями:
  * ввод не прошёл анализ → finish(error);
  * строк не найдено или распознавание нечитаемо → повтор preprocess_page с другими параметрами
    (переключение Сауволы, другое окно/k), после max_retries → finish(error), без экспорта;
  * есть сомнительные слова или не указан формат → request_user_confirmation;
  * verify_result не пройден из-за чрезмерной правки → откат правок LLM и повторный экспорт.
Опционально (agent.planner: llm) Qwen3 выбирает инструмент из допустимых; невалидный ответ → правила.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Action:
    name: str                      # имя инструмента или analyze_input / apply_answers / rollback_edits / finish
    params: dict = field(default_factory=dict)
    reason: str = ""


@dataclass
class AgentState:
    input_path: str
    analysis: dict | None = None
    input_ok: bool | None = None
    sauvola_mode: str = "auto"
    preprocess_attempts: list[dict] = field(default_factory=list)   # параметры уже сделанных попыток
    pre: object = None
    regions: list | None = None
    lines: list | None = None
    hyps: list | None = None
    corrections: dict | None = None
    words_confirmed: bool = False
    user_answers: dict | None = None
    export_format: str | None = None
    format_asked: bool = False
    page: dict | None = None
    export_path: str | None = None
    verification: dict | None = None
    verify_attempts: int = 0
    rolled_back: bool = False
    failed_tools: dict = field(default_factory=dict)
    finished: bool = False
    status: str = "running"
    message: str = ""

    def summary(self) -> dict:
        """Кратко для журнала: какие артефакты уже есть."""
        return {"input_ok": self.input_ok, "preprocess_attempts": len(self.preprocess_attempts),
                "regions": None if self.regions is None else len(self.regions),
                "lines": None if self.lines is None else len(self.lines),
                "hyps": None if self.hyps is None else len(self.hyps),
                "corrections": self.corrections is not None, "words_confirmed": self.words_confirmed,
                "export_format": self.export_format, "exported": self.export_path is not None,
                "verified": None if self.verification is None else self.verification["ok"]}


class Policy:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.max_retries = cfg["agent"]["max_retries"]

    # ---------------------------------------------------------------- расписание повторов предобработки
    def retry_params(self, state: AgentState) -> dict | None:
        pc = self.cfg["preprocess"]
        first = state.preprocess_attempts[0] if state.preprocess_attempts else {"sauvola": state.sauvola_mode}
        toggled = "never" if first.get("used_sauvola") else "always"
        schedule = [
            {"sauvola": toggled, "reason": f"переключение Сауволы ({'выкл' if toggled == 'never' else 'вкл'})"},
            {"sauvola": "always", "window": pc["sauvola_window"] * 2, "k": 0.1,
             "reason": "Саувола с большим окном и меньшим k (бледный текст/засветка)"},
        ]
        n_retry = len(state.preprocess_attempts) - 1
        if n_retry >= min(self.max_retries, len(schedule)):
            return None
        return schedule[n_retry]

    def _reset_after_preprocess(self, state: AgentState) -> None:
        state.pre = state.regions = state.lines = state.hyps = state.corrections = None

    # ---------------------------------------------------------------- выбор действия
    def next_action(self, state: AgentState) -> Action:
        ac = self.cfg["agent"]
        if state.analysis is None:
            return Action("analyze_input", reason="сначала проверить формат, размер, читаемость и контраст")
        if state.input_ok is False:
            return Action("finish", {"status": "error"}, state.analysis.get("error", "ввод не прошёл проверку"))
        for tool, n in state.failed_tools.items():
            if n > 1:
                return Action("finish", {"status": "error"}, f"инструмент {tool} завершился ошибкой дважды")
        if state.pre is None:
            if not state.preprocess_attempts:
                return Action("preprocess_page", {"sauvola": state.sauvola_mode},
                              f"предобработка; Саувола: {state.sauvola_mode} ({state.analysis.get('sauvola_reason')})")
            rp = self.retry_params(state)
            if rp is None:
                return Action("finish", {"status": "error"}, "попытки предобработки исчерпаны")
            reason = rp.pop("reason")
            return Action("preprocess_page", rp, f"повтор: {reason}")
        if state.regions is None:
            return Action("detect_text_regions", reason="найти текстовые области (DBNet)")
        if state.lines is None:
            return Action("segment_lines", reason=f"объединить {len(state.regions)} областей в строки")
        if len(state.lines) < ac["min_lines"]:
            if self.retry_params(state) is not None:
                self._reset_after_preprocess(state)
                return self.next_action(state)
            return Action("finish", {"status": "error"},
                          "текст на странице не найден после всех попыток — экспорт не выполняется")
        if state.hyps is None:
            return Action("recognize_lines", reason=f"распознать {len(state.lines)} строк")
        mean_conf = sum(h.confidence for h in state.hyps) / max(1, len(state.hyps))
        if mean_conf < ac["min_mean_confidence"] and not state.corrections:
            if self.retry_params(state) is not None:
                self._reset_after_preprocess(state)
                return Action("retry_note", {"mean_conf": mean_conf},
                              f"средняя уверенность {mean_conf:.2f} < {ac['min_mean_confidence']}: "
                              "страница плохо читается, пробуем другую предобработку")
            return Action("finish", {"status": "error"},
                          f"страница нечитаема: средняя уверенность {mean_conf:.2f} < {ac['min_mean_confidence']} "
                          "после всех попыток — экспорт не выполняется")
        if state.corrections is None:
            return Action("suggest_corrections", reason="подобрать исправления (n-граммы + Qwen3) и найти сомнительные слова")
        n_doubt = state.corrections["n_doubtful"]
        if n_doubt and not state.words_confirmed:
            return Action("request_user_confirmation", {"kind": "doubtful_words"},
                          f"{n_doubt} сомнительных слов (уверенность ниже порога, имена, числа, расхождения)")
        if state.export_format is None:
            if not state.format_asked:
                return Action("request_user_confirmation", {"kind": "export_format"}, "формат экспорта не указан")
            return Action("set_default_format", reason="пользователь не выбрал формат — используется docx")
        if state.page is None:
            return Action("build_page", reason="собрать структуру документа с исходной и исправленной версиями")
        if state.export_path is None:
            return Action("export_document", {"fmt": state.export_format}, f"экспорт в {state.export_format}")
        if state.verification is None:
            return Action("verify_result", reason="проверить строки, правки и файл экспорта")
        if not state.verification["ok"]:
            if state.verification.get("over_edited_lines") and not state.rolled_back:
                return Action("rollback_edits", {"lines": state.verification["over_edited_lines"]},
                              "откат чрезмерных правок LLM и повторный экспорт")
            if state.verify_attempts < 2 and "файл открывается и содержит все строки в правильном порядке" in \
                    state.verification["failed"]:
                return Action("reexport", reason="файл экспорта не совпал с документом — экспорт заново")
            return Action("finish", {"status": "error"}, f"проверка не пройдена: {state.verification['failed']}")
        return Action("finish", {"status": "success"}, "все проверки verify_result пройдены")
