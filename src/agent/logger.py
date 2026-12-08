"""AgentLogger: журнал действий агента в logs/agent_<timestamp>.jsonl.

Запись: timestamp, step, state, action, reason, tool, tool_input (кратко), tool_output (кратко),
status (ok | error | retry | question | answer | decision | finish), duration_ms.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

from src.config import load_config, resolve


def brief(obj, limit: int = 300):
    """Короткое представление входа/выхода инструмента для журнала."""
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    if isinstance(obj, str):
        return obj if len(obj) <= limit else obj[:limit] + "…"
    if isinstance(obj, dict):
        out = {}
        for k, v in list(obj.items())[:20]:
            out[k] = brief(v, limit // 2)
        return out
    if isinstance(obj, (list, tuple)):
        items = [brief(v, limit // 4) for v in obj[:5]]
        return items + ([f"… ещё {len(obj) - 5}"] if len(obj) > 5 else [])
    if hasattr(obj, "shape"):
        return f"array{tuple(obj.shape)}"
    return brief(str(obj), limit)


class AgentLogger:
    def __init__(self, run_name: str | None = None, log_dir: str | Path | None = None):
        cfg = load_config()
        self.dir = resolve(log_dir or cfg["paths"]["logs"])
        self.dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        self.path = self.dir / f"agent_{ts}{'_' + run_name if run_name else ''}.jsonl"
        self.records: list[dict] = []
        self.step = 0

    def log(self, action: str, reason: str = "", tool: str | None = None, tool_input=None, tool_output=None,
            status: str = "ok", duration_ms: float | None = None, state: dict | None = None) -> dict:
        self.step += 1
        rec = {"timestamp": datetime.now().isoformat(timespec="milliseconds"), "step": self.step,
               "state": state or {}, "action": action, "reason": reason, "tool": tool,
               "tool_input": brief(tool_input), "tool_output": brief(tool_output), "status": status,
               "duration_ms": round(duration_ms, 1) if duration_ms is not None else None}
        self.records.append(rec)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return rec
