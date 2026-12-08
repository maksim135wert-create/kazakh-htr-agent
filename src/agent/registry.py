"""ToolRegistry: реестр инструментов агента (имя → функция, описание, схема входа и выхода)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Tool:
    name: str
    fn: Callable[..., Any]
    description: str
    input_schema: dict = field(default_factory=dict)
    output_schema: dict = field(default_factory=dict)


@dataclass
class ToolResult:
    tool: str
    ok: bool
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, name: str, fn: Callable, description: str, input_schema: dict | None = None,
                 output_schema: dict | None = None) -> None:
        if name in self._tools:
            raise ValueError(f"инструмент {name} уже зарегистрирован")
        self._tools[name] = Tool(name, fn, description, input_schema or {}, output_schema or {})

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def describe(self) -> list[dict]:
        return [{"name": t.name, "description": t.description, "input": t.input_schema, "output": t.output_schema}
                for t in self._tools.values()]

    def call(self, name: str, **kwargs) -> ToolResult:
        if name not in self._tools:
            return ToolResult(name, False, error=f"неизвестный инструмент: {name}")
        tool = self._tools[name]
        missing = [k for k, v in tool.input_schema.items() if v.get("required") and k not in kwargs]
        if missing:
            return ToolResult(name, False, error=f"нет обязательных аргументов: {missing}")
        t0 = time.perf_counter()
        try:
            out = tool.fn(**kwargs)
            return ToolResult(name, True, out, None, (time.perf_counter() - t0) * 1000)
        except Exception as e:  # noqa: BLE001 — ошибка инструмента возвращается агенту, а не роняет его
            return ToolResult(name, False, None, f"{type(e).__name__}: {e}", (time.perf_counter() - t0) * 1000)
