"""Рендер docs/uml/*.puml в PNG.

Порядок попыток:
1) локальный plantuml.jar (docs/uml/plantuml.jar или переменная PLANTUML_JAR) — нужна Java 11+;
2) сервер PlantUML (по умолчанию https://www.plantuml.com/plantuml, можно задать PLANTUML_SERVER).
"""
from __future__ import annotations

import os
import shutil
import string
import subprocess
import sys
import urllib.request
import zlib
from pathlib import Path

UML_DIR = Path(__file__).resolve().parent / "uml"
SERVER = os.environ.get("PLANTUML_SERVER", "https://www.plantuml.com/plantuml")

_PUML_ALPHABET = string.digits + string.ascii_uppercase + string.ascii_lowercase + "-_"
_B64_ALPHABET = string.ascii_uppercase + string.ascii_lowercase + string.digits + "+/"
_TRANS = bytes.maketrans(_B64_ALPHABET.encode(), _PUML_ALPHABET.encode())


def encode_plantuml(text: str) -> str:
    """Кодирование текста диаграммы для URL сервера PlantUML (deflate + особый base64)."""
    import base64

    compressed = zlib.compress(text.encode("utf-8"))[2:-4]  # raw deflate
    return base64.b64encode(compressed).translate(_TRANS).decode().rstrip("=")


def render_with_jar(files: list[Path]) -> bool:
    jar = os.environ.get("PLANTUML_JAR", str(UML_DIR / "plantuml.jar"))
    java = shutil.which("java")
    if not (java and Path(jar).exists()):
        return False
    res = subprocess.run([java, "-jar", jar, "-charset", "UTF-8", "-tpng", *map(str, files)])
    return res.returncode == 0


def render_with_server(files: list[Path]) -> None:
    for f in files:
        url = f"{SERVER}/png/{encode_plantuml(f.read_text(encoding='utf-8'))}"
        req = urllib.request.Request(url, headers={"User-Agent": "uml-render/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        if not data.startswith(b"\x89PNG"):
            raise RuntimeError(f"{f.name}: сервер вернул не PNG")
        f.with_suffix(".png").write_bytes(data)
        print(f"OK  {f.with_suffix('.png').relative_to(UML_DIR.parent.parent)} ({len(data)} байт)")


def main() -> int:
    files = sorted(UML_DIR.glob("*.puml"))
    if not files:
        print("Нет .puml файлов в", UML_DIR)
        return 1
    if render_with_jar(files):
        print("Отрендерено локальным plantuml.jar")
        return 0
    print("plantuml.jar/Java 11+ не найдены — рендер через сервер", SERVER)
    render_with_server(files)
    return 0


if __name__ == "__main__":
    sys.exit(main())
