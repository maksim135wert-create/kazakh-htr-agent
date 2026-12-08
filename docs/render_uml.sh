#!/usr/bin/env bash
# Рендер UML-диаграмм docs/uml/*.puml -> PNG (локальный plantuml.jar или сервер PlantUML)
set -euo pipefail
cd "$(dirname "$0")/.."
python docs/render_uml.py
