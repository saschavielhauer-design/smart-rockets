#!/usr/bin/env bash
# Startet Projekte über uv (legt die Umgebung beim ersten Start automatisch an).
# Beispiele:  ./run.sh play   |   ./run.sh train-view   |   ./run.sh test
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v uv >/dev/null 2>&1; then
  echo "uv fehlt. Installation: https://docs.astral.sh/uv/getting-started/installation/" >&2
  exit 1
fi
exec uv run --python 3.13 projekte "${@:-play}"
