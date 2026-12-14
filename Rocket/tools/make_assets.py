"""Erzeugt ``assets/`` neu (alles selbst erstellt, CC0): ``python tools/make_assets.py``."""

import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from projekte.game.assetgen import generate_all  # noqa: E402

if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent / "assets"
    generate_all(root)
    print(f"Assets geschrieben nach {root}")
