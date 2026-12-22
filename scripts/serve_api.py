"""Convenience launcher for the Pashmak Persian TTS API server."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from nimruz_tts.api.__main__ import main

if __name__ == "__main__":
    main()
