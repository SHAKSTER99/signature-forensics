import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("SIGFORENSICS_ROOT", str(ROOT))

import sys
sys.path.insert(0, str(ROOT / "src"))

HEADERS = {"sec-fetch-site": "same-origin"}
