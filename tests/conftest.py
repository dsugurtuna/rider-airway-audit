import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
for folder in ("code", "tools"):
    sys.path.insert(0, str(REPO / folder))
