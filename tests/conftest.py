import os
from pathlib import Path

os.environ.setdefault("RESULTS_DIR", str(Path(__file__).resolve().parents[1] / "results"))
