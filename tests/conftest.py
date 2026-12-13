import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT / "dags"))
sys.path.insert(0, str(ROOT / "frontend"))
os.environ.setdefault("PROJECT_DIR", str(ROOT))
