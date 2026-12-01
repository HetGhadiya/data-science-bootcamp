import sys
from pathlib import Path

WEEK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WEEK / "src"))
