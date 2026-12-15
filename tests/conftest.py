import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "serving")]
os.environ.setdefault("JAVA_HOME", "/opt/homebrew/opt/openjdk@17")
