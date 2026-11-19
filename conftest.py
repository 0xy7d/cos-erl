import sys
from pathlib import Path

# Make `algorithms`, `operators`, `environments`, `evaluation` importable from the
# package root when running pytest from the repo.
sys.path.insert(0, str(Path(__file__).resolve().parent))
