"""Repository-relative locations of computed outputs (no machine-specific paths)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "data"            # computed numerical outputs (JSON / text)
FIGURES = ROOT / "results" / "figures"      # figures used in the paper (PDF + PNG)
VERIFY = ROOT / "results" / "verification"  # verification transcripts
for _d in (DATA, FIGURES, VERIFY):
    _d.mkdir(parents=True, exist_ok=True)
