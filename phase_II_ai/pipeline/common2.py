"""Paths shared by the Phase II scripts. Phase I outputs are read from phase_I_ai/out/."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # phase_II_ai/
P1 = ROOT.parent / "phase_I_ai"
sys.path.insert(0, str(P1 / "pipeline"))
from common import DATA, OUT as P1_OUT, signal  # noqa: E402  (Phase I paths and signal channel)

OUT = ROOT / "out"        # Phase II intermediate results
PAGE = ROOT / "page"      # the interactive page and its data

MODEL = "cpsam_v2"
PS, BSIZE = 8, 256        # cpsam token size and tile size (fixed by the model)
# Points in the network where per-cell features are taken: input to block 1 ("embed"),
# outputs of blocks 4..24, and the 256-d neck that feeds the readout.
LAYERS = ["embed", "b04", "b08", "b12", "b16", "b20", "b24", "neck"]
BLOCK_OUT = {3: "b04", 7: "b08", 11: "b12", 15: "b16", 19: "b20", 23: "b24"}

# Runs: the base run at default settings, and the rescaled glioma runs from Phase I
RUNS = {"base": None, "glioma_d60": 60.0, "glioma_d80": 80.0, "glioma_d100": 100.0, "glioma_d120": 120.0}


def p1_run_dir(run):
    return P1_OUT if run == "base" else P1_OUT / "runs" / run
