"""Path set-up shared by the figure scripts: makes analysis/ importable and loads the joint posterior."""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"analysis"))
os.environ.setdefault("OMP_NUM_THREADS", "2")
RES = ROOT/"data"/"results"


def joint(tag=""):
    return np.load(RES/f"joint{tag}.npz")
