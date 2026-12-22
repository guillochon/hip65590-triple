"""Contact model of sector 91 when quantities held fixed in lc_fit.py change: primary temperature, limb darkening and spot latitude. Every case starts
from the adopted solution and is sampled anew. The systematic error is the quadratic sum of the largest shift of each kind. -> data/results/lc_sensitivity.json"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from common import RES

V = dict(base={}, T1_7700=dict(T1="7700"), T1_8300=dict(T1="8300"), limb_minus=dict(U1=".30", U2=".35"), limb_plus=dict(U1=".50", U2=".55"), spot_lat30=dict(SLAT="30"), spot_lat60=dict(SLAT="60"))


def one(k):
    tag = "_sens_" + k; subprocess.run([sys.executable, str(Path(__file__).with_name("lc_fit.py"))], env=dict(os.environ, NSTEP="3000", DE="0", START="lc_contact_s91_sp1.npz", THREADS="2", TAG=tag, **V[k]), check=True, capture_output=True); f = RES/f"lc_contact_s91_sp1{tag}.npz"
    with np.load(f) as d: r = {n: [float(c.mean()), float(c.std())] for n, c in zip(d["names"].tolist(), d["chain"].T, strict=True)} | dict(chi2=float(d["chi2"]))
    f.unlink(); return r


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as p: out = dict(zip(V, p.map(one, V), strict=True))
    for k, r in out.items(): print("%-11s chi2 %5.1f  q %.4f  l3 %.4f  i %.1f  fill-out %.2f  T2 %.0f" % (k, r["chi2"], r["q"][0], r["l3"][0], np.degrees(np.arccos(r["cosi"][0])), r["f1"][0], r["T2"][0]))
    P = (("T1_7700", "T1_8300"), ("limb_minus", "limb_plus"), ("spot_lat30", "spot_lat60")); out["systematic"] = {n: float(np.sqrt(sum(max(abs(out[k][n][0] - out["base"][n][0]) for k in p)**2 for p in P))) for n in ("q", "l3", "cosi", "f1", "T2")}; print(out["systematic"])
    (RES/"lc_sensitivity.json").write_text(json.dumps(out, indent=1))
