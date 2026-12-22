"""Masses without any velocity: timing + astrometry (joint_ta.npz) with the third light of the TESS light curve.

Timing gives a12 sin i; the photocenter gives (m3/M - beta) a and beta a, whose sum is a12 again, so the scale a is free
until beta is known. The light-curve third light supplies it. The two TESS sectors and an allowance of 0.02 for the
difference between the TESS and G bands set the width.  -> data/results/beta_route.json"""
import json

import numpy as np
from common import RES
D = np.load(RES/"joint_ta.npz"); J = json.load(open(RES/"derived.json")); L = [np.load(RES/f"lc_contact_s{s}_sp1.npz")["chain"][:, 5] for s in (91, 46)]
w = np.array([1/x.var() for x in L]); mu = (w*[x.mean() for x in L]).sum()/w.sum(); sg = np.hypot(np.sqrt(1/w.sum()), .02); b = D["d_beta"]
r = np.exp(-.5*((b - mu)/sg)**2); r /= r.sum(); out = {"l3": [float(mu), float(sg)], "neff": float(1/(r**2).sum())}
for k in ("M12", "m3", "a_au", "a3sini"):
    o = np.argsort(D["d_" + k]); c = np.cumsum(r[o]); l, h, u = (D["d_" + k][o][np.searchsorted(c, p)] for p in (.16, .5, .84)); out[k] = [float(h), float(u - h), float(h - l)]
print(out); json.dump(out, open(RES/"beta_route.json", "w"), indent=1)
