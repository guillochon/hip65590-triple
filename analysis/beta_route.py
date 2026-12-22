"""Masses without any velocity: timing + astrometry (joint_ta.npz) with the third light of the TESS light curve.

Timing gives a12 sin i; the photocenter gives (m3/M - beta) a and beta a, whose sum is a12 again, so the scale a is free
until beta is known. The light-curve third light supplies it, moved to the G band by the offset of bandpass.py. The width combines the two TESS
sectors, the uncertainty of the offset and the changes of the third light when fixed quantities of the light-curve model change (lc_sensitivity.py).  -> data/results/beta_route.json"""
import json

import numpy as np
from common import RES
D = np.load(RES/"joint_ta.npz"); J = json.load(open(RES/"derived.json")); L = [np.load(RES/f"lc_contact_s{s}_sp1.npz")["chain"][:, 5] for s in (91, 46)]
w = np.array([1/x.var() for x in L]); mu = (w*[x.mean() for x in L]).sum()/w.sum(); F, S = (json.load(open(RES/f"{k}.json")) for k in ("bandpass", "lc_sensitivity")); sy = S["systematic"]["l3"]
sg = np.sqrt(1/w.sum() + F["spread"]**2 + sy**2); mu += F["base"]; b = D["d_beta"]
r = np.exp(-.5*((b - mu)/sg)**2); r /= r.sum(); out = {"l3": [float(mu), float(sg)], "neff": float(1/(r**2).sum())}
for k in ("M12", "m3", "a_au", "a3sini"):
    o = np.argsort(D["d_" + k]); c = np.cumsum(r[o]); l, h, u = (D["d_" + k][o][np.searchsorted(c, p)] for p in (.16, .5, .84)); out[k] = [float(h), float(u - h), float(h - l)]
# the prior: uniform in a3 sin i between 0.2 and 6 au. Other upper bounds, and a prior uniform in the logarithm
a3 = D["d_a3sini"]; out["priors"] = {}
for nm, v in (("a3sini < 3", a3 < 3), ("a3sini < 4", a3 < 4), ("a3sini < 5", a3 < 5), ("a3sini < 6", a3 < 6), ("log-uniform", 1/a3)):
    p = r*v; p /= p.sum(); out["priors"][nm] = {}
    for k in ("M12", "m3"): o = np.argsort(D["d_" + k]); out["priors"][nm][k] = [float(D["d_" + k][o][np.searchsorted(np.cumsum(p[o]), x)]) for x in (.5, .16, .84)]
out["fraction a3sini > 5"] = float(r[a3 > 5].sum())
print(json.dumps(out)); json.dump(out, open(RES/"beta_route.json", "w"), indent=1)
