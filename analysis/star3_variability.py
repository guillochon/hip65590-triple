"""Equation 2 assumes a third star of constant brightness. This script bounds its variability and the effect on the solution.
1. TESS: the largest sinusoid left after the phase curve of the pair, for periods between 1 h and 10 d.
2. Gaia: the scatter of the G flux about the phase curve at the transits themselves; the joint fit is repeated with all of it given to the third star.
3. Random sinusoids of the third star, 1 per cent in amplitude, put into the model of the transits. All by reweighting the chain of the joint fit.
-> data/results/star3_variability.json"""
import json

import joint_fit as j
import numpy as np
from astropy.timeseries import LombScargle
from common import P_IN, RES, T0, tess

D = np.load(RES/"joint.npz"); out = {}; beta = float(np.median(D["d_beta"]))
for s, (t, f) in tess().items():
    ph = (t - T0)/P_IN % 1; A = np.column_stack([np.ones(len(t))] + [g(2*np.pi*n*ph) for n in range(1, 21) for g in (np.sin, np.cos)]); gap = np.cumsum(np.r_[0, np.diff(t) > .8]); f = f/np.median(f)
    B = np.column_stack([A] + [(gap == k)*(t - t.mean())**p for k in np.unique(gap) for p in ((0, 1, 2) if k else (1, 2))]); w = np.ones(len(t))
    for _ in range(8): c = np.linalg.lstsq(B*w[:, None], f*w, rcond=None)[0]; r = f - B@c; sg = 1.4826*np.median(np.abs(r)); w = (np.abs(r) < 4*sg).astype(float)
    k = w > 0; fr = np.arange(.1, 24, .005); a = np.sqrt(LombScargle(t[k], r[k]).power(fr, normalization="psd")*4/k.sum()); m = a.argmax(); out[f"tess{s}"] = dict(max_amplitude_total=float(a[m]), period=float(1/fr[m]), max_amplitude_star3=float(a[m]/.39), scatter=float(sg))
Fr = (j.ga.f.values - j.F@j.c)/j.c[0]; g = ~j.bad; out["gaia_rms_total"] = float(Fr[g].std()); out["gaia_rms_star3"] = float(Fr[g].std()/beta)
k = np.random.default_rng(1).choice(len(D["chain"]), 6000, replace=False); X = D["chain"][k]; y = j.y.copy(); L0 = j.parts(X)[2]; Q = ("M12", "m3", "beta", "inc")


def shift(s):
    """Shifts of the solution when the third star is brighter by the fraction s at the transits; the total flux y is measured and stays."""
    j.y = y/(1 + s); w = j.parts(X)[2] - L0; j.y = y; w = np.exp(w - w.max()); w /= w.sum(); return [float(w@D["d_" + q][k] - D["d_" + q][k].mean()) for q in Q] + [float(1/(w**2).sum())]


out["gaia_worst_case"] = dict(zip((*Q, "effective"), shift(np.where(g, Fr, 0)/beta), strict=True)); rng = np.random.default_rng(3); S = np.array([shift(.01*np.sin(2*np.pi*(j.ta/10**rng.uniform(-1, 3) + rng.uniform()))) for _ in range(100)])
out["one_per_cent"] = dict(rms=dict(zip(Q, S[:, :4].std(0).tolist(), strict=True)), largest=dict(zip(Q, np.abs(S[:, :4]).max(0).tolist(), strict=True)), smallest_effective=float(S[:, 4].min()))
print(json.dumps(out, indent=1)); (RES/"star3_variability.json").write_text(json.dumps(out, indent=1))
