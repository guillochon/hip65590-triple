"""Does the motion of the pair's own center of light matter? The contact model gives the photocenter of the pair, measured from its barycenter, against
phase. Scaled by the light of the pair, it is subtracted from the Gaia transits for twelve orientations of the inner orbit on the sky (its node and
sense are unknown), and the chain of the joint fit is reweighted. -> data/results/photocenter.json"""
import json

import joint_fit as j
import numpy as np
from common import P_IN, RES, T0
from roche_lc import moments

D = np.load(RES/"joint.npz"); J = json.loads((RES/"derived.json").read_text()); L = np.load(RES/"lc_contact_s91_sp1.npz")["best"]; q, ci, f, _, T2, _, ph0, sl, sr, st, g2 = L
g = (np.arange(200) + .5)/200; m, _ = moments(g - ph0, q, np.arccos(ci), f, f, 8000., T2, .25, g2, 1., .5 if g2 < .15 else 1., .45, .5, .62, 1, sl, 0., sr, st, 30); c = m[:, :, 1:].sum(1)/m[:, :, :1].sum(1)
mas = J["a_in_rsun"][0]/215.032*float(np.median(D["d_plx"])); k = np.random.default_rng(1).choice(len(D["chain"]), 6000, replace=False); C = D["chain"][k]; share = 1 - np.median(D["d_beta"])/j.y
d = np.array([np.interp((j.ta - T0)/P_IN % 1, g, v, period=1) for v in c.T])*mas*share; wa = j.wa.copy(); base = j.parts(C)[2]; out = {}
out["pair_peak_to_peak_uas"] = (1e3*mas*np.ptp(c, 0)).tolist(); out["max_at_transits_uas"] = float(1e3*np.hypot(*d).max()); out["rms_at_transits_uas"] = float(1e3*np.sqrt((d**2).sum(0).mean())); out["median_transit_error_uas"] = float(1e3*np.median(j.ea)); S = []
for sense in (1, -1):
    for om in np.arange(6)*np.pi/3:
        n, e = d[0]*sense*np.cos(om) - d[1]*np.sin(om), d[0]*sense*np.sin(om) + d[1]*np.cos(om); j.wa = wa - e*j.sp - n*j.cp; w = j.parts(C)[2] - base; w = np.exp(w - w.max()); w /= w.sum()
        S.append([1/(w**2).sum()] + [float(w@D["d_" + v][k] - D["d_" + v][k].mean()) for v in ("M12", "m3", "beta", "inc")])
S = np.array(S); out["largest_shift"] = dict(zip(("M12", "m3", "beta", "inc"), np.abs(S[:, 1:]).max(0).tolist(), strict=True)); out["smallest_effective_samples"] = float(S[:, 0].min()); print(json.dumps(out, indent=1)); (RES/"photocenter.json").write_text(json.dumps(out, indent=1))
