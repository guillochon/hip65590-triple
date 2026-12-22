"""Checks of abundances.py: known third-star spectra put through the disentangling (it is linear, so their lines are added to the data), and the
size of the nitrogen signal in the larger star against the errors of its spectrum. -> data/results/abundance_checks.json"""
import json

import abundances as ab
import numpy as np
import synth_lte as sy
import triple_spec as T
from common import RES

d = T.d; B = np.where(T.PRI > .07)[0]; x0 = json.loads((RES/"triple_spec_data.json").read_text())["base"][:3]; base = (7600, 4.2, 3.); atm = sy.atmosphere(*base[:2]); op = sy.opacity(ab.X, atm, 3.); L = T.shares(); out = {}
old = np.interp(ab.x, ab.x, ab.S); f0 = T.Fit(B); s0 = f0.spectra(*x0)[0][2]; print("reproduces the stored spectrum to", np.abs(s0 - ab.S).max())
for nm, met, nit, fw in (("solar", 0., 0., 26.), ("metal poor", -.6, -.6, 26.), ("solar, rotating", 0., 0., 40.)):
    new = np.interp(ab.x*(1 + 16/ab.CK), ab.X, sy.emerge(ab.X, atm, op, {"all": met, 7: nit}, fw)) - 1; FF = d.F.copy()
    dl = new - (np.interp(ab.x*(1 + 16.04/ab.CK), ab.X, sy.emerge(ab.X, atm, op, {"all": -.58, 14: -.21, 16: -.67, 7: -1.18}, 25.4)) - 1)               # swap the fitted lines for the known ones
    for j in B: FF[j] = FF[j] + L[2, j]*(d.smat(-d.a3*d.orb[j])@dl)
    s = T.Fit(B, F=FF).spectra(*x0)[0][2]; r = ab.fit(*base, s); out[nm] = r.x.tolist(); print("%-16s in Fe %.2f N %.2f FWHM %.0f -> Fe %.2f Si %.2f S %.2f N %.2f v %.1f FWHM %.1f  chi2 %.0f" % (nm, met, nit, fw, *r.x, 2*r.cost))
print("--- nitrogen in the larger star"); a1 = sy.atmosphere(8000, 4.16); o7 = sy.opacity(ab.X, a1, 3., keep=(7,)); v = np.arange(-240, 241, 2.); k = np.sqrt(np.maximum(1 - (v/201.)**2, 0)); k /= k.sum(); w = (ab.x > 867.6) & (ab.x < 869.3)
dep = {e: np.interp(ab.x, ab.X, np.convolve(1 - sy.emerge(ab.X, a1, o7, {7: e}), k, "same")) for e in (0., .7, 1.)}; J1 = ab.Z["J"][:, 0]; e1 = np.sqrt(7/8*((J1 - J1.mean(0))**2).sum(0))
for e, y in dep.items(): out[f"N_depth_{e}"] = float(y[w].max()); print("N %+.1f dex: greatest depth %.4f" % (e, y[w].max()))
t = dep[.7] - dep[0.]; u = np.vander(ab.x[w] - 868.45, 2); q = lambda y: np.linalg.lstsq(np.column_stack([t[w], u]), y[w], rcond=None)[0][0]  # noqa: E731
j = np.array([q(y) for y in J1]); print("amplitude of a +0.7 dex signal: error %.2f (1 = the signal), median error of the spectrum there %.4f" % (np.sqrt(7/8*((j - j.mean())**2).sum()), np.median(e1[w]))); out["N_amplitude_error"] = float(np.sqrt(7/8*((j - j.mean())**2).sum()))
(RES/"abundance_checks.json").write_text(json.dumps(out, indent=1))
