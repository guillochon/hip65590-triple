"""Abundances and line width of the third star of HIP 65590 from its disentangled Gaia spectrum, by LTE synthesis (synth_lte.py).
Errors: jackknife over eight groups of epochs, refitting the disentangling. Systematics: temperature, gravity, microturbulence, light share and temperature structure.
Iron is corrected by the offset that synth_test.py finds for two well-studied A stars. -> data/results/abundances.json"""
import json
import sys

import numpy as np
import synth_lte as sy
from common import RES
from joblib import Parallel, delayed
from scipy.optimize import least_squares

CAL = json.loads((RES/"synth_test.json").read_text())["1.5"]; FE = [CAL[n + " Fe I"][0] for n in ("HD37594", "HD32115")]          # iron offset of the synthesis on two reference stars
F = RES/"star3_jack.npz"
if not F.exists():
    import triple_spec as T
    B = np.where(T.PRI > .07)[0]; x0 = json.loads((RES/"triple_spec_data.json").read_text())["base"][:3]; sp = lambda u: T.Fit(u).spectra(*x0)[0]  # noqa: E731
    np.savez(F, x=np.exp(T.d.x), A=sp(B), J=[sp(np.delete(B, np.arange(k, len(B), 8))) for k in range(8)])
Z = np.load(F); x, S, J = Z["x"], Z["A"][2], Z["J"][:, 2]; CK = 299792.458
X = 846.2*np.exp(np.arange(0, np.log(869.8/846.2), 2/CK)); NM = ["Fe", "Si", "S", "N"]
ok = np.min([np.abs(x - c) for c in (850.036, 854.444, 866.452)], 0) > .75; ok &= (x > 846.8) & (x < 869.4); err = np.sqrt(7/8*((J - J.mean(0))**2).sum(0)); err = np.maximum(err, .006)
edges = np.array([846.7, 849.4, 851.8, 853.8, 856.2, 857.4, 858.8, 859.7, 860.6, 861.8, 863., 864.2, 865.8, 868.05, 869.5]); W = [np.where(ok & (x >= a) & (x < b))[0] for a, b in zip(edges[:-1], edges[1:], strict=True)]


def model(p, op, atm, y, share=1., full=False):
    ab = {"all": p[0], 14: p[1], 16: p[2], 7: p[3], 20: p[0]}; m = np.interp(x*(1 - p[4]/CK), X, sy.emerge(X, atm, op, ab, abs(p[5]))); m = 1 + share*(m - 1); r, fit = [], np.full(len(x), np.nan)
    for w in W:
        u = x[w] - x[w].mean(); M = m[w, None]*np.vander(u, 3); s = np.linalg.lstsq(M/err[w, None], (1 + y[w])/err[w], rcond=None)[0]; r.append((M@s - 1 - y[w])/err[w]); fit[w] = M@s
    return fit if full else np.concatenate([*r, 1e-2*(p[:4] - 0)])


def fit(T, g, vt, y, share=1., opr=None):
    atm = sy.atmosphere(T, g, opr=opr); op = sy.opacity(X, atm, vt); f = lambda y: least_squares(model, (-.2, 0, 0, -.2, -16, 28.), args=(op, atm, y, share), x_scale=(.1, .1, .1, .1, 1, 3), diff_step=1e-2, bounds=((-3, -3, -3, -3, -40, 5), (1.5,)*4 + (10, 70)), max_nfev=25)  # noqa: E731
    return [f(q) for q in y] if isinstance(y, list) else f(y)


if __name__ == "__main__":
    base = (7600, 4.2, 3.); V = dict(T_minus=(7300, 4.2, 3.), T_plus=(7900, 4.2, 3.), g_minus=(7600, 4., 3.), g_plus=(7600, 4.35, 3.), vt_minus=(7600, 4.2, 2.), vt_plus=(7600, 4.2, 4.))
    R = Parallel(n_jobs=6)([delayed(fit)(*base, [S, *J[:4]])] + [delayed(fit)(*base, list(J[4:]))] + [delayed(fit)(*v, S) for v in V.values()] + [delayed(fit)(*base, S, 1.05)] + [delayed(fit)(*base, S, opr=o) for o in (1., 2.)])
    b, jk = R[0][0], np.array([q.x for q in R[0][1:] + R[1]]); e = np.sqrt(7/8*((jk - jk.mean(0))**2).sum(0)); out = {}
    print("chi2 %.0f for %d pixels" % (2*b.cost, sum(map(len, W)))); sysd = {k: r.x - b.x for k, r in zip([*V, "share", "opr_minus", "opr_plus"], R[2:], strict=True)}
    for i, n in enumerate([*NM, "velocity", "fwhm"]):
        sy_ = np.sqrt(sum(max(abs(sysd[a][i]), abs(sysd[c][i]))**2 for a, c in (("T_minus", "T_plus"), ("g_minus", "g_plus"), ("vt_minus", "vt_plus"), ("share", "share"), ("opr_minus", "opr_plus")))); sy_ = np.hypot(sy_, .15) if n in ("Si", "S", "N") else sy_; out[n] = [float(b.x[i] - (np.mean(FE) if n == "Fe" else 0)), float(e[i]), float(sy_)]         # 0.15 dex: size of the offsets of the other species
        print("%-9s %6.2f +- %.2f (epochs) +- %.2f (model)   " % (n, *out[n]) + " ".join("%s %+.2f" % (k, v[i]) for k, v in sysd.items()))
    (RES/"abundances.json").write_text(json.dumps(out, indent=1)); atm = sy.atmosphere(*base[:2]); op = sy.opacity(X, atm, 3.); fits = dict(best=model(b.x, op, atm, S, full=True), solar=model(np.r_[0, 0, 0, 0, b.x[4:]], op, atm, S, full=True), noN=model(np.r_[b.x[:3], -3, b.x[4:]], op, atm, S, full=True))
    if len(sys.argv) > 1: np.savez(sys.argv[1], x=x, y=1 + S, e=err, **fits)
