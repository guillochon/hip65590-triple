"""Errors of the third star's velocities from simulated spectra, with the correlations that the shared template makes. Each simulated epoch is the broad
part of the observed spectrum plus the average narrow-lined spectrum at the measured velocity plus noise at the quoted pixel errors. The whole measurement
of rv_third.py, template included, is repeated on every simulated set. The covariance then replaces the formal errors in the joint fit by
reweighting its chain. -> data/results/rv_errors.json"""
import json

import numpy as np
import pandas as pd
import psutil
import rv_third as r
from common import RES
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter1d

N = 200; R = np.array([r.shift(f, u) for f, u in zip(r.F, r.v_rel, strict=True)]); W = 1/np.median(r.E, 1)**2; T = (W[:, None]*R).sum(0)/W.sum()


def one(seed):
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); rng = np.random.default_rng(seed); F = []
    for i, u, a in zip(r.ids, r.v_rel, r.dep, strict=True):
        s = r.spec[i]; m = np.isfinite(s.flux) & np.isfinite(s.flux_error); lw = np.log(s.wavelength[m]); f = np.interp(r.x, lw, s.flux[m]); clean = gaussian_filter1d(f, r.FILT/r.DV) + a*r.shift(T, -u)
        y = np.interp(lw, r.x, clean) + rng.normal(size=m.sum())*s.flux_error[m]; f = np.interp(r.x, lw, y); F.append(f - gaussian_filter1d(f, r.FILT/r.DV))
    return r.measure(np.array(F), r.E, r.v_rel)[0]


if __name__ == "__main__":
    V = np.array(Parallel(n_jobs=5)(delayed(one)(s) for s in range(N))); V -= V.mean(1)[:, None]; o = np.argsort([r.meta[i][0] for i in r.ids]); V = V[:, o]; C = np.cov(V.T); sd = np.sqrt(np.diag(C)); off = (C/np.outer(sd, sd))[~np.eye(len(sd), dtype=bool)]
    import joint_fit as j
    e = pd.read_csv(RES/"rv_third.csv").e.values; assert np.allclose(e, j.ev); D = np.load(RES/"joint.npz"); k = np.random.default_rng(1).choice(len(D["chain"]), 6000, replace=False); X = D["chain"][k]; dv = j.v - j.model(X)[1]; jv = np.exp(2*X[:, j.NAMES.index("ln_jv")])
    lam, Q = np.linalg.eigh(C); s2 = np.maximum(lam, 0) + jv[:, None]; new = -.5*((dv@Q)**2/s2 + np.log(s2)).sum(1); s2 = e**2 + jv[:, None]; w = new + .5*(dv**2/s2 + np.log(s2)).sum(1); w = np.exp(w - w.max()); w /= w.sum()
    out = dict(n=N, formal_median=float(np.median(e)), simulated_median=float(np.median(sd)), ratio_median=float(np.median(sd/e)), corr_mean=float(off.mean()), corr_max=float(np.abs(off).max()), jitter=float(np.median(D["d_jit_v"])), eff=float(1/(w**2).sum()), fit={})
    for q in ("M12", "m3", "a3sini", "beta", "e"):
        z = D["d_" + q][k]; a = w@z; out["fit"][q] = [float(z.mean()), float(z.std()), float(a), float(np.sqrt(w@(z - a)**2))]
    print(json.dumps(out, indent=1)); (RES/"rv_errors.json").write_text(json.dumps(out, indent=1))
