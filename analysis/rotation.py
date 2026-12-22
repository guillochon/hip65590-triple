"""Upper limit on v sin i of the third star. Lines broadened by known rotation and by the instrument are put into the data in place of the fitted ones
and carried through the disentangling and the line fit of abundances.py. The width that comes back, against the measured width and its error, gives the
limit. The instrumental width is varied by 5 per cent. -> data/results/rotation.json"""
import json

import abundances as ab
import numpy as np
import psutil
import synth_lte as sy
import triple_spec as T
from common import RES
from joblib import Parallel, delayed
from scipy.ndimage import convolve1d
from scipy.stats import norm

V, LSF = np.array([0., 5., 10., 15., 20., 25.]), ab.CK/11500; A = json.loads((RES/"abundances.json").read_text()); d = T.d; BASE = np.where(T.PRI > .07)[0]
AB = {"all": A["Fe"][0] + np.mean(ab.FE), 14: A["Si"][0], 16: A["S"][0], 7: A["N"][0]}; AB[20] = AB["all"]; VEL = A["velocity"][0]


def rotate(y, v, eps=.6):
    """Rotational profile with linear limb darkening eps on the 2 km/s grid; 0.1 km/s steps inside each pixel keep it exact for small v."""
    if v == 0: return y
    f = np.arange(-300, 301)*.1; k = np.where(np.abs(f) < v, 2*(1 - eps)*np.sqrt(np.maximum(1 - (f/v)**2, 0)) + .5*np.pi*eps*np.maximum(1 - (f/v)**2, 0), 0); u = np.arange(len(y))*2.; g = np.interp(np.arange(0, u[-1], .1), u, y)
    return np.interp(u, np.arange(0, u[-1], .1), convolve1d(g, k/k.sum(), mode="nearest"))


def one(v, scale):
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); base = (7600, 4.2, 3.); atm = sy.atmosphere(*base[:2]); op = sy.opacity(ab.X, atm, 3.); L = T.shares(); on = lambda y: np.interp(ab.x*(1 - VEL/ab.CK), ab.X, y)  # noqa: E731
    dl = on(rotate(sy.emerge(ab.X, atm, op, AB, LSF*scale), v)) - on(sy.emerge(ab.X, atm, op, AB, A["fwhm"][0])); F = d.F.copy()
    for j in BASE: F[j] = F[j] + L[2, j]*(d.smat(-d.a3*d.orb[j])@dl)
    s = T.Fit(BASE, F=F).spectra(*json.loads((RES/"triple_spec_data.json").read_text())["base"][:3])[0][2]; return float(ab.fit(*base, s).x[5])


if __name__ == "__main__":
    W = np.array(Parallel(n_jobs=6)(delayed(one)(v, s) for s in (1., .95, 1.05) for v in V)).reshape(3, -1); m, sg = A["fwhm"][0], float(np.hypot(*A["fwhm"][1:])); g = np.linspace(0, 25, 2501); out = dict(vsini=V.tolist(), lsf=LSF, measured=[m, sg], recovered=W.tolist(), limit95={})
    for s, w in zip(("nominal", "lsf_minus5", "lsf_plus5"), W, strict=True):
        p = norm.pdf(m, np.interp(g, V, w), sg); c = np.cumsum(p)/p.sum(); out["limit95"][s] = float(g[np.searchsorted(c, .95)])      # flat prior in v sin i
    print(json.dumps(out)); (RES/"rotation.json").write_text(json.dumps(out, indent=1))
