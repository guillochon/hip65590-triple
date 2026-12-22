"""Eclipse times of the pair from the STEREO light curve, one primary and one secondary minimum per pass. Rewrites the timing file only with --write.

1. Period: the smallest scatter of the light curve about its own binned fold, scanned around the Gaia period. Points more than 5 sigma from the
   median fold are dropped.
2. Template: fold in 100 phase bins, smoothed with a 3-bin running mean, with the primary minimum at phase 0.
3. Per pass and eclipse: y = a*template(phase - shift) + c over the eclipse window. The shift is scanned and its minimum refined with a parabola; the
   error is where chi-square rises by 1, scaled to a reduced chi-square of 1 when that is above 1."""
import json
import sys

import numpy as np
import pandas as pd
from common import STEREO

P_GAIA, STEP, NB = 0.4922418540845155, 20/1440, 100      # Gaia DR4 eclipsing-binary period (d), bin of the fold (d), bins per cycle
L = dict(np.load(STEREO/"lc"/"8490.npz"))


def clean():
    """Drop bad frames (more than 10 per cent of all survey stars off by 5 sigma) and points more than 5 sigma from the running median of three points of their pass."""
    o = np.lexsort((L["t"], L["ip"])); y = L["y"][o]; same = np.r_[False, np.diff(L["ip"][o]) == 0]
    prev, nxt = np.where(same, np.r_[y[0], y[:-1]], y), np.where(np.r_[same[1:], False], np.r_[y[1:], y[-1]], y)
    ok = np.ones(len(y), bool); ok[o] = np.abs(y - np.median(np.c_[prev, y, nxt], 1)) <= 5*L["s"][o]
    ok &= ~np.isin(L["sc"].astype(np.int64)*10**9 + np.round(L["t"]*1440).astype(np.int64) % 10**9, np.load(STEREO/"bad_frames.npz")["keys"])
    return [L[k][ok] for k in ("t", "y", "s", "ip", "sc")]


def fold(t, y, w, P, T0=0.):
    k = ((((t - T0)/P) % 1)*NB).astype(int); W = np.bincount(k, w, NB); return k, W, np.bincount(k, w*y, NB)/W


def smooth(m): return (np.roll(m, 1) + m + np.roll(m, -1))/3


def chi2(t, y, w, P): k, W, m = fold(t, y, w, P); return np.sum(w*y*y) - np.sum(W*m*m)


def at(m, ph): x = (ph % 1)*NB - .5; i = np.floor(x).astype(int); f = x - i; return m[i % NB]*(1 - f) + m[(i + 1) % NB]*f


def measure():
    D = clean(); P = P_GAIA; base = np.ptp(D[0])
    for _ in range(2):
        k = ((D[0]/P % 1)*NB).astype(int); med = smooth(pd.Series(D[1]).groupby(k).median().values)
        t, y, s, ip, sc = (d[np.abs(D[1] - med[k]) < 5*D[2]] for d in D); w = 1/s**2; span = .04*P**2/base
        for _ in range(2): q = np.linspace(P - span, P + span, 401); P = q[np.argmin([chi2(t, y, w, x) for x in q])]; span /= 20
    T0 = t.min() - (t.min()/P % 1)*P + (np.argmin(smooth(fold(t, y, w, P)[2])) + .5)/NB*P
    m = smooth(fold(t, y, w, P, T0)[2]); ph = (np.arange(NB) + .5)/NB; js = int(np.argmin(np.where(np.minimum(ph, 1 - ph) > .15, m, np.inf))); lvl = np.median(m); rows = []

    def half(j):
        """Half-width in phase: where the template is back within 20 per cent of the depth from the level outside eclipse."""
        k = 0
        while k < NB//4 and min(lvl - m[(j + k) % NB], lvl - m[(j - k) % NB]) > .2*(lvl - m[j]): k += 1
        return max(k + 2, 3)/NB
    for p in np.unique(ip):
        for kind, c, hw in (("pri", 0., half(0)), ("sec", ph[js], half(js))):
            x = ((t - T0)/P - c + .5) % 1 - .5; g = (ip == p)*(np.abs(x) < 1.5*hw); n_in = int((np.abs(x[g]) < .5*hw).sum()); q = np.sqrt(w[g]); n = g.sum()
            if n_in < 8: continue

            def lsq(d): X = np.c_[at(m, (t[g] - T0)/P - d) - lvl, np.ones(n)]*q[:, None]; b = np.linalg.lstsq(X, y[g]*q, rcond=None)[0]; return X, b, np.sum((y[g]*q - X@b)**2)      # noqa: B023
            d = np.linspace(-.6*hw, .6*hw, 121); chi = np.array([lsq(v)[2] for v in d]); k = int(np.argmin(chi))
            if k in (0, 120): continue
            a, b, _ = np.polyfit(d[k - 1:k + 2], chi[k - 1:k + 2], 2); red = max(chi[k]/(n - 3), 1); X, u, _ = lsq(-b/2/a)
            rows.append(dict(ip=int(p), sc=int(sc[g][0]), kind=kind, t=float(np.median(t[g])), n=int(n), n_in=n_in, oc=float(-b/2/a*P), e=float(np.sqrt(red/a)*P), red_chi2=float(chi[k]/(n - 3)),
                             amp=float(u[0]), e_amp=float(np.sqrt(np.linalg.inv(X.T@X)[0, 0]*red))))
    return P, T0, m, pd.DataFrame(rows)


if __name__ == "__main__":
    P, T0, m, r = measure(); f = STEREO/"timing_all"/"8490.npz"; print(f"P = {P:.10f} d, T0 = {T0:.6f}, {(r.kind == 'pri').sum()} primary and {(r.kind == 'sec').sum()} secondary minima")
    if "--write" in sys.argv: np.savez(f, template=m, timings=r.to_json(orient="records"), meta=json.dumps(dict(P=P, T0=T0)))
    else:
        o = pd.DataFrame(json.loads(str(np.load(f, allow_pickle=True)["timings"]))); assert len(o) == len(r) and (o.kind == r.kind).all()
        print("largest difference from the stored times: %.1e min; from their errors: %.1e min" % (np.abs(o.t + o.oc - r.t - r.oc).max()*1440, np.abs(o.e - r.e).max()*1440))
