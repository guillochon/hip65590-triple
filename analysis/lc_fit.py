"""Fit the TESS light curve of the inner pair with the Roche model of roche_lc.py.
env: SECTOR (91|46), MODE (contact|free|semi1|semi2), SPOT (1|2: star carrying the spot, 0 none), NSTEP, SEED, TAG
-> data/results/lc_{MODE}_s{SECTOR}_sp{SPOT}{TAG}.npz"""
import os
import time
from multiprocessing.pool import ThreadPool

import emcee
import numpy as np
import psutil
from common import P_IN, RES, T0, tess
from roche_lc import light
from scipy.optimize import differential_evolution, minimize

psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
E = os.environ.get
SEC, MODE, SPOT, NSTEP, SEED = int(E("SECTOR", 91)), E("MODE", "contact"), int(E("SPOT", 1)), int(E("NSTEP", 1500)), int(E("SEED", 1))
T1, U1, U2, SLAT = float(E("T1", 8000)), float(E("U1", .40)), float(E("U2", .45)), np.radians(float(E("SLAT", 0)))       # K; limb darkening; spot latitude
LAM, SIG = .787, .0015            # TESS band, um; model error per bin (finite mesh, simple atmosphere)
t, f = tess()[SEC]
for _ in range(3):                            # slow drifts: divide by a per-orbit quadratic after removing the phase curve
    ph = ((t - T0)/P_IN) % 1; b = np.floor(ph*100).astype(int); med = np.array([np.median(f[b == k]) for k in range(100)])
    r = f/np.interp(ph, (np.arange(-1, 101) + .5)/100, np.r_[med[-1], med, med[0]]); gap = np.cumsum(np.r_[0, np.diff(t) > .8])
    for g in np.unique(gap):
        m = gap == g
        if m.sum() > 50: x = t[m] - t[m].mean(); f[m] /= np.polyval(np.polyfit(x, r[m], 2), x)
NB = 80; b = np.floor(ph*NB).astype(int); xb = (np.arange(NB) + .5)/NB
yb = np.array([np.median(f[b == k]) for k in range(NB)]); sb = np.array([1.25*np.std(f[b == k])/np.sqrt((b == k).sum()) for k in range(NB)]); yb /= yb.mean()
NAMES = ["q", "cosi", "f1", "f2", "T2", "l3", "ph0", "slon", "srad", "stf", "g2"]
LO = np.array([.05, 0., -1.5 if MODE != "contact" else .0, -3., 4000, .0, .0, 0., .1, .8, .08]); HI = np.array([.9, .6, 1. if MODE == "contact" else 0., 0., 9500, .8, .05, 2*np.pi, 1.2, 1.25, .25])
if MODE == "semi1": LO[2], HI[2] = -1e-6, 0.
if MODE == "semi2": LO[3], HI[3] = -1e-6, 0.
if MODE == "contact": LO[3], HI[3] = 0., 1.


def curve(p, x, nth=30, split=False):
    q, ci, f1, f2, T2, l3, ph0, sl, sr, st, g2 = p; f2 = f1 if MODE == "contact" else f2
    F, rad = light(x - ph0, q, np.arccos(ci), f1, f2, T1, T2, .25, g2, 1., .5 if g2 < .15 else 1., U1, U2, LAM, SPOT, sl, SLAT, sr, st, nth)
    s = F.sum(1); m = s.mean(); y = (1 - l3)*s/m + l3
    return (y, F/m, rad) if split else y


L3P = [float(v) for v in E("L3P", "").split(",")] if E("L3P") else None      # optional Gaussian on the third light


def lnp(p):
    if np.any(p < LO) or np.any(p > HI): return -np.inf
    m = curve(p, xb); a = (yb*m).sum()/(m*m).sum(); return -.5*(((yb - a*m)**2/(sb**2 + SIG**2)).sum() + (((p[5] - L3P[0])/L3P[1])**2 if L3P else 0))


if __name__ == "__main__":
    tic = time.time(); rng = np.random.default_rng(SEED)
    s = None if E("DE") == "0" else differential_evolution(lambda p: -max(lnp(p), -1e9), list(zip(LO, HI, strict=True)), popsize=8, maxiter=int(E("DE", 60)), seed=SEED, polish=False, tol=1e-6)
    # polish from the DE optimum and from hand-placed low-q, high-inclination starts
    starts = ([] if s is None else [s.x]) + [np.array([q, .1, f1, f2, 6000, l3, .017, sl, .6, st, .2]) for q, l3 in ((.18, .35), (.12, .25)) for f1, f2 in ((.4 if MODE == "contact" else -.05, -.05),) for sl, st in ((4.5, 1.08), (1.6, .93))]
    if E("START"): starts = [np.load(RES/E("START"))["best"]] + ([] if E("DE") == "0" else starts)      # an earlier solution
    best = None
    for x in starts:
        u = np.clip((x - LO)/(HI - LO), .001, .999); r = minimize(lambda u: -max(lnp(LO + (HI - LO)*u), -1e9), u, method="Powell", bounds=[(0, 1)]*11, options=dict(maxiter=6, xtol=1e-3, ftol=1e-4))
        best = r if best is None or r.fun < best.fun else best
    s = best; b0 = LO + (HI - LO)*s.x
    print(MODE, SEC, "spot", SPOT, "chi2 %.1f / %d bins, rms %.5f (%.0f s)" % (2*s.fun, NB, np.std(yb - curve(b0, xb)), time.time() - tic), dict(zip(NAMES, b0.round(3).tolist(), strict=True)), flush=True)
    out = dict(best=b0, names=NAMES, chi2=2*s.fun, xb=xb, yb=yb, sb=sb, model=curve(b0, xb))
    if NSTEP > 0:
        p0 = np.clip(b0 + .01*(HI - LO)*rng.normal(size=(32, 11)), LO + 1e-9, HI - 1e-9); np.random.seed(SEED)
        S = emcee.EnsembleSampler(32, 11, lnp, pool=ThreadPool(int(E("THREADS", 1))), moves=[(emcee.moves.DEMove(), .7), (emcee.moves.StretchMove(), .3)]); S.run_mcmc(p0, NSTEP)
        c = S.get_chain(discard=NSTEP//3, thin=5, flat=True); L = S.get_log_prob(discard=NSTEP//3, thin=5, flat=True)
        rr = np.array([curve(p, xb[:2], 16, True)[2] for p in c[::max(1, len(c)//300)]]); out.update(chain=c, lnp=L, radii=rr, best=c[L.argmax()], chi2=-2*L.max(), model=curve(c[L.argmax()], xb))
        print("tau max %.0f, chi2 %.1f, radii %s %s, %.0f s" % (S.get_autocorr_time(quiet=True).max(), -2*L.max(), rr.mean(0).round(3), rr.std(0).round(3), time.time() - tic))
        for n, z in zip(NAMES, c.T, strict=True): print("%-5s %.4f +- %.4f" % (n, z.mean(), z.std()))
    np.savez(RES/f"lc_{MODE}_s{SEC}_sp{SPOT}{E('TAG', '')}.npz", **out)
