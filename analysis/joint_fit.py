"""Joint fit of the outer orbit of HIP 65590 to three data sets, with no prior on any mass.

  timings     STEREO minima: light-travel time of the pair           -> a12 sin i (au)
  velocities  Gaia RVS, narrow-lined third star                      -> a3 sin i (au)
  astrometry  Gaia along-scan transits, with the photocentre moving  -> i, Omega, light fraction beta, parallax
              between the pair and the third star as the pair varies

Masses follow from Kepler's third law: M = (a12 + a3)^3 / P^2, M12/m3 = a3/a12.
beta is the third star's share of the G light at the pair's mean flux.

env: TAG, NSTEP, USE (letters of t,v,a), FLAG (agis|sm), RVFILE, KIND (all|pri), GAIARV (1: pipeline velocities),
     VIM (0: constant photocentre), ORBPLX (1: free
     angular scale of the orbit), ASYM (1: eclipse times that depend on the asymmetry of the pass), STAR3 (1: all scatter of the G flux given to the third star).  Output data/results/joint{TAG}.npz"""
import os
import sys
import time

import emcee
import numpy as np
import pandas as pd
import psutil
from common import C_AU, KMS, P_IN, RES, T0, TREF, gaia_g, gaia_transits, kepler, stereo_timings
from scipy.optimize import minimize

psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
E = os.environ.get
TAG, NSTEP, USE, FLAG = E("TAG", ""), int(E("NSTEP", 40000)), E("USE", "tva"), E("FLAG", "agis")
NAMES = ["c0", "c1", "dsec", "P3", "sqe_cos", "sqe_sin", "phi", "a12si", "a3si", "gamma", "cosi", "Omega", "beta", "plx",
         "ln_st", "ln_jv", "ln_ja"]
ORB = E("ORBPLX") == "1"                    # 1: the orbit has its own angular scale (mas/au), an orbital parallax
if ORB:
    NAMES.append("scale")
ASYM = E("ASYM") == "1"                    # 1: timing offsets proportional to the light-curve asymmetry of the pass, and a random offset common to both minima of a pass
if ASYM:
    NAMES += ["k_pri", "k_sec", "ln_sc"]
ND = len(NAMES)

t, oc, et, sec, _ = stereo_timings()
if E("KIND", "all") == "pri":
    k = sec == 0; t, oc, et, sec = t[k], oc[k], et[k], sec[k]
if ASYM:
    R_ = np.load(RES/"asymmetry.npz")["R"]; gap = np.abs(t[:, None] - R_[None, :, 0]); ipass = gap.argmin(1); assert gap.min(1).max() < 20
    asym = (R_[ipass, 1] - R_[:, 1].mean())/R_[:, 1].std(); PAIR = (ipass[:, None] == np.arange(len(R_))).astype(float)      # asymmetry in units of its scatter
rv = pd.read_csv(RES/E("RVFILE", "rv_third.csv"))
if E("GAIARV") == "1":
    rv = rv[np.isfinite(rv.rv_gaia)]; rv["rv"], rv["e"] = rv.rv_gaia, rv.e_gaia
tv, v, ev = rv.t.values, rv.rv.values, rv.e.values
ga = gaia_transits(FLAG).merge(gaia_g()[["tid", "f"]], on="tid")
# G flux relative to the phase mean, from a Fourier fit; outliers (one bad G transit) take the fitted value
ph = 2*np.pi*(ga.t.values - T0)/P_IN
F = np.column_stack([np.ones(len(ga))] + [f(k*ph) for k in (1, 2, 3, 4) for f in (np.cos, np.sin)])
w = np.ones(len(ga))
for _ in range(20):
    c = np.linalg.lstsq(F*w[:, None], ga.f.values*w, rcond=None)[0]; r = ga.f.values - F@c
    w = 1/np.sqrt(1 + (r/(3*1.4826*np.median(np.abs(r))))**2)
bad = np.abs(r) > 8*1.4826*np.median(np.abs(r))
y = np.where(bad, F@c, ga.f.values)/c[0]
if E("VIM") == "0":
    y = np.ones(len(ga))
if E("STAR3") == "1":                       # give all scatter of the G flux about the phase curve to the third star
    y = y/(1 + np.where(bad, 0, r)/c[0]/.338)
ta, wa, ea, psi, pf = (ga[k].values for k in ("t", "w", "e", "psi", "pf"))
sp, cp, yr = np.sin(psi), np.cos(psi), (ta - ta.mean())/365.25
A = np.column_stack([sp, cp, sp*yr, cp*yr])                 # position and proper motion, solved linearly
tall = np.concatenate([t, tv, ta]); nt, nv = len(t), len(tv)


def model(p, tt=None):
    """p: (n, 17). Returns timing (d), velocity (km/s), along-scan orbit + parallax (mas) and extras, each (n, ndata)."""
    q = {n: p[:, i:i+1] for i, n in enumerate(NAMES)}
    ecc = q["sqe_cos"]**2 + q["sqe_sin"]**2; om = np.arctan2(q["sqe_sin"], q["sqe_cos"])   # periastron of the pair
    ea_ = kepler(2*np.pi*((tall - TREF)/q["P3"] - q["phi"]), ecc)
    r = 1 - ecc*np.cos(ea_)
    nu = 2*np.arctan2(np.sqrt(1 + ecc)*np.sin(ea_/2), np.sqrt(1 - ecc)*np.cos(ea_/2))
    u = nu + om; T, V, S = slice(0, nt), slice(nt, nt + nv), slice(nt + nv, None)
    z = r*np.sin(u)
    dt = q["c0"] + q["c1"]*(t - T0)/365.25 + q["dsec"]*sec + q["a12si"]/C_AU*z[:, T]
    if ASYM: dt = dt + np.where(sec == 1, q["k_sec"], q["k_pri"])*asym/1440
    f = 1/np.sqrt(1 - ecc**2)
    vel = q["gamma"] - q["a3si"]*2*np.pi/q["P3"]*f*KMS*(np.cos(u[:, V]) + ecc*np.cos(om))
    si = np.sqrt(1 - q["cosi"]**2); a = (q["a12si"] + q["a3si"])/si; frac = q["a12si"]/(q["a12si"] + q["a3si"])  # m3/M
    # sky position of the pair's side of the relative orbit; the third star is opposite
    X = r[:, S]*(np.cos(q["Omega"])*np.cos(u[:, S]) - np.sin(q["Omega"])*np.sin(u[:, S])*q["cosi"])   # north
    Y = r[:, S]*(np.sin(q["Omega"])*np.cos(u[:, S]) + np.cos(q["Omega"])*np.sin(u[:, S])*q["cosi"])   # east
    k = (frac - q["beta"]/y)*a*(q["scale"] if ORB else q["plx"])                                                          # photocentre, mas
    return dt, vel, k*(Y*sp + X*cp) + q["plx"]*pf, q, ecc, om, a, frac


def parts(p):
    dt, vel, al, q, ecc, *_ = model(p)
    s2 = (et*np.exp(q["ln_st"]))**2; lt = -0.5*(((oc - dt)**2/s2) + np.log(2*np.pi*s2)).sum(1)
    if ASYM:                                                                    # covariance s2 + sc^2 within a pass, by the Woodbury identity
        vc = np.exp(2*q["ln_sc"])/1440**2; h = (1/s2)@PAIR; g = ((oc - dt)/s2)@PAIR; lt = lt + .5*(vc*g**2/(1 + vc*h) - np.log(1 + vc*h)).sum(1)
    s2 = ev**2 + np.exp(2*q["ln_jv"]); lv = -0.5*(((v - vel)**2/s2) + np.log(2*np.pi*s2)).sum(1)
    s2 = ea**2 + np.exp(2*q["ln_ja"]); wt = 1/s2; d = wa - al
    N = np.einsum("nk,ki,kj->nij", wt, A, A); b = np.einsum("nk,ki->ni", wt*d, A)
    x = np.linalg.solve(N, b[..., None])[..., 0]; res = d - x@A.T
    la = -0.5*(res**2*wt + np.log(2*np.pi*s2)).sum(1) - 0.5*np.linalg.slogdet(N)[1]     # marginalised over x
    return lt, lv, la, res, x


LO = np.array([-.1, -.01, -.1, 1100, -1, -1, -1, .2, .2, -60, -.99, -2, 0, 3, -4, -5, -6])
HI = np.array([.1, .01, .1, 1400, 1, 1, 1, 4, 6, 30, .99, 9, .95, 7, 3, 2.5, 1])

if ORB:
    LO, HI = np.r_[LO, 2.], np.r_[HI, 9.]


if ASYM:
    LO, HI = np.r_[LO, -10., -10., -5.], np.r_[HI, 10., 10., 2.]


def lnp(p):
    p = np.atleast_2d(p); out = np.full(len(p), -np.inf)
    ok = ((p > LO) & (p < HI)).all(1) & (p[:, 4]**2 + p[:, 5]**2 < .97)
    if ok.any():
        lt, lv, la, *_ = parts(p[ok]); out[ok] = lt*("t" in USE) + lv*("v" in USE) + la*("a" in USE)
    return np.where(np.isfinite(out), out, -np.inf)


def main():
    rng = np.random.default_rng(1); best = (-np.inf, None); tic = time.time()
    phase0 = np.mod(.41 + (stereo_timings()[0].mean() - TREF)/1240.8, 1)
    for k in range(24):
        w0 = np.radians(257) if k % 4 < 3 else rng.uniform(0, 2*np.pi); e0 = rng.uniform(.4, .8)
        x0 = np.array([0, 0, 0, 1240, np.sqrt(e0)*np.cos(w0), np.sqrt(e0)*np.sin(w0), phase0, 1.1, 1.7, -15,
                       np.cos(np.radians(127))*(1 if k % 2 else .8), rng.uniform(0, 2*np.pi), .35, 4.77, -.9, 0, -2.5])
        sc = np.array([.002, .0005, .005, 10, .05, .05, .02, .1, .2, 1, .1, .4, .05, .05, .2, .3, .4])
        if ORB:
            x0, sc = np.r_[x0, 4.8], np.r_[sc, .2]
        if ASYM:
            x0, sc = np.r_[x0, 0., 0., -1.], np.r_[sc, .5, .5, .5]
        f = lambda u: (lambda q: 1e12 if not np.isfinite(q) else -q)(lnp(x0 + u*sc)[0])      # noqa: B023,E731
        s = minimize(f, np.zeros(ND), method="Powell", options=dict(maxiter=12, xtol=1e-3, ftol=1e-5))
        if -s.fun > best[0]:
            best = (-s.fun, x0 + s.x*sc)
    print("best start %.2f (%.0f s)" % (best[0], time.time() - tic), dict(zip(NAMES, best[1].round(4), strict=True)), flush=True)
    nw = 4*ND; p0 = best[1] + sc*.05*rng.normal(size=(nw, ND))
    S = emcee.EnsembleSampler(nw, ND, lnp, vectorize=True, moves=[(emcee.moves.DEMove(), .7), (emcee.moves.DESnookerMove(), .1), (emcee.moves.StretchMove(), .2)])
    np.random.seed(1); S.run_mcmc(p0, NSTEP); tau = S.get_autocorr_time(quiet=True)
    c = S.get_chain(discard=NSTEP//4, thin=20, flat=True); L = S.get_log_prob(discard=NSTEP//4, thin=20, flat=True)
    lt, lv, la, res, x = parts(c[[L.argmax()]]); m = model(c[[L.argmax()]])
    ecc, om, a, frac = (np.concatenate([model(c[i:i+4000])[j] for i in range(0, len(c), 4000)])[:, 0] for j in (4, 5, 6, 7))
    q = dict(zip(NAMES, c.T, strict=True)); M = a**3/(q["P3"]/365.25)**2
    D = dict(P3=q["P3"], e=ecc, omega_deg=np.degrees(om) % 360, a12sini=q["a12si"], K12_min=q["a12si"]/C_AU*1440, a3sini=q["a3si"],
             K3=q["a3si"]*2*np.pi/q["P3"]/np.sqrt(1 - ecc**2)*KMS, K12_kms=q["a12si"]*2*np.pi/q["P3"]/np.sqrt(1 - ecc**2)*KMS, gamma=q["gamma"],
             inc=np.degrees(np.arccos(q["cosi"])), Omega=np.degrees(q["Omega"]) % 360, a_au=a, M=M, M12=M*(1 - frac), m3=M*frac, q_out=frac/(1 - frac),
             beta=q["beta"], plx=q["plx"], a_mas=a*q["plx"], peri_au=a*(1 - ecc), tperi=TREF + q["phi"]*q["P3"], jit_v=np.exp(q["ln_jv"]), jit_a=np.exp(q["ln_ja"]), s_t=np.exp(q["ln_st"]),
             dsec_min=q["dsec"]*1440, dP=q["c1"]*P_IN/365.25*86400)
    if ORB:
        D["scale"] = q["scale"]; D["scale_minus_plx"] = q["scale"] - q["plx"]
    print("max lnL %.2f  (t %.1f, v %.1f, a %.1f); steps %d, tau max %.0f; acceptance %.2f; %.0f s" % (L.max(), lt[0], lv[0], la[0], NSTEP, tau.max(), S.acceptance_fraction.mean(), time.time() - tic))
    print("chi2: v %.1f/%d  a %.1f/%d; bad G transits %d" % ((((v - m[1][0])/ev)**2).sum(), nv, ((res[0]/ea)**2).sum(), len(ea), bad.sum()))
    for n, z in D.items():
        l, h, u = np.percentile(z, [16, 50, 84]); print("%-10s %12.4f +%.4f -%.4f" % (n, h, u - h, h - l))
    np.savez_compressed(RES/f"joint{TAG}.npz", chain=c[::max(1, len(c)//40000)], lnp=L[::max(1, len(c)//40000)], names=NAMES, best=c[L.argmax()], tau=tau,
                        **{"d_" + k: z[::max(1, len(c)//40000)] for k, z in D.items()})


if __name__ == "__main__":
    sys.exit(main())
