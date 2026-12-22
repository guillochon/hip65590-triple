"""Measure K1, K2 and a12 sin i with triple_spec.Fit, and calibrate them with spectra synthesized from the contact model.

  python analysis/triple_spec_run.py data   fits to the Gaia spectra: base, cuts, light share, smoothness, jackknife over epochs
  python analysis/triple_spec_run.py sim    simulated spectra: every surface element of the Roche model emits the same narrow spectrum at its own
                                            velocity, so the profiles carry the tidal shape, spot, reflection and eclipses
  python analysis/triple_spec_run.py spectra   the three spectra of the base fit, for the figure
  python analysis/triple_spec_run.py scan   objective against the smaller star's velocity: data, and simulations with and without its lines
  python analysis/triple_spec_run.py mass   bias-corrected velocities, mass of each star of the pair
-> data/results/triple_spec_{data,sim,scan,mass}.json"""
import json
import sys

import numba as nb
import numpy as np
import psutil
import triple_spec as T
from common import RES
from joblib import Parallel, delayed
from roche_lc import hidden, lagrange, planck, surface

d, n = T.d, T.n; BASE = np.where(T.PRI > .07)[0]
par = lambda jobs: Parallel(n_jobs=8)(jobs)                                               # noqa: E731


def run(use=BASE, x0=(53., 280., 1.2), fixa=None, F=None, W=None, **k):
    x, c, cov = T.Fit(use, F=F, W=W, **k).best(x0, fixa); return [*x, *np.sqrt(np.diag(cov)), c]


@nb.njit(cache=True)
def profiles(phase, q, inc, f, T1, T2, g2, l3u, lam, sl, sr, stf, nth, vtot, nv, dv):
    """Flux against line-of-sight velocity of each star (km/s bins centered on 0), for a true total orbital velocity vtot (sin i included)."""
    xl, o1, o2 = lagrange(q); om = o1 + f*(o2 - o1); S = (surface(q, om, 1, xl, nth), surface(q, om, 2, xl, nth)); out = np.zeros((len(phase), 2, 2*nv + 1)); fl = []; ex = np.empty((2, 2)); Ls = np.empty(2)
    for s in range(2):
        e = S[s]; r = np.sqrt((e[:, 0] - s)**2 + e[:, 1]**2 + e[:, 2]**2); ex[s, 0] = r.min()*.995; ex[s, 1] = r.max()
        gm = (e[:, 7]*e[:, 6]).sum()/e[:, 6].sum(); t = (T1, T2)[s]*(e[:, 7]/gm)**(.25, g2)[s]; Ls[s] = (t**4*e[:, 6]).sum()/np.pi; fl.append(t)
    A = (1., .5 if g2 < .15 else 1.)
    for s in range(2):
        e = S[s]
        for k in range(len(e)):
            ox = (1. - s) - e[k, 0]; d2 = ox*ox + e[k, 1]**2 + e[k, 2]**2; mu = (ox*e[k, 3] - e[k, 1]*e[k, 4] - e[k, 2]*e[k, 5])/np.sqrt(d2)
            if mu > 0: fl[s][k] = (fl[s][k]**4 + A[s]*Ls[1 - s]*mu/(4*d2))**.25
            if s == 0:
                r = np.sqrt(e[k, 0]**2 + e[k, 1]**2 + e[k, 2]**2); c = (e[k, 0]*np.cos(sl) + e[k, 1]*np.sin(sl))/r
                fl[s][k] *= 1 + (stf - 1)/(1 + np.exp((np.arccos(min(1., max(-1., c))) - sr)/.05))
    for j in range(len(phase)):
        a = 2*np.pi*phase[j]; sx, sy, sz = np.sin(inc)*np.cos(a), -np.sin(inc)*np.sin(a), np.cos(inc)
        for s in range(2):
            e = S[s]; u = (.40, .45)[s]
            for k in range(len(e)):
                mu = e[k, 3]*sx + e[k, 4]*sy + e[k, 5]*sz
                if mu <= 0 or hidden(e[k, 0], e[k, 1], e[k, 2], sx, sy, sz, q, om, 2 - s, ex[1 - s, 0], ex[1 - s, 1]): continue
                v = vtot*((e[k, 0] - q/(1 + q))*np.sin(a) + e[k, 1]*np.cos(a))/dv + nv; i = int(np.floor(v)); w = mu*e[k, 6]*planck(fl[s][k], lam)*(1 - u*(1 - mu))/(1 - u/3)
                if 0 <= i < 2*nv: out[j, s, i] += w*(1 - v + i); out[j, s, i + 1] += w*(v - i)
    return out


def synth(vtot, a12, depth=1., lines2=True):
    """Noise-free spectra on the data grid. Returns them and the true K1, K2."""
    p = dict(zip(T.lc.NAMES, T.p, strict=True)); q = p["q"]; nv = 60
    P = profiles(d.phase, q, np.arccos(p["cosi"]), p["f1"], T.lc.T1, p["T2"], p["g2"], 0., .86, p["slon"], p["srad"], p["stf"], 40, vtot, nv, d.DV)
    P /= P.sum((1, 2)).mean(); sp, _ = T.Fit(BASE).spectra(53., 280., d.a12); nar = sp[2]; lev = np.percentile(nar, 97); pad = np.pad(lev + depth*(nar - lev), nv, mode="edge")
    out = []
    for j in range(len(d.t)):
        pair = np.convolve(pad, P[j].sum(0), "valid") if lines2 else np.convolve(pad, P[j, 0], "valid") + lev*P[j, 1].sum(); out.append((1 - d.beta)*d.smat(a12*d.orb[j])@pair + d.beta*(d.smat(-d.a3*d.orb[j])@nar)); out[-1] /= (1 - d.beta)*P[j].sum() + d.beta
    return np.array(out), vtot*q/(1 + q), vtot/(1 + q)


if __name__ == "__main__":
    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS); mode = sys.argv[1]; out = {}
    if mode == "data":
        lam = np.exp(d.x)*1e0; ca = np.ones(n, bool)
        for c in (850.036, 854.444, 866.452): ca &= np.abs(lam/c - 1)*d.CK > 100
        jobs = dict(base={}, fix_a12=dict(fixa=d.a12), eclipse_free=dict(use=np.where(d.dist > .07)[0]), all_epochs=dict(use=np.arange(len(d.t))), light_x07=dict(scale=.7), light_x13=dict(scale=1.3), smoother=dict(lam=(1e4, 1e5)), rougher=dict(lam=(1e4, 1e3)),
                    primary_smoother=dict(lam=(1e5, 1e4)), no_ca_cores=dict(W=d.W*ca), blue_half=dict(W=d.W*(lam < 858)), red_half=dict(W=d.W*(lam >= 858)), continuum2=dict(npoly=2), continuum5=dict(npoly=5), K1_third=dict(a3=d.a3*1.03))
        jk = {f"jk{j}": dict(use=BASE[BASE != j]) for j in BASE}; jobs.update(jk); R = par(delayed(run)(**v) for v in jobs.values()); out = dict(zip(jobs, R, strict=True))
        for k, v in out.items():
            if not k.startswith("jk"): print("%-18s" % k, np.round(v, 2))
        J = np.array([out[k][:3] for k in jk]); m = len(J); C = (m - 1)/m*(J - J.mean(0)).T@(J - J.mean(0)); out["jack_cov"] = C.tolist(); print("jackknife errors", np.sqrt(np.diag(C)).round(2), "K1+K2", np.sqrt(C[0, 0] + C[1, 1] + 2*C[0, 1]).round(2))
    elif mode == "spectra":
        x = json.loads((RES/"triple_spec_data.json").read_text())["base"][:3]; y = run(); print("refit", np.round(y[:3], 3), "stored", np.round(x, 3)); s, _ = T.Fit(BASE).spectra(*x)
        np.savez(RES/"triple_spec_spectra.npz", x=np.exp(d.x), star1=s[0], star2=s[1], star3=s[2]); sys.exit()
    elif mode == "scan":
        rng = np.random.default_rng(5); K = np.arange(-600, 601, 40.); noise = lambda F: F + rng.normal(size=F.shape)*np.where(d.W > 0, np.sqrt(.533/np.maximum(d.W, 1e-9)), 0)   # noqa: E731
        A, B = synth(355., 1.182)[0], synth(355., 1.182, lines2=False)[0]; S = [d.F] + [noise(A) for _ in range(8)] + [noise(B) for _ in range(16)]

        def one(F):
            f = T.Fit(BASE, F=F); return [f.solve(60., k, 1.182) for k in K]
        C = np.array(par(delayed(one)(F) for F in S)); drop = np.median(C, 1) - C.min(1); out = dict(K=K.tolist(), C=C.tolist())
        print("best K2", K[C.argmin(1)]); print("depth of the minimum below the median: data %.0f, with lines %s, without %s" % (drop[0], drop[1:9].round(0), drop[9:].round(0)))
    elif mode == "mass":
        D, S = (json.loads((RES/f"triple_spec_{m}.json").read_text()) for m in ("data", "sim")); key, R = np.array(S["key"]), np.array(S["R"])
        bias = lambda dep: (R[:, :3] - np.c_[key[:, 3:5], np.full(len(R), 1.182)])[(key[:, 2] > 0) & (key[:, 1] == dep)].mean(0)   # noqa: E731
        b, e = bias(1.), bias(1.) - bias(.6); x = np.array(D["base"][:3]) - b; C = np.array(D["jack_cov"]) + np.outer(e, e)      # the change of bias with line depth is one correlated error
        rng = np.random.default_rng(1); z = rng.multivariate_normal(x, C, 200000); z = z[(z[:, 0] > 0) & (z[:, 1] > 0)]; dv = json.loads((RES/"derived.json").read_text()); si = np.sin(np.radians(dv["i_in"][0]))
        k = 1.0361e-7*T.lc.P_IN*(z[:, 0] + z[:, 1])**2/si**3; q = dict(K1=z[:, 0], K2=z[:, 1], a12sini=z[:, 2], Vtot=z[:, 0] + z[:, 1], q=z[:, 0]/z[:, 1], M1=k*z[:, 1], M2=k*z[:, 0], M12=k*(z[:, 0] + z[:, 1])); out = dict(bias=b.tolist())
        # the light-curve mass ratio with the velocity sum
        ql = rng.normal(dv["q"][0], np.mean(dv["q"][1:]), len(z)); q["M1_qlc"] = q["M12"]/(1 + ql); q["M2_qlc"] = q["M12"]*ql/(1 + ql)
        for nm, v in q.items():
            l, h, u = np.percentile(v, [16, 50, 84]); out[nm] = [h, u - h, h - l]; print("%-8s %.3f +%.3f -%.3f" % (nm, h, u - h, h - l))
    else:
        ns = 6; rng = np.random.default_rng(3); jobs, key = [], []
        for vt in (320., 355., 390.):
            for dep in (1., .6):
                if dep != 1 and vt != 355: continue
                F, k1, k2 = synth(vt, 1.182, dep); print(vt, "true K1 %.1f K2 %.1f" % (k1, k2))
                for s in range(ns + 1):
                    jobs.append(delayed(run)(F=F + (s > 0)*rng.normal(size=F.shape)*np.where(d.W > 0, np.sqrt(.533/np.maximum(d.W, 1e-9)), 0))); key.append((vt, dep, s, k1, k2))
        R = np.array(par(jobs)); key = np.array(key)
        for vt, dep in ((320, 1), (355, 1), (390, 1), (355, .6)):
            m = (key[:, 0] == vt) & (key[:, 1] == dep); r = R[m]; tr = key[m][0]; print(vt, dep, "true", tr[3:].round(1), "noiseless", r[0, :3].round(2), "noisy mean", r[1:, :3].mean(0).round(2), "sd", r[1:, :3].std(0, ddof=1).round(2))
        out = dict(key=key.tolist(), R=R.tolist())
    (RES/f"triple_spec_{mode}.json").write_text(json.dumps(out))
