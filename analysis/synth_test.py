"""Test of synth_lte.py on two late A stars: published equivalent widths of Fossati et al. (2011) turned into abundances with our atmospheres,
against the abundances of that paper. The table is read from research/2011MNRAS.417..495F. -> data/results/synth_test.json"""
import json
import re

import numpy as np
import synth_lte as sy
from common import RES, ROOT
from joblib import Parallel, delayed
from scipy.special import wofz

L = (ROOT/"research/2011MNRAS.417..495F/fulltext.tex").read_text(encoding="utf-8").splitlines(); i0 = max(i for i, s in enumerate(L) if s.startswith("Ca\\,{\\sc i} &")); Z = dict(Ca=20, Fe=26, Si=14, S=16, Ti=22, Cr=24, Ni=28, Mg=12)
ST = dict(HD37594=(7150, 4.2, 2.6, 0), HD32115=(7250, 4.2, 2.5, 2)); tab, cur = [], None
for s in L[i0:]:
    if m := re.match(r"\s*([A-Z][a-z]?)\\,\{\\sc (i+)\}", s): cur = (Z.get(m[1]), len(m[2]) - 1); continue
    c = [q.strip() for q in s.replace("\\\\", "").split("&")]
    if cur and cur[0] and len(c) >= 7 and re.match(r"^\d{4}\.\d+$", c[0]): tab.append((cur, float(c[0]), float(c[1]), float(re.match(r"-?[\d.]+", c[2])[0]), c[3:7]))
print(len(tab), "lines", min(t[1] for t in tab), max(t[1] for t in tab)); out = {}


def curve(atm, z, ion, lam, ex, gf, vt, ab):
    """Equivalent widths (mA) for abundances ab, log N/N_tot."""
    tau, T, P, Pe, k0 = atm; kc = np.array([sy.cont(t, p, lam) for t, p in zip(T, Pe, strict=True)]); tl = np.r_[tau[0]*kc[0]/k0[0], tau[0]*kc[0]/k0[0] + np.cumsum(.5*(kc[1:]/k0[1:] + kc[:-1]/k0[:-1])*np.diff(tau))]
    r1, r2 = (sy.saha(T, sy.CHI[z][j], [sy.U[z][1]/sy.U[z][0], 1.][j], Pe) for j in (0, 1)); fr = [np.ones_like(T), r1][ion]/(1 + r1*(1 + r2)); l0 = lam*1e-8; dn = np.sqrt(2*sy.K*T/(sy.A[z]*1.6605e-24) + (vt*1e5)**2)/l0
    s = 10**(gf + .0357)*10**(-5040/T*ex)*fr/sy.U[z][ion]*.02654*(1 - np.exp(-1.43878/l0/T)); nH = (P - Pe)/sy.K/T/1.085; gam = 2e8 + 10**-7.6*nH*(T/1e4)**.3; d = np.linspace(-.6, .6, 401); nu = d*1e-8/l0**2*sy.C                 # .0357: N_tot to N_H
    phi = wofz(nu[None]/dn[:, None] + 1j*(gam/4/np.pi/dn)[:, None]).real; B = 1/(np.exp(1.43878/l0/T) - 1); R = (s/dn/1.7725/kc)[:, None]*phi

    def fl(f):
        t = np.concatenate([(1 + f[:1])*tl[0], (1 + f[:1])*tl[0] + np.cumsum(.5*(2 + f[1:] + f[:-1])*np.diff(tl)[:, None], 0)]); F = 0.
        for m, w in ((.1127, 5/18), (.5, 8/18), (.8873, 5/18)): e = np.exp(-t/m); F = F + w*m*((.5*(B[1:] + B[:-1]))[:, None]*(e[:-1] - e[1:])).sum(0) + w*m*(B[0]*(1 - e[0]) + B[-1]*e[-1])
        return F
    return np.array([np.trapezoid(1 - fl(R*10**a)/fl(np.zeros((len(T), 1))), d)*1e3 for a in ab])


def offsets(n, opr):
    """Ours minus published abundance of every usable line, by element and ion."""
    T, g, vt, c = ST[n]; atm = sy.atmosphere(T, g, opr=opr); D = {}
    for (z, ion), lam, ex, gf, v in tab:
        w = re.findall(r"[\d.]+", v[c]); a = re.findall(r"-[\d.]+", v[c + 1])
        if not w or not a or not 5 < float(w[0]) < 110: continue
        g_ = float(a[0]) + np.array([-.8, -.5, -.25, 0, .25, .5, .8]); D.setdefault((z, ion), []).append((np.interp(float(w[0]), curve(atm, z, ion, lam, ex, gf, vt, g_), g_) - float(a[0]), float(a[0])))
    return {k: np.array(q) for k, q in sorted(D.items())}


if __name__ == "__main__":
    R = [1., 1.5, 2.]; J = Parallel(n_jobs=6)(delayed(offsets)(n, r) for r in R for n in ST); nm = {z: e for e, z in Z.items()}
    for i, r in enumerate(R):
        o = {(n, k): q for n, D in zip(ST, J[2*i:2*i + 2], strict=True) for k, q in D.items()}; m = {k: q[:, 0].mean() for k, q in o.items()}; out[r] = {f"{n} {nm[z]} {'I'*(j + 1)}": [float(q[:, 0].mean()), float(q[:, 0].std()), len(q), float(q[:, 1].mean())] for (n, (z, j)), q in o.items()}
        print("opr %.1f  rms of the species %.3f  " % (r, np.sqrt(np.mean(np.square(list(m.values()))))) + " ".join("%s%s %+.2f" % (nm[z], "I"*(j + 1), np.mean([m[n, (z, j)] for n in ST])) for z, j in J[0]))
    (RES/"synth_test.json").write_text(json.dumps(out, indent=1))
