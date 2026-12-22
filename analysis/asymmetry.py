"""Does the asymmetry of the light curve change with time, and could it mimic the timing signal?

For each STEREO pass: the difference of the two maxima (O'Connell effect) and the slope across primary eclipse, from a
least-squares fit of the pass to the mean phase curve plus sin(phi) and sin(2 phi) terms. sin(2 phi) is what a pure time
shift of the two eclipses would leave, so the shape is tracked with sin(phi).  -> data/results/asymmetry.npz"""
import numpy as np
from common import P_IN, RES, STEREO, T0, stereo_timings
from scipy.stats import spearmanr
L = np.load(STEREO/"lc"/"8490.npz"); t, oc, e, sec, sc = stereo_timings(); D = np.load(RES/"joint.npz")
import joint_fit as j
mod = j.model(D["best"][None])[0][0]; lin = D["best"][0] + D["best"][1]*(t - T0)/365.25 + D["best"][2]*sec
rows = []
for s in np.unique(L["s"]):
    for p in np.unique(L["ip"][L["s"] == s]):
        m = (L["s"] == s) & (L["ip"] == p)
        if m.sum() < 150: continue
        tm = L["t"][m].mean(); k = np.where(np.abs(t - tm) < 15)[0]
        if len(k) == 0: continue
        dt = np.mean((mod - lin)[k]); ph = ((L["t"][m] - T0 - dt - lin[k].mean())/P_IN) % 1; A = np.column_stack([np.ones(m.sum())] + [f(2*np.pi*n*ph) for n in (1, 2, 3, 4) for f in (np.sin, np.cos)])
        y = L["y"][m]; w = np.ones(m.sum())
        for _ in range(8):
            c = np.linalg.lstsq(A*w[:, None], y*w, rcond=None)[0]; r = y - A@c; sg = 1.4826*np.median(np.abs(r)); w = 1/np.sqrt(1 + (r/2.5/sg)**2)
        cov = np.linalg.inv((A*w[:, None]).T@(A*w[:, None]))*sg**2; rows.append((tm, c[1], np.sqrt(cov[1, 1]), dt*1440, np.average(oc[k] - mod[k], weights=1/e[k]**2)*1440))
R = np.array(rows); a, ea = R[:, 1], R[:, 2]; mean = np.average(a, weights=1/ea**2); chi = (((a - mean)/ea)**2).sum()
print("%d passes; sin(phi) amplitude %.4f +- %.4f; chi2 about constant %.1f/%d; scatter %.4f" % (len(R), mean, 1/np.sqrt((1/ea**2).sum()), chi, len(R) - 1, a.std()))
print("Spearman with light-travel time: %.2f (p=%.2f); with timing residual: %.2f (p=%.2f)" % (*spearmanr(a, R[:, 3]), *spearmanr(a, R[:, 4])))
A = np.c_[np.ones(len(R)), (R[:, 0] - R[:, 0].mean())/365.25]; w = 1/ea; c, *_ = np.linalg.lstsq(A*w[:, None], a*w, rcond=None); print("trend %.5f +- %.5f per yr" % (c[1], np.sqrt(np.linalg.inv((A*w[:, None]).T@(A*w[:, None]))[1, 1])))
np.savez(RES/"asymmetry.npz", R=R)
