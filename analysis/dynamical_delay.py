"""Eclipse delays from the pull of the third star on the inner orbit, by direct integration of three point masses over the span of the STEREO data
(Yoshida's fourth-order scheme, 200 steps per inner period). The node of the inner orbit is unknown, so it takes 12 values, for both mirror
inclinations. An eclipse is the smallest projected separation with the smaller star in front. The delays at the STEREO epochs, after a straight line
is removed, are then added to the eclipse times and the chain of the joint fit is reweighted. -> data/results/dynamical_delay.json"""
import json

import joint_fit as j
import numba as nb
import numpy as np
from common import P_IN, RES, TREF
from joblib import Parallel, delayed

GM = 4*np.pi**2/365.25**2                                                      # au^3 / Msun / d^2


@nb.njit(cache=True)
def eclipses(m, x, v, h, n):
    """Times of the eclipses of body 0 by body 1; the third axis points away from the observer."""
    a = np.empty((3, 3)); out = np.empty(n//150); k = 0; c1 = 1/(2 - 2**(1/3)); w = (c1, 1 - 2*c1, c1); g0 = 0.; d0 = 0.

    def acc():
        a[:] = 0
        for p in range(3):
            for q in range(p):
                d = x[q] - x[p]; r = GM/(d@d)**1.5; a[p] += m[q]*r*d; a[q] -= m[p]*r*d
    for i in range(n):
        r, u = x[1] - x[0], v[1] - v[0]; g = r[0]*u[0] + r[1]*u[1]; acc(); b = a[1] - a[0]; d = u[0]**2 + u[1]**2 + r[0]*b[0] + r[1]*b[1]
        if i and g0 < 0 <= g and r[2] < 0:                                      # root of the cubic Hermite interpolant
            s = -g0/(g - g0)
            for _ in range(8):
                f = (1 + 2*s)*(1 - s)**2*g0 + s*(1 - s)**2*h*d0 + s*s*(3 - 2*s)*g + s*s*(s - 1)*h*d; e = 6*s*(s - 1)*(g0 - g) + (1 - s)*(1 - 3*s)*h*d0 + s*(3*s - 2)*h*d; s -= f/e
            out[k] = (i - 1 + s)*h; k += 1
        g0, d0 = g, d
        for z in w: x += .5*z*h*v; acc(); v += z*h*a; x += .5*z*h*v
    return out[:k]


def orbit(M, P, e, w, om, inc, t):
    """Relative position and velocity (north, east, away) for time t since periastron."""
    a = (M*(P/365.25)**2)**(1/3); E = j.kepler(np.array([2*np.pi*t/P]), e)[0]; f = 2*np.arctan2(np.sqrt(1 + e)*np.sin(E/2), np.sqrt(1 - e)*np.cos(E/2)); r = a*(1 - e*np.cos(E)); p = a*(1 - e*e); k = np.sqrt(GM*M/p); u = f + w
    N, W = np.array([np.cos(om), np.sin(om), 0]), np.array([-np.sin(om)*np.cos(inc), np.cos(om)*np.cos(inc), np.sin(inc)]); return r*(np.cos(u)*N + np.sin(u)*W), k*(-(np.sin(u) + e*np.sin(w))*N + (np.cos(u) + e*np.cos(w))*W)


D = np.load(RES/"joint.npz"); q = {k: float(np.median(D["d_" + k])) for k in ("M12", "m3", "P3", "e", "omega_deg", "Omega", "inc", "tperi")}; J = json.loads((RES/"derived.json").read_text()); i1 = J["i_in"][0]; m2 = q["M12"]*J["q"][0]/(1 + J["q"][0])


def delay(om, inc, pull=1.):
    m = np.array([q["M12"] - m2, m2, q["m3"]*pull]); t0 = j.t.min() - 30; r, v = orbit(q["M12"], P_IN, 0., 0., np.radians(om), np.radians(inc), 0.); R, V = orbit(q["M12"] + m[2], q["P3"], q["e"], np.radians(q["omega_deg"]), np.radians(q["Omega"]), np.radians(q["inc"]), t0 - q["tperi"])
    f = m[2]/m.sum(); g = m2/q["M12"]; x = np.array([f*R - g*r, f*R + (1 - g)*r, (f - 1)*R]); y = np.array([f*V - g*v, f*V + (1 - g)*v, (f - 1)*V]); h = P_IN/200; T = eclipses(m, x, y, h, int((np.ptp(j.t) + 60)/h)) + t0
    n = np.arange(len(T)); return T, (T - np.polyval(np.polyfit(n, T, 1), n))*86400


if __name__ == "__main__":
    T, chk = delay(0., i1, 1e-9); print("no pull: largest residual %.4f s" % np.abs(chk).max()); K = [(o, i) for i in (i1, 180 - i1) for o in range(0, 360, 30)]; R = Parallel(n_jobs=8)(delayed(delay)(*k) for k in K)
    k = np.random.default_rng(1).choice(len(D["chain"]), 6000, replace=False); X = D["chain"][k]; oc = j.oc.copy(); L0 = j.parts(X)[0]; rows = []
    for key, (T, d) in zip(K, R, strict=True):
        s = np.interp(j.t, T, d); j.oc = oc - s/86400; w = j.parts(X)[0] - L0; w = np.exp(w - w.max()); w /= w.sum(); rows.append([*key, float(np.ptp(d)), float(np.ptp(s)), float(s.std())] + [float(w@D["d_" + n][k] - D["d_" + n][k].mean()) for n in ("M12", "m3", "a12sini", "e")])
    r = np.array(rows); out = dict(columns=["node", "inclination", "peak_to_peak_s", "at_epochs_s", "rms_s", "dM12", "dm3", "da12sini", "de"], rows=rows, no_pull_s=float(np.abs(chk).max()), largest=np.abs(r[:, 2:]).max(0).tolist(), smallest_peak_to_peak=float(r[:, 2].min()))
    print(r.round(4)); print(dict(zip(out["columns"][2:], np.round(out["largest"], 4)))); (RES/"dynamical_delay.json").write_text(json.dumps(out, indent=1))
