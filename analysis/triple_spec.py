"""Disentangling of all three stars of HIP 65590 with smooth spectra for the two fast rotators.

Unknowns, all linear: B-spline spectra of the larger and the smaller star of the pair (evaluated exactly at any shift, so chi2 is a smooth
function of the velocities), the third star's spectrum on the 9 km/s grid, and a quadratic continuum per epoch. The last two do not depend
on K1, K2 and a12, so they are eliminated once. The spline coefficients have a Gaussian smoothness prior whose strengths lam are set by the marginal likelihood
(lam is the inverse variance of their second differences), and the objective is -2 ln(marginal likelihood). Light shares against phase come from the contact model of sector 91."""
import os

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
from scipy.interpolate import BSpline
from scipy.optimize import minimize

os.environ.update(SECTOR="91", MODE="contact", SPOT="1")
import lc_fit as lc  # noqa: E402
import rvs_epochs as d  # noqa: E402
from common import RES  # noqa: E402

n, xv = d.n, np.arange(d.n)*d.DV                                                       # velocity coordinate, km/s
p = np.load(RES/"lc_contact_s91_sp1.npz")["best"]; grid = (np.arange(200) + .5)/200
_, FL, _ = lc.curve(p, grid + p[lc.NAMES.index("ph0")], split=True)
PRI = np.minimum(d.phase, 1 - d.phase)                                               # distance from the primary eclipse


def shares(scale=1.):
    """Light shares of the three stars per epoch; scale multiplies the smaller star's light."""
    f1, f2 = (np.interp(d.phase, grid, FL[:, k], period=1) for k in (0, 1)); f2 = f2*scale; tot = (1 - d.beta)*(f1 + f2) + d.beta
    return np.array([(1 - d.beta)*f1/tot, (1 - d.beta)*f2/tot, d.beta/tot])


class Fit:
    def __init__(self, use, F=None, W=None, dk=(45., 30.), scale=1., a3=None, npoly=3, ridge=1e-4, one=False, lam=(1e4, 1e4), err2=.533, level=1.):
        self.use, self.F, self.W = np.asarray(use), d.F if F is None else F, (d.W if W is None else W)/err2; self.lam, self.level = lam, level
        self.L, self.one = shares(scale), one; self.sw = np.sqrt(self.W[self.use]); a3 = d.a3 if a3 is None else a3
        self.knots = [np.arange(-700 - 3*k, xv[-1] + 700 + 4*k, k) for k in dk]; self.nb = [len(k) - 4 for k in self.knots]
        C, P = [], np.vander(d.u, npoly, increasing=True)
        for i, j in enumerate(self.use):
            row = [None]*(len(self.use) + 1); row[0] = d.smat(-a3*d.orb[j])*self.L[2, j]; row[i + 1] = sp.csr_matrix(P); C.append(row)
        for i in range(len(self.use)):
            for k in range(1, len(self.use) + 1):
                if C[i][k] is None: C[i][k] = sp.csr_matrix((n, npoly))
        self.D = sp.diags(self.sw.ravel()); self.C = (self.D@sp.bmat(C)).tocsr(); self.y = (self.F[self.use]*self.sw).ravel()
        N = (self.C.T@self.C).toarray(); self.rg = ridge*np.trace(N[:n, :n])/n; N[np.arange(n), np.arange(n)] += self.rg
        self.cf = sl.cho_factor(N); self.bc = self.C.T@self.y; self.xc = sl.cho_solve(self.cf, self.bc); self.yy = self.y@self.y - self.bc@self.xc

    def prior(self):
        P = []
        for k in range(1 if self.one else 2):
            m = self.nb[k]; D = np.diff(np.eye(m), 2, axis=0); P.append(self.lam[k]*D.T@D + self.level*np.eye(m))   # ridge on the level, unit variance by default
        P = sl.block_diag(*P); self.lp = np.linalg.slogdet(P)[1]; return P

    def design(self, K1, K2, a12):
        B = []
        for j in self.use:
            v = (a12*d.orb[j] - K1*d.inner[j], a12*d.orb[j] + K2*d.inner[j])
            B.append(sp.hstack([BSpline.design_matrix(xv - v[k], self.knots[k], 3)*self.L[k, j] for k in ((0,) if self.one else (0, 1))]))
        B = (self.D@sp.vstack(B)).tocsr(); X = (self.C.T@B).toarray()
        N = (B.T@B).toarray() - X.T@sl.cho_solve(self.cf, X); N += self.prior(); return B, X, sl.cho_factor(N)

    def many(self, K1, K2, a12, F):
        """The objective of solve for many sets of spectra F at once: the matrices depend on the velocities and weights only."""
        B, X, c = self.design(K1, K2, a12); Y = np.array([(f[self.use]*self.sw).ravel() for f in F]).T; bc = self.C.T@Y; xc = sl.cho_solve(self.cf, bc); b = B.T@Y - X.T@xc
        return (Y*Y).sum(0) - (bc*xc).sum(0) - (b*sl.cho_solve(c, b)).sum(0) + 2*np.log(np.diag(c[0])).sum() - self.lp

    def solve(self, K1, K2, a12, full=False):
        B, X, c = self.design(K1, K2, a12); b = B.T@self.y - X.T@self.xc; s = sl.cho_solve(c, b); chi = self.yy - b@s + 2*np.log(np.diag(c[0])).sum() - self.lp
        if not full: return chi
        c = sl.cho_solve(self.cf, self.bc - X@s); self.res = (self.y - self.C@c - B@s).reshape(len(self.use), n); return chi, s, c      # res: residuals over the error

    def spectra(self, K1, K2, a12):
        _, s, c = self.solve(K1, K2, a12, True); return [BSpline(self.knots[0], s[:self.nb[0]], 3)(xv), BSpline(self.knots[1], s[self.nb[0]:], 3)(xv), c[:n]], c[n:]

    def best(self, x0=(53., 280., 1.2), fixa=None):
        """Minimum over (K1, K2, a12) by repeated quadratic fits: values, objective and covariance."""
        m = 2 if fixa is not None else 3; h = np.array([5., 12., .25])[:m]; x = np.array(x0, float)[:m]; f = lambda q: self.solve(*q, *([fixa] if m == 2 else []))  # noqa: E731
        for _ in range(6):
            I = np.eye(m)*h; f0 = f(x); a, b = np.array([f(x + e) for e in I]), np.array([f(x - e) for e in I]); g = (a - b)/2; H = np.diag(a + b - 2*f0)
            for i in range(m):
                for k in range(i): H[i, k] = H[k, i] = f(x + I[i] + I[k]) - a[i] - a[k] + f0
            w, V = np.linalg.eigh(H); H = (V*np.maximum(w, .05))@V.T; st = np.clip(-np.linalg.solve(H, g), -3, 3)*h; x = x + st
            if np.all(np.abs(st) < .03*h): break
        return x, f0, 2*np.linalg.inv(H)*np.outer(h, h)
