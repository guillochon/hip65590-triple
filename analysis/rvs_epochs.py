"""The Gaia RVS epoch spectra of HIP 65590 on a common velocity grid (9 km/s), with the phases, flux levels and orbital terms of every
epoch. Used by triple_spec.py. The outer orbit is that of joint.npz."""
import zipfile

import numpy as np
import pandas as pd
import scipy.sparse as sp
from common import DATA, G_NOW, KMS, P_IN, RES, T0, TREF, gaia_g, kepler, tcb2tdb

PHC = 0.026                      # phase of mid-eclipse in the T0 ephemeris (lc_model.py)
D = np.load(RES/"joint.npz")
P3, ecc, om, tp, beta = (np.median(D["d_" + k]) for k in ("P3", "e", "omega_deg", "tperi", "beta")); om = np.radians(om)
a12, a3 = np.median(D["d_a12sini"]), np.median(D["d_a3sini"])
rv = pd.read_csv(RES/"rv_third.csv"); g = gaia_g()
z = zipfile.ZipFile(DATA/"gaia"/"epoch_spectrum_rvs.zip"); spec = {int(n.split("-")[-1][:-4]): pd.read_csv(z.open(n)) for n in z.namelist()}
t = rv.t.values
ph = lambda x: 2*np.pi*(x - T0)/P_IN                                   # noqa: E731
B = lambda x: np.column_stack([np.ones(len(x))] + [f(k*ph(x)) for k in (1, 2, 3, 4) for f in (np.cos, np.sin)])   # noqa: E731
ok = np.abs(g.f/np.median(g.f) - 1) < .16
c = np.linalg.lstsq(B(g.t[ok]), g.f[ok], rcond=None)[0]; y = B(t)@c/c[0]
E = kepler(2*np.pi*(t - tp)/P3, ecc); nu = 2*np.arctan2(np.sqrt(1 + ecc)*np.sin(E/2), np.sqrt(1 - ecc)*np.cos(E/2))
orb = 2*np.pi/P3/np.sqrt(1 - ecc**2)*KMS*(np.cos(nu + om) + ecc*np.cos(om))        # km/s per au of a sin i
lt = a12/173.1446*(1 - ecc*np.cos(E))*np.sin(nu + om)                                 # light-travel time of the pair, d
inner = np.sin(2*np.pi*((t - lt - T0)/P_IN - PHC))
phase = ((t - lt - T0)/P_IN - PHC) % 1; dist = np.minimum(np.minimum(phase, 1 - phase), np.abs(phase - .5))
CK = 299792.458; DV = 9.0
x = np.arange(np.log(846.5), np.log(869.5), DV/CK); n = len(x)
F, W = [], []
for i in rv.tid:
    s = spec[int(i)]; m = np.isfinite(s.flux) & np.isfinite(s.flux_error); lw = np.log(s.wavelength.values)
    f = np.interp(x, lw[m], s.flux[m]); e = np.interp(x, lw[m], s.flux_error[m]); gd = np.interp(x, lw, m.astype(float)) > .99
    F.append(f); W.append(np.where(gd, 1/e**2, 0))
F, W = np.array(F), np.array(W); u = np.linspace(-1, 1, n)


def smat(v):
    """Linear-interpolation matrix (sparse) that Doppler-shifts a rest-frame spectrum to velocity v."""
    s = v/DV; k = int(np.floor(s)); f = s - k; i = np.arange(n)
    return sp.csr_matrix((np.r_[np.full(n, 1 - f), np.full(n, f)], (np.r_[i, i], np.r_[np.clip(i - k, 0, n - 1), np.clip(i - k - 1, 0, n - 1)])), shape=(n, n))
