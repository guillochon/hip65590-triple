"""Velocities of the narrow-lined third star from the Gaia RVS epoch spectra.

Each spectrum is put on a log-wavelength grid and high-pass filtered (Gaussian, FILTER km/s), which removes the pair's
~250 km/s wide lines and the continuum. A template is the mean of the shifted spectra; each epoch's velocity is the
least-squares shift against the template of all other epochs, iterated. Zero point: the mean of the Gaia pipeline's
values. Writes data/results/rv_third.csv.  usage: rv_third.py [filter_kms]"""
import sys
import zipfile

import numpy as np
import pandas as pd
from common import DATA, G_NOW, RES, tcb2tdb
from scipy.ndimage import gaussian_filter1d

FILT = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0
d = pd.read_csv(DATA/"gaia"/"epoch_parameters_rvs_double.csv")
s = pd.read_csv(DATA/"gaia"/"epoch_parameters_rvs_single.csv")
z = zipfile.ZipFile(DATA/"gaia"/"epoch_spectrum_rvs.zip")
spec = {int(n.split("-")[-1][:-4]): pd.read_csv(z.open(n)) for n in z.namelist()}
meta = {int(r.transit_id): (r.obs_time_rv, r.obs_time_bary_corr, r.radial_velocity_secondary, r.radial_velocity_secondary_error) for r in d.itertuples()}
for r in s.itertuples():
    meta.setdefault(int(r.transit_id), (r.obs_time_rv, r.obs_time_bary_corr, np.nan, np.nan))
DV = 2.0
x = np.arange(np.log(847.0), np.log(869.0), DV/299792.458)


def prep(sp):
    m = np.isfinite(sp.flux) & np.isfinite(sp.flux_error)
    f = np.interp(x, np.log(sp.wavelength[m]), sp.flux[m]); e = np.interp(x, np.log(sp.wavelength[m]), sp.flux_error[m])
    return f - gaussian_filter1d(f, FILT/DV), e


ids = [i for i in sorted(meta) if i in spec and np.isfinite(spec[i].flux).sum() > 700]
F, E = map(np.array, zip(*[prep(spec[i]) for i in ids], strict=True))
v = np.array([meta[i][2] for i in ids]); v = np.where(np.isfinite(v), v, np.nanmean(v))
shift = lambda f, u: np.interp(x + u/299792.458, x, f)      # noqa: E731  moves a line at velocity u to rest
grid = np.arange(-60, 60.1, 1.0); edge = slice(60, -60)


def measure(F, E, v):
    """Velocity of every epoch against the template of all others, iterated; formal errors; line depth relative to the template."""
    for _ in range(15):
        R = np.array([shift(f, u) for f, u in zip(F, v, strict=True)]); W = 1/np.median(E, 1)**2; new, err, dep = [], [], []
        for k in range(len(ids)):
            w = W.copy(); w[k] = 0; T = (w[:, None]*R).sum(0)/w.sum()
            c2 = []
            for u in grid + 0.0:
                M = shift(T, -u); a = (M[edge]*F[k][edge]).sum()/(M[edge]**2).sum(); c2.append((((F[k] - a*M)/E[k])[edge]**2).sum())
            c2 = np.array(c2); j = np.clip(c2.argmin(), 3, len(grid) - 4); q = np.polyfit(grid[j-3:j+4], c2[j-3:j+4], 2)
            new.append(-q[1]/2/q[0]); M = shift(T, -new[-1]); a = (M[edge]*F[k][edge]).sum()/(M[edge]**2).sum(); dep.append(a)
            # neighbouring grid points are interpolated from ~8.8 km/s pixels, so the chi2 curvature overcounts by that ratio
            red = max(c2.min()/len(x[edge]), 0.2); err.append(np.sqrt(red/q[0]*(8.8/DV)))
        new = np.array(new); done = np.max(np.abs(new - v)) < 0.02; v = new
        if done:
            break
    return v, np.array(err), np.array(dep)


v, err, dep = measure(F, E, v); v_rel = v.copy()
g = np.array([meta[i][2] for i in ids]); v += np.nanmean(g - v)
out = pd.DataFrame(dict(tid=ids, t=tcb2tdb(G_NOW + np.array([meta[i][0] for i in ids]) + np.array([meta[i][1] for i in ids])/86400e9*0),
                        rv=v, e=err, depth=dep, rv_gaia=g, e_gaia=[meta[i][3] for i in ids])).sort_values("t")
tag = "" if FILT == 40 else f"_{FILT:.0f}"
if __name__ == "__main__":
    out.to_csv(RES/f"rv_third{tag}.csv", index=False)
    print(out.round(2).to_string(index=False)); print("rms(ours - Gaia) = %.2f km/s" % np.nanstd(out.rv - out.rv_gaia))
