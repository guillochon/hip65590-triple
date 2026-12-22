"""Shared constants, paths and data loaders for the HIP 65590 analysis. Times are BJD_TDB in days unless stated."""
import ctypes
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RES = ROOT/"data", ROOT/"data"/"results"
STEREO = DATA/"stereo" if (DATA/"stereo").exists() else Path(os.environ.get("STEREO_DATA", ROOT.parent/"stereo-data"))/"eb"   # the public copy has data/stereo; star 8490 is HIP 65590
P_IN, T0 = 0.4922406554605604, 2454349.7392819296   # reference ephemeris of the STEREO timings
C_AU = 173.144632674                                  # speed of light, au/d
KMS = 149597870.7/86400                               # 1 au/d in km/s
G_NOW = 2455197.5                                     # Gaia epoch zero point, J2010.0
TREF = 2457400.0                                      # reference time of the outer orbit


def tcb2tdb(jd):
    """BJD_TCB to BJD_TDB (linear IAU 2006 relation)."""
    return jd - 1.550519768e-8*(jd - 2443144.5003725) - 6.55e-5/86400


def kepler(mean, ecc):
    m = np.mod(mean + np.pi, 2*np.pi) - np.pi
    ea = m + 0.85*ecc*np.sign(m)
    for _ in range(12):
        ea -= (ea - ecc*np.sin(ea) - m)/(1 - ecc*np.cos(ea))
    return ea


def stereo_timings():
    """Per-pass minima: t, O-C (d), formal error (d), 1 for secondaries, spacecraft (0 = A, 1 = B)."""
    d = pd.read_json(io.StringIO(str(np.load(STEREO/"timing_all"/"8490.npz", allow_pickle=True)["timings"])))
    meta = json.loads(str(np.load(STEREO/"timing_all"/"8490.npz", allow_pickle=True)["meta"]))
    assert abs(meta["P"] - P_IN) < 1e-12 and abs(meta["T0"] - T0) < 1e-6
    return d.t.values, d.oc.values, d.e.values, (d.kind == "sec").values.astype(float), d.sc.values


def _arr(s):
    return [x.strip() for x in str(s).strip("()").split(",")]


def gaia_ccd(flag="agis"):
    """Per-CCD along-scan centroids. flag: 'agis' keeps used_by_agis_al; 'sm' keeps all but the sky mapper."""
    d = pd.read_csv(DATA/"gaia"/"epoch_astrometry.csv")
    rows = []
    for _, r in d.iterrows():
        cols = [_arr(r[c]) for c in ("obs_time_tcb", "scan_pos_angle", "centroid_pos_al", "centroid_pos_error_al", "used_by_agis_al")]
        for k, (t, psi, w, e, u) in enumerate(zip(*cols, strict=True)):
            rows.append((r.transit_id, k, G_NOW + float(t)/86400e9 + r.obs_time_bary_corr/86400e9, float(psi), float(w), float(e), u == "true", r.parallax_factor_al))
    c = pd.DataFrame(rows, columns=["tid", "ccd", "bjd", "psi", "w", "e", "used", "pf"])
    c["bjd"] = tcb2tdb(c.bjd)
    return c[c.used] if flag == "agis" else c[(c.ccd > 0) & np.isfinite(c.w) & np.isfinite(c.e)]


def gaia_transits(flag="agis", minccd=3):
    """Transit means of the along-scan centroids, with the CCD scatter as a floor on the error."""
    out = []
    for tid, g in gaia_ccd(flag).groupby("tid"):
        if flag != "agis":                              # clip gross outliers when the pipeline flags are ignored
            m = np.abs(g.w - g.w.median()) < 5*1.4826*np.median(np.abs(g.w - g.w.median())) + 1e-9
            g = g[m]
        if len(g) < minccd:
            continue
        wt = 1/g.e**2
        err = max(np.sqrt(1/wt.sum()), g.w.std(ddof=1)/np.sqrt(len(g)))
        out.append((tid, g.bjd.mean(), np.radians(g.psi.mean()), g.pf.iloc[0], (wt*g.w).sum()/wt.sum(), err))
    return pd.DataFrame(out, columns=["tid", "t", "psi", "pf", "w", "e"]).sort_values("t").reset_index(drop=True)


def gaia_g():
    d = pd.read_csv(DATA/"gaia"/"epoch_photometry.csv")
    d = d[np.isfinite(d.g_flux) & np.isfinite(d.g_obs_time)]
    return pd.DataFrame(dict(tid=d.transit_id, t=tcb2tdb(G_NOW + d.g_obs_time), f=d.g_flux, e=d.g_flux_error)).reset_index(drop=True)


def tess():
    """TESS QLP simple-aperture fluxes per sector: {sector: (t, normalised flux)}."""
    from astropy.io import fits
    out = {}
    for f in sorted((DATA/"tess").glob("*.fits")):
        with fits.open(f) as h:
            d, sec = h[1].data, h[0].header["SECTOR"]
            m = (d["QUALITY"] == 0) & np.isfinite(d["SAP_FLUX"])
            out[sec] = (d["TIME"][m] + 2457000.0, d["SAP_FLUX"][m]/np.median(d["SAP_FLUX"][m]))
    return out


def full_speed():
    """Let this process use every core at its low priority. Windows otherwise keeps low-priority background jobs on the slow efficiency cores."""
    if sys.platform == "win32":
        k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = ctypes.c_void_p; s = (ctypes.c_ulong*3)(1, 1, 0)      # version, execution speed, off
        k.SetProcessInformation(ctypes.c_void_p(k.GetCurrentProcess()), 4, ctypes.byref(s), ctypes.sizeof(s))


full_speed()
