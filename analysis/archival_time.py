"""Compare the eclipse epoch of Sorescu-Surdu et al. (2011) with the joint fit, which does not use it.
The paper prints HJD 2445281.54279 (1982), but the observations ran 2010 March 18 to April 26, so we read 2455281.54279 (March 25).
HJD is taken as UTC. The STEREO delays are relative to a template,
so the zero point comes from the TESS minima: the center of the primary minimum is measured there by the mirror method of Kwee and van
Woerden for three window widths and two smoothing orders, and the spread of the six values is the error of the definition.
-> data/results/archival_time.json"""
import json

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.time import Time
from common import C_AU, P_IN, RES, T0, TREF, kepler, tess

d = np.load(RES/"joint.npz"); q = dict(zip(d["names"], d["chain"].T.astype(float), strict=True))


def predict(t):
    """O-C (min) of a primary minimum near time t: posterior median, 1 sigma, and the light-travel part alone."""
    ecc = q["sqe_cos"]**2 + q["sqe_sin"]**2; om = np.arctan2(q["sqe_sin"], q["sqe_cos"])
    ea = kepler(2*np.pi*((t - TREF)/q["P3"] - q["phi"]), ecc)
    nu = 2*np.arctan2(np.sqrt(1 + ecc)*np.sin(ea/2), np.sqrt(1 - ecc)*np.cos(ea/2))
    lt = q["a12si"]/C_AU*(1 - ecc*np.cos(ea))*np.sin(nu + om)*1440
    x = (q["c0"] + q["c1"]*(t - T0)/365.25)*1440 + lt
    return float(np.median(x)), float(x.std()), float(np.median(lt))


star = SkyCoord("13h26m", "-4d30m")   # approximate; only sets the few-second HJD to BJD difference
from astropy.coordinates import EarthLocation  # noqa: E402

site = EarthLocation(lat=44.41, lon=26.10, height=80)
hjd = 2455281.54279; tt = Time(hjd, format="jd", scale="utc", location=site)
dh = tt.light_travel_time(star, kind="barycentric") - tt.light_travel_time(star, kind="heliocentric")
bjd = float((tt.tdb + dh).jd); n = round((bjd - T0)/P_IN); oc = (bjd - T0 - n*P_IN)*1440; p = predict(bjd)
out = dict(hjd=hjd, bjd_tdb=bjd, oc_min=oc, predicted_min=p[0], predicted_err=p[1], light_travel_min=p[2], quoted_err_min=.00022*1440)
print({k: round(v, 5) for k, v in out.items()})
four = lambda x, h: np.column_stack([np.ones(len(x))] + [g(2*np.pi*k*x) for k in range(1, h + 1) for g in (np.cos, np.sin)])  # noqa: E731
mins = []
for s, (t, f) in tess().items():
    lt = predict(t.mean())[2]; ph = (t - T0)/P_IN - lt/1440/P_IN
    for h in (4, 10):
        c = np.linalg.lstsq(four(ph, h), f, rcond=None)[0]
        for w in (.06, .10, .15):
            x, g = np.linspace(0, w, 200), np.linspace(-.05, .05, 1001)
            mins.append(g[np.argmin([((four(u + x, h)@c - four(u - x, h)@c)**2).sum() for u in g])]*P_IN*1440)
    out[f"tess{s}_light_travel_min"] = lt
out["tess_zero_min"], out["tess_zero_spread"] = float(np.mean(mins)), float(np.std(mins))
out["epoch2010_light_travel_measured"] = oc - out["tess_zero_min"]
print({k: round(v, 2) for k, v in out.items() if "tess" in k or "2010" in k})
(RES/"archival_time.json").write_text(json.dumps(out, indent=1))
