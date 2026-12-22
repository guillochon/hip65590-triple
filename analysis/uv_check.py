"""GALEX far-ultraviolet flux of HIP 65590 against Castelli & Kurucz (2004) atmospheres of its three stars, and the room left for a hot object.
Model files are read from the STScI reference atlas. -> data/results/uv_check.json"""
import io
import json
import urllib.request

import numpy as np
from astropy.io import fits
from common import RES

G = json.loads((RES/"derived.json").read_text()); d = G["dist_pc"][0]*3.0857e18; RS = 6.957e10
B = "https://archive.stsci.edu/hlsps/reference-atlases/cdbs/grid/ck04models/ckp00/ckp00_%d.fits"; mod = {}


def sed(T, g="g40"):
    lo = int(T//250*250); out = 0
    for t, w in ((lo, 1 - (T - lo)/250), (lo + 250, (T - lo)/250)):
        if t not in mod:
            with fits.open(io.BytesIO(urllib.request.urlopen(B % t, timeout=40).read())) as h: mod[t] = np.array(h[1].data["WAVELENGTH"], float), np.array(h[1].data[g], float)
        out = out + w*np.log(np.maximum(mod[t][1], 1e-30))
    return mod[lo][0], np.exp(out)                    # surface flux, erg/s/cm2/A


def ab(f, lo, hi):
    w, y = f; m = (w > lo) & (w < hi); fn = np.trapezoid(y[m]*w[m], w[m])/np.trapezoid(2.998e18/w[m], w[m]); return -2.5*np.log10(fn) - 48.6      # photon-weighted, flat band


def flux(T, R): w, y = sed(T); return w, y*(R*RS/d)**2


out = {}
R3 = 1.62; T3 = 5772*(G["L3_phot"][0]/R3**2)**.25; print("third star: T %.0f K for R = %.2f" % (T3, R3))
for T1 in (7750, 8000, 8250, 8500, 8750, 9000, 9250):
    s = [flux(T1, G["R1"][0]), flux(6550*T1/8000, G["R2"][0]), flux(T3, R3)]; tot = (s[0][0], sum(x[1] for x in s))
    out[T1] = [float(ab(tot, 1350, 1780)), float(ab(tot, 1780, 2820)), float(ab(tot, 5050, 5950))]; print("T1 %d: FUV %.2f  NUV %.2f  V %.2f   (larger star alone FUV %.2f, third star %.2f)" % (T1, *out[T1], ab(s[0], 1350, 1780), ab(s[2], 1350, 1780)))
print("observed FUV 12.80 and 13.23 (two visits; saturation makes the true flux equal or brighter), V 7.78")
for T, R in ((15000, .0167), (25000, .0167), (50000, .0167), (100000, .0167), (15000, .05), (15000, .1)):
    x = 1.43878e8/np.array([1530., 5500.])/T; w = np.array([1530., 5500.]); fl = 1.19104e27/w**5/np.expm1(x)*np.pi; fn = fl*w**2/2.998e18*(R*RS/d)**2; print("hot object T %d K, R %.4f: FUV %.1f, V %.1f" % (T, R, *(-2.5*np.log10(fn) - 48.6)))
(RES/"uv_check.json").write_text(json.dumps(out))
