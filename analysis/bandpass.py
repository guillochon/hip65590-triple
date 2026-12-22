"""Third light in the Gaia G band from the third light in the TESS band. Model atmospheres (Castelli & Kurucz, solar, log g = 4) are weighted by the
areas and temperatures of the contact model and integrated over approximate photon response curves of the two bands. The third star's temperature, the
primary's temperature, the extinction and the edges of the bands are varied. -> data/results/bandpass.json"""
import io
import json
import urllib.request

import numpy as np
from astropy.io import fits
from common import RES

J = json.loads((RES/"derived.json").read_text()); B = "https://archive.stsci.edu/hlsps/reference-atlases/cdbs/grid/ck04models/ckp00/ckp00_%d.fits"; mod = {}
G = np.array([[330, 0], [350, .1], [400, .4], [450, .52], [500, .6], [600, .7], [700, .71], [800, .62], [900, .42], [1000, .16], [1080, 0]]); TS = np.array([[580, 0], [610, .5], [700, .6], [800, .62], [900, .6], [970, .42], [1040, .16], [1120, 0]])    # nm, relative response read to about 0.05


def sed(T):
    lo = int(T//250*250); o = 0
    for t, w in ((lo, 1 - (T - lo)/250), (lo + 250, (T - lo)/250)):
        if t not in mod:
            with fits.open(io.BytesIO(urllib.request.urlopen(B % t, timeout=60).read())) as h: mod[t] = np.array(h[1].data["WAVELENGTH"], float)/10, np.array(h[1].data["g40"], float)
        o = o + w*np.log(np.maximum(mod[t][1], 1e-30))
    return mod[lo][0], np.exp(o)


def band(T, r, shift=0., av=0.):
    x, f = sed(T); return np.trapezoid(f*x*np.interp(x - shift, r[:, 0], r[:, 1], left=0, right=0)*10**(-.4*av*(550/np.maximum(x, 100))**1.6), x)


def g_share(l3, T3=7600., T1=8000., sg=0., st=0., av=0.):
    A = J["R1"][0]**2, J["R2"][0]**2; T2 = J["T2"][0]*T1/8000; pair = lambda *a: A[0]*band(T1, *a) + A[1]*band(T2, *a)      # noqa: E731
    k = l3/(1 - l3)*pair(TS, st, av)/band(T3, TS, st, av)*band(T3, G, sg, av)/pair(G, sg, av); return k/(1 + k)


l3 = J["l3_tess"][0]; V = dict(base={}, T3_7300=dict(T3=7300.), T3_7900=dict(T3=7900.), T1_7800=dict(T1=7800.), T1_8200=dict(T1=8200.), G_blue=dict(sg=-30.), G_red=dict(sg=30.), T_blue=dict(st=-30.), T_red=dict(st=30.), Av_0p3=dict(av=.3))
out = {k: float(g_share(l3, **v) - l3) for k, v in V.items()}; b = out["base"]; out["spread"] = float(np.sqrt(sum(max(abs(out[p] - b), abs(out[q] - b))**2 for p, q in (("T3_7300", "T3_7900"), ("T1_7800", "T1_8200"), ("G_blue", "G_red"), ("T_blue", "T_red"), ("Av_0p3", "Av_0p3")))))
print("G share minus TESS share", {k: round(v, 4) for k, v in out.items()}); (RES/"bandpass.json").write_text(json.dumps(out, indent=1))
