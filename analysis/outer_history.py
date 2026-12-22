"""Outer orbit and third star of HIP 65590 if the pair lost mass. Slow isotropic loss keeps a*M and e fixed (loss takes far longer than 3.4 yr).
Accreted share: Bondi-Hoyle rate averaged over the orbit (Boffin & Jorissen form, alpha = 1.5), for an isotropic wind of speed v.
Needs history.json, joint.npz, rv_third.csv. -> data/results/outer_history.json"""
import json

import numpy as np
from common import RES
from scipy.optimize import curve_fit

D = np.load(RES/"joint.npz"); H = json.loads((RES/"history.json").read_text()); out = {}
dM = H["mass lost from the pair"][0]; M, m3, M12, a, e = (D["d_" + k] for k in ("M", "m3", "M12", "a_au", "e"))


def put(k, x): l, h, u = np.percentile(x, [16, 50, 84]); out[k] = [float(h), float(u - h), float(h - l)]; print("%-44s %.3g +%.2g -%.2g" % (k, h, u - h, h - l))


for lost in (.5, dM):
    Mi = M + lost; ai = a*M/Mi; print("--- lost %.2f Msun" % lost); put(f"a before, {lost:.2f} (au)", ai); put(f"P before, {lost:.2f} (yr)", np.sqrt(ai**3/Mi)); put(f"periastron before, {lost:.2f} (au)", ai*(1 - e))
qo = m3/(M12 + dM); ap = .1159**(-2/3)*(M12 + dM)**(1/3)*H["period at first overflow (d)"][0]**(2/3)/215.032; ai = a*M/(M + dM); put("periastron / stability limit then", ai*(1 - e)/(2.8*((1 + qo)*(1 + e)/np.sqrt(1 - e))**.4*ap))
put("e from sudden loss, circular start", dM/M)
print("--- accretion"); am = a*M/(M + dM/2); vo2 = 887.1*(M + dM/2)/am
for v in (400, 200, 100, 50, 30):
    f = np.minimum(1, 1.5/2/np.sqrt(1 - e**2)*(887.1*m3/am/v**2)**2*(1 + vo2/v**2)**-1.5); put(f"accreted mass, wind {v} km/s (Msun)", f*dM)
s = np.load(RES/"triple_spec_spectra.npz"); x, y = s["x"], s["star3"]; g = lambda x, c, d, w, b0, b1, b2: b0 + b1*(x - c) + b2*(x - c)**2 - d*np.exp(-.5*((x - c)/w)**2)   # noqa: E731
print("--- third star, narrow cores: FWHM (km/s); Gaia RVS resolution is 26 km/s")
for c in (850.036, 854.444, 866.452):
    m = np.abs(x - c) < .32; p, _ = curve_fit(g, x[m], y[m], [c, .2, .05, y[m].max(), 0, 0]); w = 2.3548*abs(p[2])/c*299792.458; out[f"fwhm_{c:.0f}"] = float(w); print(c, round(w, 1))
R3, vc = 1.62, np.sqrt(1.9084e5*1.56/1.62); print("critical speed %.0f km/s" % vc)
for vr in (20, 30, 50): print("accreting %.4f Msun from a Keplerian disk gives solid rotation at %d km/s" % (.05*1.56*vr/vc, vr))
(RES/"outer_history.json").write_text(json.dumps(out, indent=1))
