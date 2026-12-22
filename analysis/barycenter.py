"""Effect of the Sun's motion about the barycenter on the solution. The eclipse times are corrected to the Sun; this script moves them to the
barycenter and reweights the chain of the joint fit. -> data/results/barycenter.json"""
import json

import joint_fit as j
import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.io import fits
from astropy.time import Time
from common import C_AU, DATA, RES

h = fits.getheader(sorted((DATA/"tess").glob("*.fits"))[0], 0); ra, dec = np.radians([h["RA_OBJ"], h["DEC_OBJ"]]); n = np.array([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)])
dt = n@get_body_barycentric("sun", Time(j.t, format="jd", scale="tdb"), ephemeris="builtin").xyz.to_value("au")/C_AU
D = np.load(RES/"joint.npz"); k = np.random.default_rng(1).choice(len(D["chain"]), 8000, replace=False); X = D["chain"][k]; a = j.parts(X)[0]; j.oc = j.oc + dt; w = j.parts(X)[0] - a; w = np.exp(w - w.max()); w /= w.sum()
out = dict(correction_s=[float(dt.min()*86400), float(dt.max()*86400)], effective=float(1/(w**2).sum()), fit={})
for q in ("M12", "m3", "a12sini", "e", "P3", "beta", "a_au"): z = D["d_" + q][k]; m = w@z; out["fit"][q] = [float(z.mean()), float(z.std()), float(m), float(np.sqrt(w@(z - m)**2))]
print(json.dumps(out, indent=1)); (RES/"barycenter.json").write_text(json.dumps(out, indent=1))
