"""Quantities derived from the joint, and light-curve results; every number the paper quotes that is not
printed by those scripts. -> data/results/derived.json"""
import datetime
import json

import numpy as np
from common import P_IN, RES, stereo_timings
rng = np.random.default_rng(0); N = 40000; D = np.load(RES/"joint.npz"); J = {k[2:]: D[k] for k in D if k.startswith("d_")}
n = len(J["M"]); C = {s: np.load(RES/f"lc_contact_s{s}_sp1.npz") for s in (91, 46)}; out = {}


def put(k, x):
    l, h, u = np.percentile(x, [16, 50, 84]); out[k] = [float(h), float(u - h), float(h - l)]; print("%-22s %.4f +%.4f -%.4f" % (k, *out[k]))


# light curve: pool the two sectors, so that their difference enters the error
ch = np.concatenate([c["chain"][rng.integers(0, len(c["chain"]), n//2 + 1)] for c in C.values()])[:n]; rng.shuffle(ch); rad = np.concatenate([c["radii"] for c in C.values()]); r = rad[rng.integers(0, len(rad), n)]
q, inc, l3 = ch[:, 0], np.degrees(np.arccos(ch[:, 1])), ch[:, 5]
for k, x in (("q", q), ("i_in", inc), ("l3_tess", l3), ("fillout", ch[:, 2]), ("T2", ch[:, 4]), ("r1", r[:, 0]), ("r2", r[:, 1])): put(k, x)
P = P_IN/365.25; a = (J["M12"]*P**2)**(1/3); put("a_in_rsun", a*215.032); put("K1_pred", 2*np.pi*a*1.495979e8/(P_IN*86400)*q/(1 + q)*np.sin(np.radians(inc)))
put("M1", J["M12"]/(1 + q)); put("M2", J["M12"]*q/(1 + q)); put("R1", a*215.032*r[:, 0]); put("R2", a*215.032*r[:, 1])
put("K2_pred", 2*np.pi*a*1.495979e8/(P_IN*86400)/(1 + q)*np.sin(np.radians(inc)))
for k in (0, 1): put(f"vrot{k + 1}_kms", 2*np.pi*a*r[:, k]*1.495979e8/(P_IN*86400))
R1, R2 = a*215.032*r[:, 0], a*215.032*r[:, 1]; T1 = 8000 + 200*rng.normal(size=n); L1 = R1**2*(T1/5772)**4; L2 = R2**2*(ch[:, 4]/8000*T1/5772)**4; put("L1", L1); put("L2", L2)
# G-band: BC_G = 0 within 0.05 mag for 7000-8000 K; mean G = 7.909
MG = 7.909 + 5*np.log10(J["plx"]/100); Lt = 10**((4.74 - MG)/2.5); put("MG_total", MG); put("L_total_phot", Lt); put("L_pair_phot", Lt*(1 - J["beta"])); put("L_pair_model", L1 + L2); put("L3_phot", Lt*J["beta"])
i3 = J["inc"]; put("mutual_min", np.minimum(np.abs(i3 - inc), np.abs(i3 - 180 + inc))); put("mutual_max", 180 - np.abs(180 - i3 - inc))
qo = J["m3"]/J["M12"]; e = J["e"]; crit = 2.8*((1 + qo)*(1 + e)/np.sqrt(1 - e))**.4*a; put("peri_over_ma_crit", J["a_au"]*(1 - e)/crit); put("peri_over_ain", J["a_au"]*(1 - e)/a)
P3 = J["P3"]; put("t_node_yr", 4/3*(J["M"]/J["m3"])*(1 - e*e)**1.5*P3**2/P_IN/365.25); put("A_dyn_s", J["m3"]/J["M"]*P_IN**2/P3/2/np.pi*(1 - e*e)**-1.5*86400); put("dist_pc", 1000/J["plx"])
t, *_ = stereo_timings(); out["n_min"] = len(t); out["span_yr"] = float(np.ptp(t)/365.25); out["cycles"] = float(np.ptp(t)/np.median(P3)); print(out["n_min"], out["span_yr"], out["cycles"])
import datetime
nxt = J["tperi"]
while np.median(nxt) < 2461395: nxt = nxt + P3
put("next_periastron_jd", nxt); print("next periastron", datetime.date(2000, 1, 1) + datetime.timedelta(float(np.median(nxt)) - 2451544.5), "+-", nxt.std())
json.dump(out, open(RES/"derived.json", "w"), indent=1)
