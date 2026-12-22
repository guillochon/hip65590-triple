"""Which histories can produce the pair of HIP 65590? White dwarf test, stellar ages, initial masses and angular momentum.

Main-sequence lifetime and terminal-age luminosity: Hurley et al. (2000), zero-age luminosity: Tout et al. (1996), all for Z = 0.02.
Initial masses and age of an evolved contact pair: Yildiz & Dogan (2013) and Yildiz (2014).  -> data/results/history.json"""
import json

import numpy as np
from common import P_IN, RES

rng = np.random.default_rng(2); D = np.load(RES/"joint.npz"); g = json.loads((RES/"derived.json").read_text()); out = {}
n = len(D["d_M12"]); q = np.clip(rng.normal(g["q"][0], np.mean(g["q"][1:]), n), .1, .3); M12, m3 = D["d_M12"], D["d_m3"]; M1, M2 = M12/(1 + q), M12*q/(1 + q)
sc = (M12/np.median(M12))**(1/3); R2 = g["R2"][0]*sc; L2 = g["L2"][0]*sc**2*rng.normal(1, .1, n)
Lt = 10**((4.74 - (7.909 + 5*np.log10(D["d_plx"]/100)))/2.5)*10**(.4*rng.normal(0, .05, n)); L3, L12 = Lt*D["d_beta"], Lt*(1 - D["d_beta"])


def put(k, x):
    x = x[np.isfinite(x)]; l, h, u = np.percentile(x, [16, 50, 84]); out[k] = [float(h), float(u - h), float(h - l)]; print("%-46s %.3g +%.2g -%.2g" % (k, h, u - h, h - l))


def lz(m): return (.3970417*m**5.5 + 8.527626*m**11)/(.00025546 + m**3 + 5.432889*m**5 + 5.563579*m**7 + .7886606*m**8 + .00586685*m**9.5)


def lt(m):
    a14, a15, a16, a13 = 3858.911, 288.872, 7.19658, 785.9573; return (1.031538*a14*m**3 + 1.043715*a14*m**4 + a13*m**(a16 + 1.8))/(a14 + a15*m**5 + m**a16)


def tms(m):
    bgb = (1593.89 + 2706.708*m**4 + 146.6143*m**5.5 + m**7)/(.0414196*m**2 + .3426349*m**7); mu = np.maximum(.5, 1 - .01*np.maximum(19.49814/m**4.90383, .05212154 + 1.312179/m**.8073972))
    return np.maximum(mu, .95)*bgb/1000        # Gyr


print("check: Sun ZAMS L %.3f, t_MS %.1f Gyr; 2 Msun L %.1f to %.1f, t_MS %.2f Gyr; 1.56 Msun L %.1f to %.1f, %.2f Gyr" % (lz(1.), tms(1.), lz(2.), lt(2.), tms(2.), lz(1.56), lt(1.56), tms(1.56)))
print("--- white dwarf"); rwd = .0112*np.sqrt((1.433/M2)**(2/3) - (M2/1.433)**(2/3)); put("radius of a white dwarf of mass M2 (Rsun)", rwd); put("measured R2 / white dwarf radius", R2/rwd)
print("transit depth of a white dwarf in front of star 1: %.1e; measured primary eclipse 0.29 mag" % ((np.median(rwd)/g["R1"][0])**2))
put("L2 / ZAMS luminosity of M2", L2/lz(M2))
print("--- ages")
for nm, m, L in (("third star", m3, L3), ("larger star (pair's light)", M1, L12)):
    x = np.log(L/lz(m))/np.log(lt(m)/lz(m)); ok = (x > 0) & (x < 1); f = np.clip(x, 0, 1); f = f/(.55 + .45*f)         # luminosity rises slowly at first
    print("%s: L/L_ZAMS %.2f (%.2f to %.2f); fraction of draws on the main sequence %.2f, below ZAMS %.2f, above %.2f" % (nm, *np.percentile(L/lz(m), [50, 16, 84]), ok.mean(), (x <= 0).mean(), (x >= 1).mean())); put(nm + " MS lifetime (Gyr)", tms(m))
    if ok.any(): put(nm + " age (Gyr)", (f*tms(m))[ok])
put("P(third star outlives a 2.02 Msun star born with it)", (tms(m3) > tms(M1)).astype(float))
print("--- initial masses, Yildiz & Dogan"); ML = (L2/1.49)**(1/4.216); m2i = M2 + 2.5*np.maximum(ML - M2 - .07, 0)**.64; put("initial mass of the smaller star", m2i)
for gm in (.664, .5, 0.):
    m1i = M1 - (m2i - M2)*(1 - gm); put(f"initial mass of the larger star, {gm:.0%} lost", m1i)
m1i = M1 - (m2i - M2)*(1 - .664); put("mass lost from the pair", (m2i - M2)*.664); ty = lambda m: 10/m**4.05*(5.6e-3*(m + 3.993)**3.16 + .042)   # noqa: E731
put("t_MS of the initial smaller star, Hurley (Gyr)", tms(m2i)); put("age, Yildiz 2014 eq. 6 (Gyr)", ty(m2i) + ty((m2i + ML)/2))
print("--- angular momentum"); J = lambda a, b, P: a*b*(a + b)**(-1/3)*P**(1/3)   # noqa: E731
Jn = J(M1, M2, P_IN); mt = M12/2; put("conservative: period at equal masses (d)", P_IN*(M1*M2/mt**2)**3)
rm = 1.6*(mt/1.18); a = rm/.379; Pc = .1159*np.sqrt(a**3/M12); put("shortest period of two 1.18 Msun stars, ZAMS contact (d)", .1159*np.sqrt((1.1*(mt/1.18)**.8/.42)**3/M12)); put("  J then / J now", J(mt, mt, .1159*np.sqrt((1.1*(mt/1.18)**.8/.42)**3/M12))/Jn)
qi = m1i/m2i; Rt = 2.6*(m2i/2)**.6; af = (.6*qi**(-2/3) + np.log(1 + qi**(-1/3)))/(.49*qi**(-2/3))*Rt; Pf = .1159*np.sqrt(af**3/(m1i + m2i)); put("period at first overflow (d)", Pf); put("  J then / J now, evolved scenario", J(m1i, m2i, Pf)/Jn)
(RES/"history.json").write_text(json.dumps(out, indent=1))
print("--- one age for all, no mass transfer")


def lum(m, t):
    """Main-sequence luminosity at age t (Gyr); nan after the main sequence."""
    f = t/tms(m); return np.where(f < 1, lz(m)*(lt(m)/lz(m))**(f*(.55 + .45*f)), np.nan)      # approximate rise


for nm, m, L in (("both stars", None, None), ("third star only", m3, L3), ("larger star only", M1, L12)):
    ages = np.arange(.02, 3.2, .06); like = []
    for t in ages:
        w = np.ones(n)
        for a, b in (((M1, L12), (m3, L3)) if m is None else ((m, L),)):
            p = lum(a, t); w = w*np.where(np.isfinite(p), np.exp(-.5*(np.log(b/np.where(np.isfinite(p), p, 1))/.1)**2), 0)       # 10 per cent for models and metallicity
        like.append(w.mean())
    like = np.array(like); c = np.cumsum(like)/like.sum(); out["age " + nm] = [float(ages[np.searchsorted(c, x)]) for x in (.5, .16, .84, .95)]; print("%-18s best %.2f Gyr, 68%% %.2f to %.2f, 95%% below %.2f; peak likelihood %.3f; at 1.2 Gyr relative %.2f" % (nm, ages[like.argmax()], ages[np.searchsorted(c, .16)], ages[np.searchsorted(c, .84)], ages[np.searchsorted(c, .95)], like.max(), np.interp(1.2, ages, like)/like.max()))
put("M1 lifetime margin: P(third star older than the M1 lifetime)", (np.clip(np.log(L3/lz(m3))/np.log(lt(m3)/lz(m3)), 0, 1)*tms(m3) > tms(M1)).astype(float)); print("mean", np.mean(np.clip(np.log(L3/lz(m3))/np.log(lt(m3)/lz(m3)), 0, 1)*tms(m3) > tms(M1)))
put("age of the evolved scenario minus third star lifetime (Gyr)", ty(m2i) + ty((m2i + ML)/2) - tms(m3)); print("P(evolved scenario age < third star MS lifetime) %.2f; P(t_MS(M2i) < lifetime) %.2f" % (np.mean(ty(m2i) + ty((m2i + ML)/2) < tms(m3)), np.mean(tms(m2i) < tms(m3))))
(RES/"history.json").write_text(json.dumps(out, indent=1))
