"""Outer orbit against orbital phase: eclipse delays of the pair and velocities of the third star. Needs data/results/joint.npz."""
import matplotlib.pyplot as plt
import numpy as np
import style
from common_fig import joint
import joint_fit as j  # noqa: E402, I001
from common import C_AU, KMS, T0, kepler

style.apply()
D = joint(); b = D["best"]; q = dict(zip(j.NAMES, b, strict=True)); dt, vel = (x[0] for x in j.model(b[None])[:2])
base = q["c0"] + q["c1"]*(j.t - T0)/365.25 + q["dsec"]*j.sec; tp = j.TREF + q["phi"]*q["P3"]
ecc = q["sqe_cos"]**2 + q["sqe_sin"]**2; om = np.arctan2(q["sqe_sin"], q["sqe_cos"]); x = np.linspace(-.5, .5, 801)
E = kepler(2*np.pi*x, ecc); u = 2*np.arctan2(np.sqrt(1 + ecc)*np.sin(E/2), np.sqrt(1 - ecc)*np.cos(E/2)) + om
wrap = lambda t: (t - tp)/q["P3"] - np.round((t - tp)/q["P3"])  # noqa: E731
fig, ax = plt.subplots(4, 1, figsize=(style.COLUMN, 1.35*style.COLUMN), sharex=True, height_ratios=[2.2, 1, 2.2, 1], constrained_layout=True)
et = j.et*np.exp(q["ln_st"])*1440; ev = np.hypot(j.ev, np.exp(q["ln_jv"]))
for s, c, m, lab in ((0, style.PALETTE[0], "o", "primary minima"), (1, style.PALETTE[4], "s", "secondary minima")):
    k = j.sec == s
    ax[0].errorbar(wrap(j.t[k]), (j.oc - base)[k]*1440, et[k], fmt=m, ms=2.6, lw=.7, color=c, label=lab)
    ax[1].errorbar(wrap(j.t[k]), (j.oc - dt)[k]*1440, et[k], fmt=m, ms=2.6, lw=.7, color=c)
ax[0].plot(x, q["a12si"]/C_AU*1440*(1 - ecc*np.cos(E))*np.sin(u), color=style.INK, lw=1); ax[0].legend(**style.LEGEND, loc="lower right")
ax[2].errorbar(wrap(j.tv), j.v, ev, fmt="o", ms=2.6, lw=.7, color=style.PALETTE[1], label="third star, Gaia RVS")
ax[2].plot(x, q["gamma"] - q["a3si"]*2*np.pi/q["P3"]/np.sqrt(1 - ecc**2)*KMS*(np.cos(u) + ecc*np.cos(om)), color=style.INK, lw=1)
ax[2].legend(**style.LEGEND, loc="upper right"); ax[3].errorbar(wrap(j.tv), j.v - vel, ev, fmt="o", ms=2.6, lw=.7, color=style.PALETTE[1])
for a in (ax[1], ax[3]): a.axhline(0, color=style.MUTED, lw=.6)
for a, l in zip(ax, ("Delay (min)", "Residual (min)", "Velocity (km s$^{-1}$)", "Residual (km s$^{-1}$)"), strict=True): a.set_ylabel(l)
ax[3].set_xlabel("Phase of the outer orbit from periastron"); ax[3].set_xlim(-.5, .5); fig.align_ylabels(); style.save(fig, "orbit")
print("timing rms %.2f min (weighted %.2f), rv rms %.2f" % (np.std(j.oc - dt)*1440, np.sqrt(np.average((j.oc - dt)**2, weights=1/j.et**2))*1440, np.std(j.v - vel)))
