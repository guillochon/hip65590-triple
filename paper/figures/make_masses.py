"""Mass of the pair against mass of the third star for subsets of the data (68 and 95 per cent regions)."""
import matplotlib.pyplot as plt
import numpy as np
import style
from common_fig import RES, joint
from scipy.ndimage import gaussian_filter

style.apply(); fig, ax = plt.subplots(figsize=(style.COLUMN, .85*style.COLUMN), constrained_layout=True); bx, by = np.linspace(.8, 5, 90), np.linspace(.6, 3.4, 90)
for tag, c, lab, ls in (("_ta", style.PALETTE[4], "timing + astrometry", "--"), ("_va", style.PALETTE[2], "velocities + astrometry", ":"), ("", style.PALETTE[0], "all three", "-")):
    d = joint(tag); H = gaussian_filter(np.histogram2d(d["d_M12"], d["d_m3"], [bx, by])[0], 1.3); s = np.sort(H.ravel())[::-1]; cs = s.cumsum()/s.sum(); lv = [s[np.searchsorted(cs, p)] for p in (.95, .68)]
    xc, yc = (bx[1:] + bx[:-1])/2, (by[1:] + by[:-1])/2
    if tag == "": ax.contourf(xc, yc, H.T, [*lv, H.max()], colors=[c], alpha=.25)
    ax.contour(xc, yc, H.T, lv, colors=[c], linewidths=[.7, 1.2], linestyles=ls); ax.plot([], [], ls, color=c, lw=1.2, label=lab)
import json  # noqa: E402
m = json.load(open(RES/"triple_spec_mass.json"))["M12"]; ax.errorbar(m[0], .78, xerr=[[m[2]], [m[1]]], fmt="s", ms=3.5, color=style.PALETTE[1], lw=1, capsize=2, label="inner orbit ($K_1 + K_2$)")
ax.legend(**style.LEGEND, loc="upper left"); ax.set_xlabel(r"Mass of the inner pair, $M_{12}$ ($M_\odot$)"); ax.set_ylabel(r"Mass of the third star, $m_3$ ($M_\odot$)"); ax.set_xlim(.8, 5); ax.set_ylim(.6, 3.4); style.save(fig, "masses")
