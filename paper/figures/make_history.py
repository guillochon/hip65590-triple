"""Proposed history of the system in five stages: the pair (Roche geometry, to scale) above the outer orbit (face-on, to scale)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import style
from common_fig import RES
from matplotlib.patches import Circle, FancyArrowPatch
from scipy.ndimage import label

H, G, O = (json.loads((RES/f"{k}.json").read_text()) for k in ("history", "derived", "outer_history")); J = np.load(RES/"joint.npz"); md = lambda k: float(np.median(J[k]))  # noqa: E731, E741
MD0, MA0, P0, dM = H["initial mass of the smaller star"][0], H["initial mass of the larger star, 66% lost"][0], H["period at first overflow (d)"][0], H["mass lost from the pair"][0]; MD, MA = G["M2"][0], G["M1"][0]
a0, a1 = (P0/.1159)**(2/3)*(MD0 + MA0)**(1/3), G["a_in_rsun"][0]; e, A1, A0 = md("d_e"), md("d_a_au"), O[f"a before, {dM:.2f} (au)"][0]; m3 = md("d_m3"); YR1, YR0 = md("d_P3")/365.25, O[f"P before, {dM:.2f} (yr)"][0]
CD, CA, C3, GAS = style.PALETTE[2], style.PALETTE[0], style.PALETTE[1], style.PALETTE[4]; print("a of the pair %.2f -> %.2f Rsun; outer %.2f -> %.2f au; angular momentum lost %.2f" % (a0, a1, A0, A1, 1 - 1/H["  J then / J now, evolved scenario"][0]))
rz = lambda m: 1.6*(m/2)**.75                                                       # noqa: E731   rough zero-age radius (Rsun), sketch only


def roche(ax, x0, a, md_, ma, fd=None, fa=None, fill=None, **k):
    """Stars in the orbital plane, donor on the left. fd, fa: radii (Rsun) of round-lobed stars; None fills the Roche lobe; fill: contact fill-out."""
    q = ma/md_; g = np.linspace(-1.2, 2.4, 1441); y = np.linspace(-1.2, 1.2, 961); X, Y = np.meshgrid(g, y); r1, r2 = np.hypot(X, Y), np.hypot(X - 1, Y)
    pot = lambda x, y: 1/np.maximum(np.hypot(x, y), 1e-3) + q*(1/np.maximum(np.hypot(x - 1, y), 1e-3) - x) + .5*(1 + q)*(x*x + y*y)      # noqa: E731
    s = np.linspace(.02, .98, 9601); l1 = s[pot(s, 0*s).argmin()]; o1 = pot(l1, 0.); s = np.linspace(-1.2, -.3, 9001) if md_ < ma else np.linspace(1.3, 2.4, 9001); o2 = pot(s, 0*s).min(); Z = pot(X, Y); rc = (r1 < 1.05)*(X < l1), (r2 < 1.05)*(X >= l1)
    near = (X > -.75)*(X < 1.75)*(np.abs(Y) < .75)
    for m, r, c in ((rc[0], fd, CD), (rc[1], fa, CA)):
        if r: ax.add_patch(Circle((x0 + a*(0 if c == CD else 1), 0), r, fc=c, ec="none", zorder=3)); continue
        lv = o1 if fill is None else o1 - fill*(o1 - o2); k = label(Z >= lv)[0]; k = k == k[480, np.searchsorted(g, 0 if c == CD else 1)]       # the part that holds the star, not the far outside
        ax.contourf(x0 + a*X, a*Y, np.where(m & near & k, Z, -1), [lv, 1e9], colors=[c], zorder=3)
    if fill is None: ax.contour(x0 + a*X, a*Y, np.where(near, Z, np.nan), [o1], colors=[style.MUTED], linewidths=.6, linestyles="--", zorder=2)
    return x0 + a*l1


def arrow(ax, p, q, c=GAS, rad=0., lw=1.): ax.add_patch(FancyArrowPatch(p, q, connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=6, color=c, lw=lw, zorder=5, shrinkA=0, shrinkB=0))


style.apply(); fig, ax = plt.subplots(2, 5, figsize=(style.PAGE, 2.95), gridspec_kw=dict(height_ratios=[1, .74], wspace=.04, hspace=.02, left=.005, right=.995, top=.87, bottom=.01)); W, h = 6.4, 5.
T = [("1. Formation", "birth"), ("2. First overflow", "about 1 Gyr"), ("3. Mass loss", ""), ("4. Contact binary", "now"), ("5. Possible ends", "future")]
for i, (b, o) in enumerate(ax.T):
    b.set_xlim(-W, W); b.set_ylim(-h, h); o.set_xlim(-4.6, 4.6); o.set_ylim(-3.2, 2.7)
    for x in (b, o): x.set_aspect("equal"); x.axis("off")
    b.text(0, h + .5, T[i][0], ha="center", va="bottom", fontsize=style.FONT_SIZE, fontweight="bold")
tx = lambda x, y, s, c=style.INK, **k: x.text(*y, s, color=c, ha=k.pop("ha", "center"), va=k.pop("va", "center"), fontsize=style.LABEL_SIZE, **k)  # noqa: E731
b = ax[0]; x0 = -a0/2; s = r"$\,M_\odot$"
roche(b[0], x0, a0, MD0, MA0, rz(MD0), rz(MA0)); tx(b[0], (x0, 3.5), f"{MD0:.1f}{s}", CD); tx(b[0], (-x0, 3.5), f"{MA0:.1f}{s}", CA); tx(b[0], (0, -4.4), "two detached stars")
roche(b[1], x0, a0, MD0, MA0, None, 1.15*rz(MA0)); arrow(b[1], (x0 + 3.5, .05), (-x0 - 1.5, -.75), rad=.25); tx(b[1], (x0, 3.5), f"{MD0:.1f}{s}", CD); tx(b[1], (-x0, 3.5), f"{MA0:.1f}{s}", CA); tx(b[1], (0, -4.4), f"$P \\approx {P0:.0f}$ d")
mm, ma = (MD0 + MD)/2, (MA0 + MA)/2; am = np.sqrt(a0*a1); roche(b[2], -am/2, am, mm, ma, fill=.15)
for y in (1, -1): arrow(b[2], (-1.2, 2.2*y), (-4.9, 3.2*y), rad=.25*y); arrow(b[2], (1.4, 2.2*y), (4.9, 3.2*y), rad=-.25*y)
tx(b[2], (0, 3.9), f"{dM:.1f}{s} lost", "#9a6a00"); tx(b[2], (0, -4.4), "mass ratio reverses")
roche(b[3], -a1/2, a1, MD, MA, fill=G["fillout"][0]); tx(b[3], (-a1/2 - .6, 3.5), f"{MD:.2f}{s}", CD); tx(b[3], (a1/2 + .6, 3.5), f"{MA:.1f}{s}", CA); tx(b[3], (0, -4.4), "$P = 0.49$ d")
b[4].add_patch(Circle((-3.1, 2.3), 2.1, fc=CA, ec=CD, lw=1.5, zorder=3)); tx(b[4], (-.4, 2.3), "merger into\none star", ha="left"); tx(b[4], (-5.4, -.55), "or", style.MUTED, style="italic")
b[4].add_patch(Circle((-2.1, -2.3), G["R1"][0], fc=CA, ec="none", zorder=3)); b[4].plot([-5.4], [-2.3], "o", ms=2.6, color=CD, zorder=4); tx(b[4], (.4, -2.3), "A star and\nhelium white\ndwarf", ha="left")
b[0].plot([-1.5, 1.5], [-5.6, -5.6], color=style.INK, lw=1, clip_on=False); b[0].text(1.9, -5.6, r"$3\,R_\odot$", fontsize=style.LABEL_SIZE, va="center")
E = np.linspace(0, 2*np.pi, 400); f = A1*e; el = lambda a, E: (f + a*(np.cos(E) - e), a*np.sqrt(1 - e*e)*np.sin(E))      # noqa: E731   the pair stays at x = f
for i, o in enumerate(ax[1]):
    a = [A0, A0, (A0 + A1)/2, A1, A1][i]
    if i >= 2: o.plot(*el(A0, E), color=C3, lw=.6, ls=":", zorder=1)
    o.plot(*el(a, E), color=C3, lw=1); o.plot(*el(a, 2.35), "o", ms=5, color=C3, zorder=4)
    if i < 4: o.plot([f - .13], [0], "o", ms=[3.4, 3.4, 3, 2, 0][i], color=CD, zorder=4); o.plot([f + .13], [0], "o", ms=[2.8, 2.8, 3.1, 3.4, 0][i], color=CA, zorder=3)
    else: o.plot([f], [0], "o", ms=3.4, color=CA, zorder=4)
    tx(o, (f - a*e - .4, 0), [f"{A0:.1f} au\n{YR0:.1f} yr", f"{A0:.1f} au\n{YR0:.1f} yr", "orbit widens", f"{A1:.1f} au\n{YR1:.1f} yr", ""][i])
u = el(A0, 2.35); tx(ax[1, 0], (u[0] - 1.1, u[1] + .85), f"{m3:.1f}{s}", C3); ax[1, 0].plot([-.5, .5], [-2.95, -2.95], color=style.INK, lw=1); ax[1, 0].text(.75, -2.95, "1 au", fontsize=style.LABEL_SIZE, va="center")
fig.canvas.draw(); y = .955; fig.add_artist(FancyArrowPatch((.03, y), (.985, y), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=8, color=style.MUTED, lw=.8))
for i, (_, t) in enumerate(T):
    p = ax[0, i].get_position(); x = (p.x0 + p.x1)/2
    if t: fig.text(x, y, t, ha="center", va="center", fontsize=style.LABEL_SIZE, color=style.INK, bbox=dict(facecolor="white", edgecolor="none", pad=2), zorder=9)
fig.savefig(style.HERE/"history.png", dpi=200); style.save(fig, "history")
