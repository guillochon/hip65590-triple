"""Write the paper's tables from the results files: paper/tab_orbit.tex, paper/tab_tests.tex, paper/tab_inner.tex."""
import json

import numpy as np
from common import RES, ROOT
D = np.load(RES/"joint.npz"); J = json.load(open(RES/"derived.json"))


def pm(x, n):
    l, h, u = np.percentile(x, [16, 50, 84]); a, b = f"{u-h:.{n}f}", f"{h-l:.{n}f}"
    return f"${h:.{n}f} \\pm {a}$" if a == b else f"${h:.{n}f}^{{+{a}}}_{{-{b}}}$"


def jm(k, n):
    h, u, l = J[k]; a, b = f"{u:.{n}f}", f"{l:.{n}f}"; return f"${h:.{n}f} \\pm {a}$" if a == b else f"${h:.{n}f}^{{+{a}}}_{{-{b}}}$"


def table(name, cap, lab, cols, head, rows, note=""):
    body = "\n".join(r if r.startswith("\\") else r + r" \\" for r in rows)
    open(ROOT/"paper"/f"{name}.tex", "w", newline="\n").write(f"% written by analysis/make_tables.py\n\\begin{{table}}\n\\centering\n\\caption{{{cap}}}\n\\label{{{lab}}}\n\\begin{{tabular}}{{{cols}}}\n\\toprule\n{head} \\\\\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\n{note}\\end{{table}}\n")


g = lambda k, n: pm(D["d_" + k], n)      # noqa: E731
table("tab_orbit", "Outer orbit and masses from the joint fit. Values are medians and 68 per cent credible intervals.", "tab:orbit", "lc", "Quantity & Value", [
    f"Period $P_3$ (d) & {g('P3', 1)}", f"Eccentricity $e_3$ & {g('e', 3)}", f"Argument of periastron of the pair (deg) & {g('omega_deg', 1)}", f"Periastron time (BJD $-$ 2450000) & {pm(D['d_tperi'] - 2450000, 1)}",
    f"Inclination $i_3$ (deg) & {g('inc', 1)}", f"Position angle of the node $\\Omega$ (deg) & {g('Omega', 1)}", f"$a_{{12}} \\sin i_3$ (au) & {g('a12sini', 3)}", f"$a_3 \\sin i_3$ (au) & {g('a3sini', 3)}",
    f"Systemic velocity (km s$^{{-1}}$) & {g('gamma', 1)}", f"Light fraction of the third star $\\beta$ & {g('beta', 3)}", f"Parallax (mas) & {g('plx', 3)}", "\\midrule",
    f"Semimajor axis $a$ (au) & {g('a_au', 2)}", f"Mass of the pair $M_{{12}}$ (\\Msun) & {g('M12', 2)}", f"Mass of the third star $m_3$ (\\Msun) & {g('m3', 2)}", f"Total mass (\\Msun) & {g('M', 2)}", f"Periastron distance (au) & {g('peri_au', 2)}"])
rows = []
for lab, t in (("Adopted fit", ""), ("No timings", "_va"), ("No velocities", "_ta"), ("No astrometry$^a$", "_tv"), ("Primary minima only", "_pri"), ("Gaia pipeline velocities", "_gaiarv"), ("Velocity filter 25 km s$^{-1}$", "_rv25"), ("Velocity filter 60 km s$^{-1}$", "_rv60"), ("All CCDs, flags ignored", "_sm"), ("Free angular scale", "_orbplx"), ("Asymmetry-dependent times", "_asym"), ("Third star as variable as $G$ allows", "_star3")):
    d = np.load(RES/f"joint{t}.npz"); f = lambda k, n: pm(d["d_" + k], n)      # noqa: B023,E731
    rows.append(f"{lab} & {f('a12sini', 2)} & {f('a3sini', 2)} & " + ("\\nodata & \\nodata & \\nodata" if t == "_tv" else f"{f('beta', 3)} & {f('M12', 2)} & {f('m3', 2)}"))
B = json.load(open(RES/"beta_route.json")); jb = lambda k, n: (lambda h, u, l: f"${h:.{n}f}^{{+{u:.{n}f}}}_{{-{l:.{n}f}}}$")(*B[k])      # noqa: E731
rows.insert(3, f"No velocities, TESS third light & {pm(np.load(RES/'joint_ta.npz')['d_a12sini'], 2)} & {jb('a3sini', 2)} & ${B['l3'][0]:.2f} \\pm {B['l3'][1]:.2f}$ & {jb('M12', 2)} & {jb('m3', 2)}")
table("tab_tests", "Joint fit with subsets of the data and with other choices in the reduction or the model.", "tab:tests", "lccccc", r"Fit & $a_{12}\sin i_3$ (au) & $a_3 \sin i_3$ (au) & $\beta$ & $M_{12}$ (\Msun) & $m_3$ (\Msun)", rows, "\\par\\smallskip\n{\\footnotesize $^a$ Without astrometry the inclination is unknown, so only the projected axes follow.}\n")
s = (ROOT/"paper"/"tab_tests.tex").read_text().replace("{table}", "{table*}"); (ROOT/"paper"/"tab_tests.tex").write_text(s, newline="\n")
C = {k: np.load(RES/f"lc_contact_s{k}_sp1.npz") for k in (91, 46)}; ix = {n: k for k, n in enumerate(C[91]["names"])}
two = lambda f, n: " & ".join(pm(f(C[k]), n) for k in (91, 46))      # noqa: E731
c = lambda n: (lambda d: d["chain"][:, ix[n]])      # noqa: E731
table("tab_inner", "The inner pair. Upper part: contact model of the two TESS sectors. Lower part: absolute dimensions from both sectors and $M_{12}$ of Table~\\ref{tab:orbit}.", "tab:inner", "lcc", "Quantity & Sector 91 & Sector 46", [
    f"Mass ratio $q$ & {two(c('q'), 3)}", f"Inclination $i_1$ (deg) & {two(lambda d: np.degrees(np.arccos(d['chain'][:, ix['cosi']])), 1)}", f"Fill-out & {two(c('f1'), 2)}", f"$T_2$ for $T_1 = 8000$~K (K) & {two(lambda d: d['chain'][:, ix['T2']], 0)}", f"Third light, TESS band & {two(c('l3'), 3)}",
    f"Spot longitude (deg) & {two(lambda d: np.degrees(d['chain'][:, ix['slon']]), 0)}", f"Spot radius (deg) & {two(lambda d: np.degrees(d['chain'][:, ix['srad']]), 0)}", f"Spot temperature ratio & {two(c('stf'), 3)}", "\\midrule",
    f"$M_1$, $M_2$ (\\Msun) & {jm('M1', 2)} & {jm('M2', 2)}", f"$R_1$, $R_2$ (\\Rsun) & {jm('R1', 2)} & {jm('R2', 2)}", f"$L_1$, $L_2$ (\\Lsun) & {jm('L1', 1)} & {jm('L2', 1)}", f"Separation (\\Rsun) & \\multicolumn{{2}}{{c}}{{{jm('a_in_rsun', 2)}}}"])
print((ROOT/"paper"/"tab_tests.tex").read_text())
