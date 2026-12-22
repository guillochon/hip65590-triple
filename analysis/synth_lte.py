"""Small LTE synthesis of 846-870 nm spectra: gray hydrostatic atmosphere, H- and H continuum opacity, Voigt lines from Kurucz's list.
Good to about 0.2 dex for weak lines (synth_test.py); no departures from LTE and no Paschen lines. Solar composition of Asplund et al. (2009)."""
import numpy as np
from common import ROOT
from scipy.special import wofz

K, KE, C, ME = 1.380649e-16, 8.617333e-5, 2.99792458e10, 9.10938e-28
SUN = {6: 8.43, 7: 7.83, 8: 8.69, 12: 7.60, 13: 6.45, 14: 7.51, 16: 7.12, 20: 6.34, 21: 3.15, 22: 4.95, 23: 3.93, 24: 5.64, 25: 5.43, 26: 7.50, 27: 4.99, 28: 6.22}
CHI = {6: (11.26, 24.38), 7: (14.53, 29.60), 8: (13.62, 35.12), 12: (7.65, 15.04), 13: (5.99, 18.83), 14: (8.15, 16.35), 16: (10.36, 23.34), 20: (6.11, 11.87), 21: (6.56, 12.80), 22: (6.83, 13.58), 23: (6.75, 14.62), 24: (6.77, 16.49), 25: (7.43, 15.64), 26: (7.90, 16.19), 27: (7.88, 17.08), 28: (7.64, 18.17)}
U = {6: (9.5, 6.), 7: (4.6, 9.), 8: (9., 4.2), 12: (1.1, 2.), 13: (5.9, 1.05), 14: (10., 5.8), 16: (8.6, 4.3), 20: (1.5, 2.4), 21: (14., 24.), 22: (38., 60.), 23: (60., 50.), 24: (13., 8.), 25: (7.5, 8.2), 26: (33., 47.), 27: (39., 33.), 28: (31., 12.)}   # near 7000 K
A = {1: 1.00784, 6: 12, 7: 14, 8: 16, 12: 24.3, 13: 27, 14: 28.1, 16: 32.1, 20: 40.1, 21: 45, 22: 47.9, 23: 50.9, 24: 52, 25: 54.9, 26: 55.8, 27: 58.9, 28: 58.7}
LN = np.loadtxt(ROOT/"data/lines/kurucz_846_870.txt"); saha = lambda T, chi, r, pe: .6665*r*T**2.5*10**(-5040/T*chi)/pe   # noqa: E731   N+/N


def cont(T, pe, lam=8580.):
    """Opacity per H nucleus (cm2) at lam (Angstrom), Gray (2005) fits."""
    t = 5040/T; L = np.log10(lam); xp = saha(T, 13.598, .5, pe); n0 = 1/(1 + xp)
    a = np.polyval([2.78701e-23, -1.39568e-18, 3.23992e-14, -4.40524e-10, 2.64243e-6, -1.18267e-5, 1.99654], lam)*1e-18
    bf = 4.158e-10*a*pe*t**2.5*10**(.754*t); f0, f1 = -2.2763 - 1.6850*L + .76661*L**2 - .053346*L**3, 15.2827 - 9.2846*L + 1.99381*L**2 - .142631*L**3
    f2 = -197.789 + 190.266*L - 67.9775*L**2 + 10.6913*L**3 - .625151*L**4; ff = 1e-26*pe*10**(f0 + f1*np.log10(t) + f2*np.log10(t)**2); st = 1 - 10**(-t*12398.4/lam)
    m0 = int(np.sqrt(lam/911.75)) + 1; chi = lambda m: 13.598*(1 - 1/m**2); h = sum(10**(-t*chi(m))/m**3 for m in (m0, m0 + 1, m0 + 2)) + .4343/(2*t*13.598)*(10**(-t*chi(m0 + 3)) - 10**(-t*13.598)) + .4343/(2*t*13.598)*10**(-t*13.598)   # noqa: E731
    return n0*((bf + 1.0449e-26*lam**3*h)*st + ff) + 6.65e-25*xp/(1 + xp)


OPR = 1.5                                                                 # Rosseland over 858 nm opacity; 1 to 2 is the range allowed by synth_test.py


def atmosphere(Teff, logg, mh=0., opr=None):
    tau = np.logspace(-5, 1.6, 90); tr = tau*(opr or OPR); T = Teff*(.75*(tr + .5 + .2*(1 - np.exp(-2*tr))))**.25; P = np.empty_like(tau); Pe = np.empty_like(tau)

    def elec(T, P):
        lo, hi = 1e-6*P, .5*P                                              # bisection on the electron pressure
        for _ in range(60):
            pe = np.sqrt(lo*hi); q = saha(T, 13.598, .5, pe); e = q/(1 + q) + sum(10**(SUN[z] - 12 + mh)*(s := saha(T, CHI[z][0], U[z][1]/U[z][0], pe))/(1 + s) for z in (12, 14, 26)); f = (P - pe)/1.085*e
            lo, hi = (pe, hi) if f > pe else (lo, pe)
        return pe
    k = lambda T, P: (cont(T, (pe := elec(T, P)))/2.27e-24, pe); P[0] = 10.   # noqa: E731   per gram; 1.36 u per H nucleus
    for _ in range(30): P[0] = 10**logg*tau[0]/k(T[0], P[0])[0]
    Pe[0] = k(T[0], P[0])[1]
    for i in range(1, len(tau)):
        dt = tau[i] - tau[i - 1]; a = 10**logg/k(T[i - 1], P[i - 1])[0]; b = 10**logg/k(T[i], P[i - 1] + a*dt)[0]; P[i] = P[i - 1] + .5*(a + b)*dt; Pe[i] = k(T[i], P[i])[1]
    return tau, T, P, Pe, np.array([cont(t, p) for t, p in zip(T, Pe, strict=True)])


def opacity(x, atm, vt=3., keep=None, min_depth=1e-4):
    """Line over continuum opacity by atomic number at vacuum wavelengths x (nm), solar abundances; it scales with the abundance."""
    tau, T, P, Pe, kc = atm; nH = (P - Pe)/K/T/1.085; f = {}; th = 5040/T
    for w, gf, el, ex, gr, _, g6 in LN:
        z, ion = int(el), int(round((el % 1)*100))
        if keep is not None and z not in keep: continue
        r1, r2 = saha(T, CHI[z][0], U[z][1]/U[z][0], Pe), saha(T, CHI[z][1], 1., Pe); fr = np.array([np.ones_like(T), r1][ion])/(1 + r1*(1 + r2))
        l0 = w*(1 + 2.745e-4); s = 10**(gf + SUN[z] - 12)*10**(-th*ex)*fr/U[z][ion]*.026540*(1 - np.exp(-1.43878e7/l0/T))
        dv = np.sqrt(2*K*T/(A[z]*1.6605e-24) + (vt*1e5)**2); dn = dv/(l0*1e-7)
        if (s/dn/1.772/kc)[(tau > .05) & (tau < 1)].max() < min_depth: continue
        gam = (10**gr if gr else 2e8) + 10**(g6 if g6 else -7.6)*nH*(T/1e4)**.3; m = np.abs(x - l0) < (3. if z == 20 and ex < 2 else .5)
        u = -(x[m] - l0)/l0*C/(l0*1e-7)*(l0/x[m]); f.setdefault(z, np.zeros((len(tau), len(x))))[:, m] += (s/dn/1.7725/kc)[:, None]*wofz(u[None]/dn[:, None] + 1j*(gam/4/np.pi/dn)[:, None]).real
    return f


def emerge(x, atm, op, ab, fwhm=0.):
    """Normalized flux for abundance offsets ab (dex, by atomic number; 'all' is the default) and a Gaussian broadening (km/s)."""
    tau, T = atm[:2]; f = sum(10**ab.get(z, ab.get("all", 0.))*o for z, o in op.items())
    B = 1/(np.exp(1.43878e7/858./T) - 1); g = lambda f: np.concatenate([(1 + f[:1])*tau[0], (1 + f[:1])*tau[0] + np.cumsum(.5*(2 + f[1:] + f[:-1])*np.diff(tau)[:, None], 0)])   # noqa: E731
    mu, wt = np.array([.1127, .5, .8873]), np.array([5, 8, 5])/18

    def flux(f):
        t = g(f); F = 0.
        for m, w in zip(mu, wt, strict=True):
            e = np.exp(-t/m); F = F + w*m*((.5*(B[1:] + B[:-1]))[:, None]*(e[:-1] - e[1:])).sum(0) + w*m*(B[0]*(1 - e[0]) + B[-1]*e[-1])
        return F
    y = flux(f)/flux(np.zeros((len(tau), 1)))
    if fwhm:
        v = np.log(x/x[0])*C/1e5; d = v[1] - v[0]; k = np.exp(-.5*(np.arange(-150, 151)*d/(fwhm/2.3548))**2); y = 1 - np.convolve(1 - y, k/k.sum(), "same")
    return y


def spectrum(x, atm, ab, vt=3., fwhm=0., keep=None): return emerge(x, atm, opacity(x, atm, vt, keep), ab, fwhm)


if __name__ == "__main__":
    x = 846.*np.exp(np.arange(0, np.log(870/846.), 1.2/C*1e5)); ew = lambda y, c, h=.03: np.trapezoid((1 - y)[abs(x - c) < h], x[abs(x - c) < h])*1e4  # noqa: E731
    s = atmosphere(5772, 4.438); print("Sun: P at tau 1 %.2e, Pe %.1f" % (np.interp(1, s[0], s[2]), np.interp(1, s[0], s[3])))
    for nm, z, c in (("Fe I 8688.6", 26, 869.101), ("Fe I 8611.8", 26, 861.417), ("Si I 8648.5", 14, 865.084), ("N I 8683.4", 7, 868.579), ("S I 8680.4", 16, 868.279)): print(nm, "Sun %.0f mA, third star %.0f, larger star %.0f" % tuple(ew(spectrum(x, atmosphere(T, g), {}, vt, keep=(z,)), c) for T, g, vt in ((5772, 4.438, 1.), (7600, 4.2, 3.), (8000, 4.16, 3.))))
