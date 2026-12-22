"""Roche-geometry light curves of a close binary with one spot and third light (numba).

Star 1 (the more massive) sits at x = 0, star 2 at x = 1, in units of the separation; q = M2/M1. Each surface is an
equipotential given by a fill-out in units of the potential range between L1 (0) and L2 (1): one shared fill-out > 0 is
a contact binary, negative values are detached. Fluxes: Planck at the band wavelength, linear limb darkening, von Zeipel
gravity darkening, one-bounce reflection from a point companion. Eclipses: ray against the companion's potential."""
import numba as nb
import numpy as np


@nb.njit(cache=True)
def omega(x, y, z, q):
    return 1/np.sqrt(x*x + y*y + z*z) + q*(1/np.sqrt((1 - x)**2 + y*y + z*z) - x) + .5*(1 + q)*(x*x + y*y)


@nb.njit(cache=True)
def grad(x, y, z, q):
    r3 = (x*x + y*y + z*z)**-1.5; s3 = ((1 - x)**2 + y*y + z*z)**-1.5
    return -x*r3 + q*((1 - x)*s3 - 1) + (1 + q)*x, -y*r3 - q*y*s3 + (1 + q)*y, -z*r3 - q*z*s3


@nb.njit(cache=True)
def lagrange(q):
    a, b = 1e-3, 1 - 1e-3
    for _ in range(60):
        m = .5*(a + b)
        if grad(m, 0., 0., q)[0] < 0: a = m
        else: b = m
    x1 = .5*(a + b); a, b = 1 + 1e-3, 2.5
    for _ in range(60):
        m = .5*(a + b)
        if grad(m, 0., 0., q)[0] < 0: a = m
        else: b = m
    return x1, omega(x1, 0., 0., q), omega(.5*(a + b), 0., 0., q)


@nb.njit(cache=True)
def surface(q, om, star, xl, nth):
    """Surface elements of one star: positions, normals, area x cosine weight, local gravity."""
    out = np.empty((nth*2*nth, 8)); k = 0; x0 = 0. if star == 1 else 1.
    for i in range(nth):
        th = (i + .5)*np.pi/nth; nph = max(6, int(2*nth*np.sin(th))); dA = np.pi/nth*2*np.pi/nph*np.sin(th)
        for j in range(nph):
            ph = (j + .5)*2*np.pi/nph; dx, dy, dz = np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)
            rmax = .95
            if star == 1 and dx > 0: rmax = min(rmax, xl/dx)
            if star == 2 and dx < 0: rmax = min(rmax, (1 - xl)/-dx)
            a, b = .02, .02
            while b < rmax and omega(x0 + b*dx, b*dy, b*dz, q) > om: a = b; b += .01
            if b >= rmax:
                b = rmax
                if omega(x0 + b*dx, b*dy, b*dz, q) > om: continue            # open neck
            for _ in range(24):
                m = .5*(a + b)
                if omega(x0 + m*dx, m*dy, m*dz, q) > om: a = m
                else: b = m
            r = .5*(a + b); x, y, z = x0 + r*dx, r*dy, r*dz; g = grad(x, y, z, q); gn = np.sqrt(g[0]**2 + g[1]**2 + g[2]**2)
            nx, ny, nz = -g[0]/gn, -g[1]/gn, -g[2]/gn; c = nx*dx + ny*dy + nz*dz
            out[k] = np.array([x, y, z, nx, ny, nz, r*r*dA/max(c, .1), gn]); k += 1
    return out[:k]


@nb.njit(cache=True)
def hidden(x, y, z, sx, sy, sz, q, om, star, rmin, rmax):
    """Is the point (on the other star) behind this star, looking along s?"""
    cx = 0. if star == 1 else 1.; dx, dy, dz = cx - x, -y, -z; l0 = dx*sx + dy*sy + dz*sz
    if l0 <= 0: return False
    b2 = dx*dx + dy*dy + dz*dz - l0*l0
    if b2 > rmax*rmax: return False
    if b2 < rmin*rmin: return True
    w = np.sqrt(rmax*rmax - b2)
    for k in range(-6, 7):
        l = max(l0 + w*k/6.5, 1e-3)
        if omega(x + l*sx, y + l*sy, z + l*sz, q) > om and (x + l*sx - cx)**2 + (y + l*sy)**2 + (z + l*sz)**2 < rmax*rmax: return True
    return False


@nb.njit(cache=True)
def planck(T, lam):
    return 1/(np.exp(14387.77/(lam*T)) - 1)


@nb.njit(cache=True)
def light(phase, q, inc, f1, f2, T1, T2, g1, g2, A1, A2, u1, u2, lam, spot_star, slon, slat, srad, stf, nth):
    """Unnormalised pair flux at each phase, and the volume-equivalent radii."""
    xl, o1, o2 = lagrange(q); S1 = surface(q, o1 + f1*(o2 - o1), 1, xl, nth); S2 = surface(q, o1 + f2*(o2 - o1), 2, xl, nth)
    oms = (o1 + f1*(o2 - o1), o1 + f2*(o2 - o1)); F = []; ex = np.empty((2, 2)); rad = np.empty(2); Ls = np.empty(2)
    for s, S, T, g in ((0, S1, T1, g1), (1, S2, T2, g2)):
        d = np.sqrt((S[:, 0] - s)**2 + S[:, 1]**2 + S[:, 2]**2); ex[s, 0] = d.min()*.995; ex[s, 1] = d.max()
        c = ((S[:, 0] - s)*S[:, 3] + S[:, 1]*S[:, 4] + S[:, 2]*S[:, 5]); rad[s] = ((c*S[:, 6]).sum()/(4*np.pi))**(1/3)
        gm = (S[:, 7]*S[:, 6]).sum()/S[:, 6].sum(); Tl = T*(S[:, 7]/gm)**g; Ls[s] = (Tl**4*S[:, 6]).sum()/np.pi; F.append(Tl)
    for s, S, A in ((0, S1, A1), (1, S2, A2)):
        for k in range(len(S)):
            ox = (1. - s) - S[k, 0]; d2 = ox*ox + S[k, 1]**2 + S[k, 2]**2; mu = (ox*S[k, 3] - S[k, 1]*S[k, 4] - S[k, 2]*S[k, 5])/np.sqrt(d2)
            if mu > 0: F[s][k] = (F[s][k]**4 + A*Ls[1 - s]*mu/(4*d2))**.25
            if s + 1 == spot_star:
                dx, dy, dz = S[k, 0] - s, S[k, 1], S[k, 2]; r = np.sqrt(dx*dx + dy*dy + dz*dz)
                c = (dx*np.cos(slon)*np.cos(slat) + dy*np.sin(slon)*np.cos(slat) + dz*np.sin(slat))/r
                F[s][k] *= 1 + (stf - 1)/(1 + np.exp((np.arccos(min(1., max(-1., c))) - srad)/.05))
    out = np.zeros((len(phase), 2))
    for j in range(len(phase)):
        a = 2*np.pi*phase[j]; sx, sy, sz = np.sin(inc)*np.cos(a), -np.sin(inc)*np.sin(a), np.cos(inc)     # star 2 in front at phase 0
        for s, S, u in ((0, S1, u1), (1, S2, u2)):
            for k in range(len(S)):
                mu = S[k, 3]*sx + S[k, 4]*sy + S[k, 5]*sz
                if mu <= 0: continue
                if hidden(S[k, 0], S[k, 1], S[k, 2], sx, sy, sz, q, oms[1 - s], 2 - s, ex[1 - s, 0], ex[1 - s, 1]): continue
                out[j, s] += mu*S[k, 6]*planck(F[s][k], lam)*(1 - u*(1 - mu))/(1 - u/3)
    return out, rad
