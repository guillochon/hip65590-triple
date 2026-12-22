"""Roche-geometry light curves of a close binary with one spot and third light (numba).

Star 1 (the more massive) sits at x = 0, star 2 at x = 1, in units of the separation; q = M2/M1. Each surface is an
equipotential given by a fill-out in units of the potential range between L1 (0) and L2 (1): one shared fill-out > 0 is
a contact binary, negative values are detached. Fluxes: Planck at the band wavelength, linear limb darkening, von Zeipel
gravity darkening, one-bounce reflection from a point companion. Eclipses: outline of the star in
front, traced on its potential."""
import numba as nb
import numpy as np


@nb.njit(cache=True, nogil=True)
def omega(x, y, z, q):
    return 1/np.sqrt(x*x + y*y + z*z) + q*(1/np.sqrt((1 - x)**2 + y*y + z*z) - x) + .5*(1 + q)*(x*x + y*y)


@nb.njit(cache=True, nogil=True)
def grad(x, y, z, q):
    r3 = (x*x + y*y + z*z)**-1.5; s3 = ((1 - x)**2 + y*y + z*z)**-1.5
    return -x*r3 + q*((1 - x)*s3 - 1) + (1 + q)*x, -y*r3 - q*y*s3 + (1 + q)*y, -z*r3 - q*z*s3


@nb.njit(cache=True, nogil=True)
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


@nb.njit(cache=True, nogil=True)
def surface(q, om, star, xl, nth):
    """Surface elements of one star: positions, normals, area x cosine weight, local gravity. The polar axis points at the companion, and each meridian
    starts at the edge of the neck in the plane x = xl, so that the grid follows the open end of a contact star. One quarter is computed and mirrored."""
    nq = int(round(.35*nth)); nph = 4*nq; out = np.empty((nth*nph, 8)); n = 0; x0, sg, d = (0., 1., xl) if star == 1 else (1., -1., 1 - xl)
    for j in range(nq):
        ph = (j + .5)*2*np.pi/nph; cp, sp = np.cos(ph), np.sin(ph); t0 = 0.
        if omega(xl, 0., 1e-9, q) > om:
            a, b = 0., .02
            while omega(xl, b*cp, b*sp, q) > om and b < 1: a = b; b += .02
            for _ in range(30):
                m = .5*(a + b)
                if omega(xl, m*cp, m*sp, q) > om: a = m
                else: b = m
            t0 = np.arctan2(.5*(a + b), d)
        dt = (np.pi - t0)/nth
        for i in range(nth):
            t = t0 + (i + .5)*dt; dx, dy, dz = sg*np.cos(t), np.sin(t)*cp, np.sin(t)*sp; rmax = min(.95, d/np.cos(t)) if np.cos(t) > 0 else .95; a, b = .02, .02
            while b < rmax and omega(x0 + b*dx, b*dy, b*dz, q) > om: a = b; b += .01
            b = min(b, rmax)
            for _ in range(24):
                m = .5*(a + b)
                if omega(x0 + m*dx, m*dy, m*dz, q) > om: a = m
                else: b = m
            r = .5*(a + b); x, y, z = x0 + r*dx, r*dy, r*dz; g = grad(x, y, z, q); gn = np.sqrt(g[0]**2 + g[1]**2 + g[2]**2)
            nx, ny, nz = -g[0]/gn, -g[1]/gn, -g[2]/gn; c = nx*dx + ny*dy + nz*dz
            w = r*r*np.sin(t)*dt*2*np.pi/nph/max(c, .05)
            for sy in (1, -1):
                for sz in (1, -1): out[n, 0], out[n, 1], out[n, 2], out[n, 3], out[n, 4], out[n, 5], out[n, 6], out[n, 7] = x, sy*y, sz*z, nx, sy*ny, sz*nz, w, gn; n += 1
    return out[:n]


NT = 40                                                                         # angles at which the outline of a star is traced


@nb.njit(cache=True, nogil=True)
def outline(sx, sy, sz, q, om, star, rmin, rmax, xl):
    """Outline on the sky of the part of a star on its side of the plane x = xl through L1, seen along s: distance from the star's center at NT angles.
    The outline is where the largest potential along the line of sight equals om; Newton steps inside a bracket find it. The angle runs from e1, across
    the projected orbital axis, to e2, along it."""
    cx = 0. if star == 1 else 1.; h = np.sqrt(sx*sx + sy*sy); ex, ey = -sy/h, sx/h; fx, fy, fz = -sz*ey, sz*ex, h; out = np.empty(NT); r = .5*(rmin + rmax)
    for t in range(NT):
        c, s = np.cos(2*np.pi*t/NT), np.sin(2*np.pi*t/NT); px, py, pz = c*ex + s*fx, c*ey + s*fy, s*fz; lo, hi = 0., rmax*1.001
        for _ in range(30):
            x0, y0, z0 = cx + r*px, r*py, r*pz; lm = (xl - x0)/sx; sg = 1. if (sx > 0) == (star == 2) else -1.      # the allowed side is sg*(l - lm) > 0
            d = np.sqrt(max(rmax*rmax*1.003 - r*r, 1e-8)); st = d/6.; best, lb = -1e9, 0.; cl = False
            for k in range(-6, 7):
                l = st*k; w = sg*(l - lm) < 0
                if w: l = lm
                if abs(l) > d*1.0001: continue
                v = omega(x0 + l*sx, y0 + l*sy, z0 + l*sz, q)
                if v > best: best, lb, cl = v, l, w
            if best < -1e8: hi = r; r = .5*(lo + hi); continue
            for _ in range(2):                                                  # refine the maximum with parabolas
                st *= .4; va, vb = omega(x0 + (lb - st)*sx, y0 + (lb - st)*sy, z0 + (lb - st)*sz, q), omega(x0 + (lb + st)*sx, y0 + (lb + st)*sy, z0 + (lb + st)*sz, q); cu = va + vb - 2*best
                if cu >= 0: continue
                l = lb + max(-2.5*st, min(2.5*st, .5*st*(va - vb)/cu)); w = sg*(l - lm) < 0
                if w: l = lm
                v = omega(x0 + l*sx, y0 + l*sy, z0 + l*sz, q)
                if v > best: best, lb, cl = v, l, w
            g = grad(x0 + lb*sx, y0 + lb*sy, z0 + lb*sz, q); dg = g[0]*px + g[1]*py + g[2]*pz
            if cl: dg -= (g[0]*sx + g[1]*sy + g[2]*sz)*px/sx                    # the point slides along the plane
            if best > om: lo = r
            else: hi = r
            n = r - (best - om)/dg if dg < 0 else -1.
            if not lo < n < hi: n = .5*(lo + hi)
            e = abs(n - r); r = n
            if e < 1e-5: break
        out[t] = r
        if t: r = max(rmin*.5, min(rmax, 2*r - out[t - 1]))                       # start the next angle from the last two
    return out


@nb.njit(cache=True, nogil=True)
def visible(e, sx, sy, sz, star, rmax, R):
    """Fraction of a surface element e of the other star that is seen outside the outline R of this star. The limb crosses the element as a straight line."""
    if (sx <= 0) == (star == 2): return 1.
    cx = 0. if star == 1 else 1.; h = np.sqrt(sx*sx + sy*sy); ex, ey = -sy/h, sx/h; fx, fy, fz = -sz*ey, sz*ex, h; dx = e[0] - cx; size = np.sqrt(e[6])
    a, b = dx*ex + e[1]*ey, dx*fx + e[1]*fy + e[2]*fz; r = np.sqrt(a*a + b*b)
    if r > rmax + size: return 1.
    t = (np.arctan2(b, a)/(2*np.pi)*NT) % NT; i = int(t); u = t - i; p0, p1, p2, p3 = R[(i - 1) % NT], R[i % NT], R[(i + 1) % NT], R[(i + 2) % NT]
    m = p1 + .5*u*(p2 - p0 + u*(2*p0 - 5*p1 + 4*p2 - p3 + u*(3*(p1 - p2) + p3 - p0)))
    if r > 1e-9: c = (a*(e[3]*ex + e[4]*ey) + b*(e[3]*fx + e[4]*fy + e[5]*fz))/r
    else: c = 0.
    return min(1., max(0., .5 + (r - m)/(size*np.sqrt(max(1 - c*c, 0.)) + 1e-9)))


@nb.njit(cache=True, nogil=True)
def planck(T, lam):
    return 1/(np.exp(14387.77/(lam*T)) - 1)


@nb.njit(cache=True, nogil=True, fastmath=True)
def disk(S, F, sx, sy, sz, sa, ca, si, ci, xb, u):
    """Flux of a star without eclipses and its first moments on the sky; S holds one quantity of the surface elements per row."""
    f, fx, fy = 0., 0., 0.; X, Y, Z, A, B, C, D = S[0], S[1], S[2], S[3], S[4], S[5], S[6]
    for k in range(len(X)):
        mu = A[k]*sx + B[k]*sy + C[k]*sz; mu = .5*(mu + abs(mu)); w = mu*D[k]*F[k]*(1 - u*(1 - mu)); f += w
        fx += w*((X[k] - xb)*sa + Y[k]*ca); fy += w*(Z[k]*si - ci*((X[k] - xb)*ca - Y[k]*sa))
    return np.array([f, fx, fy])


@nb.njit(cache=True, nogil=True)
def moments(phase, q, inc, f1, f2, T1, T2, g1, g2, A1, A2, u1, u2, lam, spot_star, slon, slat, srad, stf, nth):
    """Flux of each star at each phase with its first moments on the sky (across and along the projected orbital axis, from the barycenter), and the volume-equivalent radii."""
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
    for s, u in ((0, u1), (1, u2)):
        for k in range(len(F[s])): F[s][k] = planck(F[s][k], lam)/(1 - u/3)
    out = np.zeros((len(phase), 2, 3)); xb = q/(1 + q); C1, C2 = np.empty((8, len(S1))), np.empty((8, len(S2)))
    for i in range(8): C1[i], C2[i] = S1[:, i], S2[:, i]
    for j in range(len(phase)):
        a = 2*np.pi*phase[j]; sx, sy, sz = np.sin(inc)*np.cos(a), -np.sin(inc)*np.sin(a), np.cos(inc)     # star 2 in front at phase 0
        near = sx*sx > 1e-20 and np.sqrt(1 - sx*sx) < 1.05*(ex[0, 1] + ex[1, 1]); fr = 2 if sx > 0 else 1
        if near: R = outline(sx, sy, sz, q, oms[fr - 1], fr, ex[fr - 1, 0], ex[fr - 1, 1], xl)
        else: R = np.empty(NT)
        sa, ca, si, ci = np.sin(a), np.cos(a), np.sin(inc), np.cos(inc)
        for s, S, u in ((0, C1, u1), (1, C2, u2)):
            out[j, s] = disk(S, F[s], sx, sy, sz, sa, ca, si, ci, xb, u)
            if near and fr == 2 - s:                                            # take off what the star in front hides
                E = S1 if s == 0 else S2; lim = (ex[fr - 1, 1] + .12)**2; cx = 0. if fr == 1 else 1.
                for k in range(len(E)):
                    mu = E[k, 3]*sx + E[k, 4]*sy + E[k, 5]*sz
                    if mu <= 0: continue
                    dx = E[k, 0] - cx
                    if (dx*sa + E[k, 1]*ca)**2 + (E[k, 2]*si - ci*(dx*ca - E[k, 1]*sa))**2 > lim: continue
                    w = (1 - visible(E[k], sx, sy, sz, fr, ex[fr - 1, 1], R))*mu*E[k, 6]*F[s][k]*(1 - u*(1 - mu))
                    out[j, s, 0] -= w; out[j, s, 1] -= w*((E[k, 0] - xb)*sa + E[k, 1]*ca); out[j, s, 2] -= w*(E[k, 2]*si - ci*((E[k, 0] - xb)*ca - E[k, 1]*sa))
    return out, rad


def light(*args):
    """Unnormalised flux of each star at each phase, and the volume-equivalent radii."""
    m, rad = moments(*args); return m[:, :, 0], rad
