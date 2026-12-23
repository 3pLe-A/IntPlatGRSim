# SPDX-License-Identifier: GPL-3.0-or-later
"""Uniformly rotating relativistic stars in equilibrium (polytropes). Units G = c = M_sun = 1.

  ds^2 = -N^2 dt^2 + A^2 (dr^2 + r^2 dth^2) + B^2 r^2 sin^2 th (dphi - w dt)^2,  nu = ln N

The four field equations are those of Bonazzola, Gourgoulhon, Salgado & Marck (1993), in the form given in Gourgoulhon's
lectures (arXiv:1003.5015).  Each is a flat Laplace equation with a source; we expand in angle, solve every mode with its
Green function on a radial grid that reaches infinity, and iterate.
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.special import eval_legendre


@dataclass
class RotatingStar:
    x: np.ndarray            # radius / r_e, last point is infinity
    theta: np.ndarray        # Gauss nodes in (0, pi/2)
    N: np.ndarray            # [x, theta], like all fields
    A: np.ndarray
    B: np.ndarray
    omega: np.ndarray
    rest_density: np.ndarray
    pressure: np.ndarray
    r_e: float               # coordinate radius of the equator
    Omega: float             # angular velocity
    K: float
    Gamma: float
    M: float                 # gravitational mass (volume integral)
    M_inf: float             # the same from the far field: a check
    M0: float                # rest mass
    J: float
    R_e: float               # circumference of the equator / 2 pi
    T_W: float               # rotational / gravitational energy
    grv2: float              # virial identity, 0 for an exact solution
    iterations: int
    modes: dict = field(repr=False, default=None)


def _dlegendre(n, mu):
    """P_n'(mu)."""
    return n * (eval_legendre(n - 1, mu) - mu * eval_legendre(n, mu)) / (1 - mu**2) if n else 0 * mu


def rotating_star(rho_c, axis_ratio, K=100.0, Gamma=2.0, nr=601, nth=24, modes=9, tol=1e-10, maxit=3000, relax=0.7):
    """Star with central rest-mass density `rho_c` and ratio `axis_ratio` = r_pole / r_equator of coordinate radii."""
    s = np.linspace(0, 1, nr)
    assert nr % 2 == 1  # the equator, s = 1/2, is a grid point
    ie = nr // 2
    with np.errstate(divide="ignore"):
        x = s / (1 - s)
    xf = x[1:-1]  # without centre and infinity
    h = s[1]
    dxds = np.zeros(nr)
    dxds[:-1] = 1 / (1 - s[:-1]) ** 2
    w = h * dxds  # trapezoid; the integrands vanish at both ends
    gx, gw = np.polynomial.legendre.leggauss(nth)
    th, wt = np.pi / 4 * (gx + 1), np.pi / 4 * gw
    mu, sn = np.cos(th), np.sin(th)
    X = x[:-1, None]
    L = np.arange(modes)

    # angular bases: values, theta derivatives, projections; plus values at the pole and the equator
    e2, o1 = 2 * L, 2 * L + 1
    P = np.array([eval_legendre(n, mu) for n in e2])
    dP = np.array([-sn * _dlegendre(n, mu) for n in e2])
    prP = np.array([(2 * n + 1) for n in e2])[:, None] * P * sn * wt
    Q = np.array([_dlegendre(n, mu) for n in o1])               # P^1_n / sin(th)
    prQ = np.array([(2 * n + 1) / (n * (n + 1)) for n in o1])[:, None] * Q * sn * sn * wt
    d2 = np.array([(2 * mu * _dlegendre(n, mu) - n * (n + 1) * eval_legendre(n, mu)) / sn**2 for n in o1])
    dQ = -sn * d2
    F = np.array([np.sin(n * th) / sn for n in o1])
    dF = np.array([n * np.cos(n * th) / sn - np.sin(n * th) * mu / sn**2 for n in o1])
    prF = 4 / np.pi * np.array([np.sin(n * th) for n in o1]) * wt
    C = np.array([np.cos(n * th) for n in e2])
    dC = np.array([-n * np.sin(n * th) for n in e2])
    prC = 4 / np.pi * C * wt
    prC[0] /= 2
    Pe, Pp = np.array([eval_legendre(n, 0.0) for n in e2]), np.ones(modes)
    Fe, Qe = np.array([np.sin(n * np.pi / 2) for n in o1]), np.array([_dlegendre(n, 0.0) for n in o1])

    # radial solutions; sources are given times r^2 (in units of r_e), hence the measure dr'/r'
    X1, Y1 = xf[:, None], xf[None, :]
    lo, hi = np.minimum(X1, Y1), np.maximum(X1, Y1)
    q = lo / hi
    dl = w[1:-1] / xf  # d ln r
    G3 = np.array([-(q**n) * (Y1 / hi) / (2 * n + 1) * dl for n in e2])             # nu
    Gw = np.array([-(q**n) * (Y1 / hi) / X1 / (2 * n + 1) * dl for n in o1])        # w = W / (r sin)
    Gg = np.array([-(q**n) / X1 / (2 * n) * dl for n in o1])                        # NB - 1
    Gz = np.array([-(q**n) / (2 * n) * dl if n else np.log(hi) * dl for n in e2])   # ln A + nu

    def solve(G, S):  # S[mode, x] -> modes[mode, x] with centre by extrapolation (even in r) and 0 at infinity
        u = np.zeros((modes, nr))
        u[:, 1:-1] = np.einsum("lij,lj->li", G, S[:, 1:-1])
        u[0, 0] = (4 * u[0, 1] - u[0, 2]) / 3
        return u

    def dx(u):  # d/dx on the finite points
        d = np.empty_like(u[..., :-1])
        d[..., 1:] = (u[..., 2:] - u[..., :-2]) / (2 * h) if u.shape[-1] == nr else 0
        d[..., 0] = 0
        return d / dxds[:-1]

    n_poly = 1 / (Gamma - 1)
    Hc = np.log1p(Gamma * n_poly * K * rho_c ** (Gamma - 1))

    def matter(H):
        d = (np.expm1(np.maximum(H, 0)) / (Gamma * n_poly * K)) ** n_poly
        p = K * d**Gamma
        return d, p, d + n_poly * p

    # start from a sphere in a weak field
    un, uw, ug, uz = (np.zeros((modes, nr)) for _ in range(4))
    with np.errstate(divide="ignore", invalid="ignore"):
        un[0, :-1] = np.where(x[:-1] < 1, -0.2 * (3 - x[:-1] ** 2) / 2, -0.2 / np.maximum(x[:-1], 1))
    r_e, Om = 6.0, 0.0
    # go to flat stars in steps: far from the solution the iteration diverges
    steps = [q for q in (0.9, 0.8, 0.72, 0.66, 0.62, 0.59) if q > axis_ratio + 0.01] + [axis_ratio]
    axis_ratio = steps.pop(0)
    for it in range(1, maxit + 1):
        sp = axis_ratio / (1 + axis_ratio)
        nu_c = un[0, 0]
        nu_ax = Pp @ un
        j = int(np.clip(round(sp / h) - 2, 0, nr - 5))
        nu_p = np.polyval(np.polyfit(s[j:j + 5] - sp, nu_ax[j:j + 5], 4), 0.0)
        nu_e = Pe @ un[:, ie]
        scale = np.sqrt(Hc / (nu_p - nu_c))
        r_new = r_e * scale
        # the potentials grow as size^2: rescale them, so that the surface stays at the pole and the equator
        r_e, un, ug, uz = r_new, un * scale**2, ug * scale**2, uz * scale**2
        nu_c, nu_p, nu_e = nu_c * scale**2, nu_p * scale**2, nu_e * scale**2
        U2 = max(-np.expm1(-2 * (nu_e - nu_p)), 0.0) if axis_ratio < 1 else 0.0
        NBe = 1 + Fe @ ug[:, ie]
        Be = NBe / np.exp(nu_e)
        Om_new = Qe @ uw[:, ie] + np.sqrt(U2) * np.exp(nu_e) / (Be * r_new)
        Om = relax * Om_new + (1 - relax) * Om if it > 1 else Om_new

        nu, om, nb, ze = (u[:, :-1].T @ b for u, b in ((un, P), (uw, Q), (ug, F), (uz, C)))
        N, NB = np.exp(nu), 1 + nb
        B, A = NB / N, np.exp(ze - nu)
        U = np.clip(B * X * r_e * sn * (Om - om) / N, -0.99, 0.99)
        lnG = -0.5 * np.log1p(-U**2)
        H = np.where(x[:-1, None] <= 1 + 1e-12, Hc + nu_c - nu + lnG, 0.0)
        d, p, e = matter(np.minimum(H, Hc))
        G2 = np.exp(2 * lnG)
        E = G2 * (e + p) - p
        # derivatives with respect to x and theta / x, so products of gradients come times r_e^2
        with np.errstate(divide="ignore", invalid="ignore"):
            ix = np.where(X > 0, 1 / np.maximum(X, 1e-300), 0.0)
        dnx, dox, dgx = dx(un).T @ P, dx(uw).T @ Q, dx(ug).T @ F
        dnt, dot, dgt = un[:, :-1].T @ dP * ix, uw[:, :-1].T @ dQ * ix, ug[:, :-1].T @ dF * ix
        dbx, dbt = dgx / NB - dnx, dgt / NB - dnt  # ln B
        a2 = A**2 * (X * r_e) ** 2                                   # A^2 r^2
        o2 = (dox**2 + dot**2) * (B * X * r_e * sn / N) ** 2          # B^2 r^2 sin^2 / N^2 (dw)^2, times r_e^2
        S3 = 4 * np.pi * a2 * (E + 3 * p + (E + p) * U**2) + X**2 * (0.5 * o2 - dnx * (dnx + dbx) - dnt * (dnt + dbt))
        # W = w r sin: source / (r_e)  ->  w in 1/length
        Sw = (-16 * np.pi * N * a2 / B * (E + p) * U / r_e
              + X**3 * sn * (dox * (dnx - 3 * dbx) + dot * (dnt - 3 * dbt)))
        Sg = 16 * np.pi * NB * a2 * X * sn * p
        m2 = 8 * np.pi * a2 * (p + (E + p) * U**2)
        g2 = X**2 * (0.75 * o2 - dnx**2 - dnt**2)
        pad = lambda z: np.pad(z, ((0, 0), (0, 1)))
        S3l, Swl, Sgl = pad(prP @ S3.T), pad(prQ @ Sw.T), pad(prF @ Sg.T)
        m2l, g2l = pad(prC @ m2.T), pad(prC @ g2.T)
        Im, Ig = m2l[0, 1:-1] @ dl, g2l[0, 1:-1] @ dl
        lam = -Ig / Im if Im > 0 else 1.0
        new = [solve(G3, S3l), solve(Gw, Swl), solve(Gg, Sgl), solve(Gz, lam * m2l + g2l)]
        err = max(abs(new[0] - un).max(), abs(new[2] - ug).max(), abs(scale - 1), abs(new[1] - uw).max() * r_e)
        un, uw, ug, uz = (relax * a + (1 - relax) * b for a, b in zip(new, (un, uw, ug, uz)))
        if steps and err < 1e-3:
            axis_ratio = steps.pop(0)
        elif not steps and err < tol:
            break
    else:
        raise RuntimeError(f"no convergence after {maxit} iterations (error {err:.1e})")

    dV = 4 * np.pi * r_e**3 * (X**2 * w[:-1, None]) * (sn * wt)  # both hemispheres
    a2b = A**2 * B
    M = (a2b * (N * (E + 3 * p + (E + p) * U**2) + 2 * om * B * (E + p) * U * X * r_e * sn) * dV).sum()
    M0 = (a2b * d * np.sqrt(G2) * dV).sum()
    Mp = (a2b * e * np.sqrt(G2) * dV).sum()
    J = (a2b * B * (E + p) * U * X * r_e * sn * dV).sum()
    T = 0.5 * Om * J
    far = nr - 1 - nr // 50
    return RotatingStar(x, th, N, A, B, om, d, p, r_e, Om, K, Gamma, M, -un[0, far] * x[far] * r_e, M0, J, Be * r_e,
                        T / (Mp + T - M), lam - 1, it, dict(nu=un, omega=uw, NB=ug, zeta=uz, s=s))


def export_athenak(star, path, nth=97):
    """Write `star` as the table that `extern/athenak/rotating_star.cpp` reads: fields on a uniform (s, theta) grid."""
    from numpy.polynomial import legendre as leg

    s = star.modes["s"]
    nr, modes = s.size, star.modes["nu"].shape[0]
    th = np.linspace(0, np.pi / 2, nth)
    tt = np.where(th < 0.02, 0.02, th)  # sin(n th) / sin(th) near the axis by its even Taylor series
    mu, sn = np.cos(th), np.sin(th)
    o1, e2 = 2 * np.arange(modes) + 1, 2 * np.arange(modes)
    unit = lambda n: np.eye(n + 1)[n]
    P = np.array([leg.legval(mu, unit(n)) for n in e2])
    Q = np.array([leg.legval(mu, leg.legder(unit(n))) for n in o1])
    Q2 = np.array([leg.legval(mu, leg.legder(unit(n), 2)) for n in o1])
    F = np.array([np.where(th < 0.02, n * (1 - (n**2 - 1) * th**2 / 6), np.sin(n * tt) / np.sin(tt)) for n in o1])
    C = np.array([np.cos(n * th) for n in e2])
    m = star.modes
    nu, om, nb, ze = m["nu"].T @ P, m["omega"].T @ Q, 1 + m["NB"].T @ F, m["zeta"].T @ C
    lnB, lnA = np.log(nb) - nu, ze - nu
    lnA += (lnB - lnA)[:, :1]  # A = B on the axis, exactly
    r = star.r_e * star.x[:, None]
    h = s[1]
    with np.errstate(all="ignore"):
        diff = np.exp(2 * lnB) - np.exp(2 * lnA)
        c = diff / (r * sn) ** 2
        c[:, 0] = (15 * c[:, 1] - 6 * c[:, 2] + c[:, 3]) / 10  # even in theta
        dom = np.gradient(om, h, axis=0, edge_order=2) * (1 - s[:, None]) ** 2 / star.r_e
        a = dom / r                                             # d(omega)/dr / r
        b = -(m["omega"].T @ Q2) / r**2                         # d(omega)/dtheta / (r^2 sin(theta))
        B, N = np.exp(lnB), np.exp(nu)
        U = np.clip(B * r * sn * (star.Omega - om) / N, 0, 0.99)
    H = np.log1p(star.Gamma / (star.Gamma - 1) * star.K * star.rest_density[0, 0] ** (star.Gamma - 1))
    H = H + nu[0, 0] - nu - 0.5 * np.log1p(-U**2)               # log enthalpy; negative outside the star
    H[~(np.nan_to_num(r * sn, nan=np.inf) <= 1.2 * star.r_e)] = -1.0
    for f in (c, a, b, H):
        f[-1] = 0
        f[:3] = f[3] + (r[:3] ** 2 - r[3] ** 2) * (f[5] - f[3]) / (r[5] ** 2 - r[3] ** 2)  # even in r
    H[-1] = -1
    fields = np.array([nu, np.exp(2 * lnA), c, om, a, b, H])
    assert np.isfinite(fields).all()
    head = np.array([nr, nth, star.r_e, star.Omega, star.K, star.Gamma, star.M, star.J], dtype=float)
    with open(path, "wb") as f:
        f.write(head.tobytes() + fields.tobytes())
