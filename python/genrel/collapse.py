# SPDX-License-Identifier: GPL-3.0-or-later
"""Collapse of a uniform dust ball released from rest at finite radius R0 (Oppenheimer & Snyder 1939).

Interior: closed FLRW dust, ds^2 = a(eta)^2 (-d eta^2 + d chi^2 + sin^2 chi d Omega^2), chi <= chi0.
Exterior: Schwarzschild.  Geometric units, M = total mass.  The star has no pressure: this is exact
general relativity for dust, but real stars need relativistic hydrodynamics, which genrel does not have.
(The collapse from rest at infinity is the GPU metric "oppenheimer_snyder".)
"""
from __future__ import annotations

import numpy as np


class DustCollapse:
    def __init__(self, R0: float, M: float = 1.0):
        if not (np.isfinite(R0) and np.isfinite(M) and M > 0 and R0 > 2 * M):
            raise ValueError("the star must start outside its horizon: R0 > 2 M > 0")
        self.M, self.R0 = float(M), float(R0)
        self.chi0 = np.arcsin(np.sqrt(2 * M / R0))   # matching: M = (a_m / 2) sin^3 chi0
        self.am = np.sqrt(R0**3 / (2 * M))           # maximum scale factor

    def a(self, eta):
        return 0.5 * self.am * (1 + np.cos(eta))

    def tau(self, eta):
        """Proper time of the dust since release."""
        return 0.5 * self.am * (eta + np.sin(eta))

    def radius(self, eta):
        return self.a(eta) * np.sin(self.chi0)

    @property
    def collapse_time(self):
        """Proper time to the singularity, (pi/2) sqrt(R0^3 / 2M)."""
        return 0.5 * np.pi * self.am

    @property
    def eta_horizon(self):
        """eta at which the surface crosses r = 2M (the apparent horizon forms there)."""
        return np.pi - 2 * self.chi0

    def event_horizon(self, eta):
        """Coordinate chi of the event horizon inside the star (0 before it forms)."""
        return np.clip(self.chi0 + eta - self.eta_horizon, 0, self.chi0)

    @property
    def eta_event_horizon(self):
        """eta at which the event horizon is born at the centre (release time if the star starts too compact)."""
        return max(0.0, np.pi - 3 * self.chi0)

    def density(self, eta):
        return 3 * self.M / (4 * np.pi * self.radius(eta) ** 3)

    def junction(self, eta):
        """Jumps of the extrinsic curvature across the surface, ([K^tau_tau], [K^theta_theta]);
        both vanish when there is no surface layer (Israel conditions).  The exterior side is
        computed from the surface motion alone, by finite differences of R(tau)."""
        h = 1e-3
        e = np.array([eta - 2 * h, eta - h, eta, eta + h, eta + 2 * h])
        R, t = self.radius(e), self.tau(e)
        d = lambda y: (y[0] - 8 * y[1] + 8 * y[3] - y[4]) / (12 * h)
        dt = d(t)
        Rd = d(R) / dt
        # d^2R/dtau^2 from d/d eta of (dR/d eta)/(d tau/d eta)
        R2 = (-R[0] + 16 * R[1] - 30 * R[2] + 16 * R[3] - R[4]) / (12 * h * h)
        t2 = (-t[0] + 16 * t[1] - 30 * t[2] + 16 * t[3] - t[4]) / (12 * h * h)
        Rdd = (R2 - Rd * t2) / dt**2
        s = np.sqrt(1 - 2 * self.M / R[2] + Rd**2)
        Ktt_out = (Rdd + self.M / R[2] ** 2) / s       # 0 for free fall
        Kth_out = s / R[2]
        Kth_in = np.cos(self.chi0) / R[2]
        return Ktt_out - 0.0, Kth_out - Kth_in
