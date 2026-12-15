# SPDX-License-Identifier: GPL-3.0-or-later
import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from genrel.collapse import DustCollapse


@pytest.mark.parametrize("R0", [2.05, 3.0, 10.0, 1000.0])
def test_dust_collapse(R0):
    s = DustCollapse(R0)
    # independent: radial free fall in Schwarzschild, d2R/dtau2 = -M/R^2, released from rest
    stop = lambda t, y: y[0] - 1e-3 * R0
    stop.terminal = True
    o = solve_ivp(lambda t, y: [y[1], -1 / y[0] ** 2], (0, 2 * s.collapse_time), [R0, 0.0], rtol=1e-11, atol=1e-13, events=stop, dense_output=True)
    eta = np.linspace(0.1, 3.0, 20)
    assert o.sol(s.tau(eta))[0] == pytest.approx(s.radius(eta), rel=1e-7)
    assert s.collapse_time == pytest.approx(math.pi / 2 * math.sqrt(R0**3 / 2))
    for e in (0.3, 1.0, 2.0, 2.8):
        ktt, kth = s.junction(e)
        R = s.radius(e)  # compare with the size of each term: M/R^2 and 1/R
        assert abs(ktt) * R**2 < 1e-7 and abs(kth) * R < 1e-9  # no surface layer
    assert s.radius(s.eta_horizon) == pytest.approx(2.0)
    # the event horizon is an outgoing light ray (d chi = d eta) that meets the surface at r = 2M
    assert s.event_horizon(s.eta_horizon) == pytest.approx(s.chi0)
    assert s.eta_event_horizon <= s.eta_horizon


def test_star_inside_its_horizon_is_refused():
    for R0 in (2.0, 1.0, -3.0, float("nan")):
        with pytest.raises(ValueError):
            DustCollapse(R0)
