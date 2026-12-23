# SPDX-License-Identifier: GPL-3.0-or-later
import importlib.util
import pathlib
import sys

import pytest

# loaded by path: this module needs neither the compiled engine nor Kokkos
_p = pathlib.Path(__file__).parents[1] / "genrel" / "rotating_star.py"
_spec = importlib.util.spec_from_file_location("genrel_rotating_star", _p)
rs = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = rs
_spec.loader.exec_module(rs)


@pytest.mark.parametrize("rho_c, ratio, M, R, Omega, chi", [  # Baiotti et al. 2005 (gr-qc/0403029), Table I: D1, D2, D3, D4
    (3.280e-3, 0.95, 1.665, 7.74, 1.73e-2, 0.206),
    (3.189e-3, 0.85, 1.728, 8.21, 2.88e-2, 0.362),
    (3.134e-3, 0.75, 1.797, 8.80, 3.55e-2, 0.468),
    (3.116e-3, 0.65, 1.861, 9.65, 3.95e-2, 0.543),
])
def test_published_models(rho_c, ratio, M, R, Omega, chi):
    s = rs.rotating_star(rho_c, ratio, nr=401)
    assert s.M == pytest.approx(M, rel=1.5e-3)
    assert s.R_e == pytest.approx(R, rel=3e-3)
    assert s.Omega == pytest.approx(Omega, rel=1e-2)
    assert s.J / s.M**2 == pytest.approx(chi, rel=1e-2)
    assert abs(s.grv2) < 2e-5 and s.M_inf == pytest.approx(s.M, rel=1e-4)


def test_first_law():
    """dM = Omega dJ + mu dM0, with mu = h N at the centre, for any small change of the star."""
    a, b = (rs.rotating_star(3.116e-3, 0.65 + d, nr=801) for d in (1e-3, -1e-3))
    c = rs.rotating_star(3.116e-3, 0.65, nr=801)
    mu = (a.M - b.M - c.Omega * (a.J - b.J)) / (a.M0 - b.M0)
    assert mu == pytest.approx((1 + 2 * c.K * 3.116e-3) * c.N[0, 0], rel=3e-3)


def test_sphere():
    """No rotation: the Tolman-Oppenheimer-Volkoff star of the standard test, M = 1.400, R = 9.59."""
    s = rs.rotating_star(1.28e-3, 1.0, nr=401)
    assert s.Omega == 0 and s.J == 0
    assert s.M == pytest.approx(1.400, abs=1.5e-3) and s.R_e == pytest.approx(9.586, rel=2e-3)
