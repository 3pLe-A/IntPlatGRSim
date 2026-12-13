# SPDX-License-Identifier: GPL-3.0-or-later
"""Solved metric -> generated C++ -> GPU geodesics."""
import os
import shutil

import pytest

sg = pytest.importorskip("sage.all")
genrel = pytest.importorskip("genrel")
if genrel._core is None or shutil.which("cmake") is None:
    pytest.skip("needs the compiled engine and cmake", allow_module_level=True)

from genrel.symbolic import Assumptions, build, solve
from genrel.symbolic import codegen


def test_reissner_nordstrom_codegen_circular_orbit(tmp_path):
    s = solve(build(Assumptions("static_spherical", "maxwell")))
    M, Q = 1.0, 0.5
    hdr = codegen.generate(s.metric, "static_spherical", "rn_test", {"M": M, "Q": Q}, mass=M,
                           horizon=M + (M * M - Q * Q) ** 0.5, path=str(tmp_path / "rn_test.hpp"))
    exe = codegen.build(hdr, str(tmp_path / "build"))
    # Circular timelike orbit in RN: Omega^2 = (M r - Q^2) / r^4 (areal coordinates).
    r = 10.0
    Om = ((M * r - Q * Q) / r**4) ** 0.5
    out = str(tmp_path / "rn.h5")
    codegen.run(exe, [("circ", 1.0, 0.0, (r, 0, 0), (0, r * Om, 0))], out, t_max=1500, dt=1.0)
    spec, trs, _ = genrel.read_trajectories(out)
    import numpy as np
    s_ = trs[0].states
    rr = np.sqrt(s_[:, 1] ** 2 + s_[:, 2] ** 2 + s_[:, 3] ** 2)
    assert np.max(np.abs(rr - r)) < 1e-7
