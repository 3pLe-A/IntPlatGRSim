# SPDX-License-Identifier: GPL-3.0-or-later
import numpy as np
import pytest

import genrel

if genrel._core is None or not genrel._core.has_class:
    pytest.skip("genrel was built without CLASS", allow_module_level=True)


def params():
    p = genrel.CosmoParams()
    p.set_radiation_from_Tcmb()
    return p


def test_shared_background_and_spectra():
    p, o = params(), genrel.PerturbationOptions()
    o.lmax, o.transfers = 1000, True
    r, b = genrel.Perturbations(p, o), genrel.Background(p)
    assert r.H(1.0) == pytest.approx(b.H(0.5), rel=1e-6)
    assert r.sigma8() == pytest.approx(0.8248, abs=1e-3)
    cl = r.cl()
    ell, tt = np.array(cl["ell"]), np.array(cl["tt"])
    peak = ell[np.argmax(ell * (ell + 1) * tt)]
    assert 215 < peak < 226  # first acoustic peak
    assert np.all(np.array(cl["te"]) ** 2 <= tt * np.array(cl["ee"]))
    t = r.transfer(0.0)
    assert {"d_cdm", "d_b", "t_b", "k (h/Mpc)"} <= set(t)
    # P(k) scales as D^2 on linear scales without massive neutrinos
    k = [0.05, 0.2]
    assert np.array(r.pk(k, 1.0)) / r.pk(k, 0.0) == pytest.approx((r.growth_D(1.0)) ** 2, rel=2e-3)


def test_errors_are_reported():
    o = genrel.PerturbationOptions()
    o.cmb = False
    o.extra = {"no_such_parameter": "1"}
    with pytest.raises(RuntimeError, match="no_such_parameter"):
        genrel.Perturbations(params(), o)
    o.extra = {}
    r = genrel.Perturbations(params(), o)
    with pytest.raises(RuntimeError):
        r.cl()
