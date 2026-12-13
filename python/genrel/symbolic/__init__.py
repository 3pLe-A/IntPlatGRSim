# SPDX-License-Identifier: GPL-3.0-or-later
"""Symbolic Einstein-equation pipeline built on SageManifolds (passagemath).

    from genrel.symbolic import Assumptions, build, solve, identify
    P = build(Assumptions("static_spherical", "maxwell"))
    sol = solve(P)                       # closed form or numeric, certified
    identify(sol.metric, "spherical", SPHERICAL)   # -> [("Reissner-Nordstrom", {...})]
"""
from .field_equations import Problem, build, maxwell_divergence
from .identify import SPHERICAL, catalogue, identify, invariants
from .solvers import Solution, certify, friedmann_equations, solve
from .spec import Assumptions

__all__ = ["Assumptions", "Problem", "Solution", "build", "solve", "certify", "identify", "invariants",
           "catalogue", "friedmann_equations", "maxwell_divergence", "SPHERICAL"]
