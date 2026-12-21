# SPDX-License-Identifier: GPL-3.0-or-later
"""Symbolic Einstein-equation pipeline built on SageManifolds (passagemath).

    from genrel.symbolic import Assumptions, build, solve, identify
    P = build(Assumptions("static_spherical", "maxwell"))
    sol = solve(P)                       # closed form or numeric, certified
    identify(sol.metric, "spherical", SPHERICAL)   # -> [("Reissner-Nordstrom", {...})]

For a spacetime that changes in time the equations go straight into the numerical solver:

    system, sim = evolve(Assumptions("dynamic_spherical", "perfect_fluid", parameters=dict(rho_c=8e-3, K=100, Gamma=2)))
"""
from .evolution import evolve
from .field_equations import Problem, build, maxwell_divergence
from .identify import SPHERICAL, catalogue, identify, invariants
from .solvers import Solution, certify, friedmann_equations, solve
from .spec import Assumptions

__all__ = ["Assumptions", "Problem", "Solution", "build", "solve", "evolve", "certify", "identify", "invariants",
           "catalogue", "friedmann_equations", "maxwell_divergence", "SPHERICAL"]
