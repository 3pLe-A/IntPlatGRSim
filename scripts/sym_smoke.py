# SPDX-License-Identifier: GPL-3.0-or-later
# Quick smoke test of the symbolic layer (run with the genrel conda python).
import sys, time
sys.path.insert(0, "python")
from genrel.symbolic import Assumptions, build, solve, identify, SPHERICAL
t0 = time.time()
for spec in [("static_spherical", "vacuum", False), ("static_spherical", "maxwell", False), ("static_spherical", "vacuum", True)]:
    P = build(Assumptions(spec[0], spec[1], cosmological_constant=spec[2]))
    s = solve(P)
    print(spec, s.method, s.certified, [str(v) for v in s.substitutions.values()], round(time.time() - t0, 1), flush=True)
    print("   identify:", identify(s.metric, "spherical", SPHERICAL), round(time.time() - t0, 1), flush=True)
