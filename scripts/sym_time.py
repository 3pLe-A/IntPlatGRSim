# SPDX-License-Identifier: GPL-3.0-or-later
# Time each symbolic case separately.
import sys, time; sys.path.insert(0, "python")
import sage.all as sg
from genrel.symbolic import Assumptions, build, solve, identify, SPHERICAL
case = sys.argv[1]
t0 = time.time()
if case == "sds":
    s = solve(build(Assumptions("static_spherical", "vacuum", cosmological_constant=True)))
    print("solved", s.certified, round(time.time()-t0,1), flush=True)
    dS = [[sg.SR(c).subs({sg.var("M"): 0}) for c in row] for row in s.metric]
    print(identify(dS, "spherical", SPHERICAL), round(time.time()-t0,1), flush=True)
elif case == "flrw_dust":
    s = solve(build(Assumptions("flrw", "perfect_fluid", w=0))); print(s.method, s.certified, s.notes, round(time.time()-t0,1), flush=True)
elif case == "kasner":
    s = solve(build(Assumptions("bianchi_I", "vacuum"))); print(s.certified, s.notes, round(time.time()-t0,1), flush=True)
    print(identify(s.metric, "homogeneous", "t:(0,+oo) x y z"), round(time.time()-t0,1), flush=True)
elif case == "interior":
    s = solve(build(Assumptions("static_spherical", "perfect_fluid", density="constant", parameters={"R": 5.0, "rho0": 3/(4*3.141592653589793*125)})))
    print(s.method, s.certified, s.notes, round(time.time()-t0,1), flush=True)
elif case == "ltb":
    s = solve(build(Assumptions("ltb", "dust"))); print(s.certified, round(time.time()-t0,1), flush=True)
elif case == "milne":
    s = solve(build(Assumptions("flrw", "vacuum", k=-1))); print(s.method, s.certified, round(time.time()-t0,1), flush=True)
elif case == "friedmann":
    from genrel.symbolic import friedmann_equations
    P = build(Assumptions("flrw", "perfect_fluid", cosmological_constant=True, k=1, w=0))
    print(friedmann_equations(P), round(time.time()-t0,1), flush=True)
