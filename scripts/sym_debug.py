import sys, time; sys.path.insert(0, "python")
import sage.all as sg
from genrel.symbolic.identify import invariants, _static_spherical, SPHERICAL
t, r, th, ph = sg.var("t r th ph"); M = sg.var("M")
t0 = time.time()
inv = invariants(_static_spherical(1 - 2*M/r), SPHERICAL, simplify=False)
print("schw invariants (no simplify)", round(time.time()-t0, 2), flush=True)
print({k: v.simplify_full() for k, v in inv.items()}, round(time.time()-t0, 2), flush=True)
