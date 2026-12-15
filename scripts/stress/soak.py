# SPDX-License-Identifier: GPL-3.0-or-later
"""Sustained GPU load: alternating big geodesic batches and 8K frames.  Usage: soak.py MINUTES"""
import os, sys, time
import numpy as np
from genrel import _core as c
from common import rec

S = c.MetricSpec("kerr", 1.0, 0.94); rng = np.random.default_rng(0); Y = []
while len(Y) < 200000:
    try: Y.append(c.state_from_constants(S, 0.97, float(rng.uniform(2.6, 4)), float(rng.uniform(0, 5)), 1.0, float(rng.uniform(8, 20)), np.pi / 2))
    except ValueError: pass
o = c.IntegratorConfig(); o.t_max = 3000; o.max_samples = 2; o.dt_sample = 3000
cam = c.camera_at(S, 50, 80, 0, 40, 7680, 4320); sc = c.SceneSpec(); sc.fp32 = False
log = os.path.expanduser("~/genrel-data/stress/thermal.log"); end = time.time() + 60 * float(sys.argv[1]); R = []; t0 = time.time(); last = None
while time.time() < end:
    tr, sec = c.integrate(S, Y, o, [], [], "gpu"); st = sum(t.steps for t in tr) / sec
    f = np.array([tr[i].states[-1] for i in range(0, 200000, 1000)]); 
    if last is not None: assert np.array_equal(f, last), "GPU results changed under load"
    last = f; d = c.raytrace(S, cam, sc); ray = 7680 * 4320 / d["seconds"]
    g = open(log).read().split("\n")[-2].split(); R.append((time.time() - t0, st, ray, float(g[1]), float(g[2]), float(g[3]), float(g[4]))); print(*[f"{v:.4g}" for v in R[-1]], flush=True)
R = np.array(R); k = max(1, len(R) // 5); a, b = R[:k].mean(0), R[-k:].mean(0)
rec("geodesic steps/s, last fifth / first fifth", float(b[1] / a[1]), 1.0, 0.03, f"{b[1]:.3g} steps/s")
rec("FP64 rays/s, last fifth / first fifth", float(b[2] / a[2]), 1.0, 0.03, f"{b[2]:.3g} rays/s")
rec("peak GPU temperature [C]", float(R[:, 3].max()), note=f"mean power {R[:,5].mean():.0f} W, clock {R[0,6]:.0f} -> {R[-1,6]:.0f} MHz; results bit-identical over {len(R)} rounds")
