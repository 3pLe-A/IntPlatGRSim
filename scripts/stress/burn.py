# SPDX-License-Identifier: GPL-3.0-or-later
"""Highest real GPU load: single-precision rays that linger near a fast-spinning hole.  Usage: burn.py MINUTES"""
import math, os, sys, time
import numpy as np
from genrel import _core as c
from common import rec

S = c.MetricSpec("kerr", 1.0, 0.9999)
cam = c.camera_at(S, 1e3, 90, 0, 2 * math.degrees(math.atan(8e-3)), 7680, 4320)
o = c.SceneSpec(); o.fp32 = True; o.disk = False; o.sky = 0
log = os.path.expanduser("~/genrel-data/stress/thermal.log"); t0 = time.time(); R = []; ref = None; busy = 0.0
while time.time() - t0 < 60 * float(sys.argv[1]):
    d = c.raytrace(S, cam, o); busy += d["seconds"]; n = int((d["cls"] == 0).sum())
    assert ref in (None, n), "image changed under load"
    ref = n; R.append(7680 * 4320 / d["seconds"])
T = np.array([[float(v) for v in l.split()] for l in open(log) if len(l.split()) == 8]); T = T[T[:, 0] > t0 + 20]
k = max(1, len(R) // 5)
rec("rays/s, last fifth / first fifth", float(np.mean(R[-k:]) / np.mean(R[:k])), 1.0, 0.05, f"{len(R)} 8K frames, {np.mean(R):.3g} rays/s, GPU kernel busy {100*busy/(time.time()-t0):.0f}% of the time")
rec("GPU temperature mean / max [C]", f"{T[:,1].mean():.1f} / {T[:,1].max():.0f}", note=f"power mean {T[:,3].mean():.0f} W, max {T[:,3].max():.0f} W; clock {T[:,4].min():.0f}-{T[:,4].max():.0f} MHz")
rec("CPU temperature mean / max [C]", f"{T[:,2].mean():.1f} / {T[:,2].max():.0f}", note=f"paused by the guard in {int(T[:,7].sum())} of {len(T)} samples")
