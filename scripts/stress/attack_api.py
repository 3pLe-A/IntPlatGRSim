# SPDX-License-Identifier: GPL-3.0-or-later
"""The Python/C++ boundary: random garbage, array layouts, leaks, threads, shutdown, sharing the GPU with JAX."""
import math, os, random, subprocess, sys, threading, time
import numpy as np
from common import rec, must_raise, guard


def rss():
    return int(open("/proc/self/statm").read().split()[1]) * 4 / 1024


def fuzz():
    """20000 random calls; anything but a clean result or a Python exception fails (a crash kills the process)."""
    from genrel import _core as c
    rng = random.Random(5)
    V = [0.0, -0.0, 1.0, -1.0, 1e-300, 1e300, -1e300, 1e-12, float("nan"), float("inf"), -float("inf"), 0.5, 0.9, 0.999999, 2.25, 10.0, 1e6, 3.14159]
    v = lambda: rng.choice(V) if rng.random() < .6 else rng.uniform(-20, 20)
    names = ["kerr", "schwarzschild", "minkowski", "schwarzschild_de_sitter", "kasner", "constant_density_star", "oppenheimer_snyder", "flrw", "", "KERR"]
    n = {"ok": 0}
    for i in range(20000):
        s = c.MetricSpec(rng.choice(names), v(), v()); s.Lambda = v(); s.R = v(); s.T0 = v()
        if rng.random() < .5: s.M, s.a, s.Lambda, s.R, s.T0 = 1.0, rng.uniform(-1, 1), 0.01, 3.0, 0.0
        if s.name == "flrw" and rng.random() < .97: continue  # a table per call: slow, sampled less
        try:
            k = rng.randrange(7)
            if k == 0:
                o = c.IntegratorConfig(); o.t_max = rng.choice([1.0, 10.0, v()]); o.max_steps = 3000; o.max_samples = rng.choice([0, 1, 2, 50]); o.dt_sample = rng.choice([1.0, v()]); o.rtol = rng.choice([1e-8, v()])
                c.integrate(s, [[v() for _ in range(8)] for _ in range(rng.randrange(4))], o, [], [1.0], "cpu")
            elif k == 1: c.state_from_constants(s, v(), v(), v(), v(), v(), v())
            elif k == 2: c.state_from_velocity(s, [v() for _ in range(rng.choice([3, 3, 3, 2, 0]))], [v() for _ in range(3)], rng.choice([0.0, 1.0, v()]))
            elif k == 3: c.invariants(s, [v() for _ in range(rng.choice([8, 8, 8, 0, 3]))])
            elif k == 4: [f(1.0, v()) for f in (c.kerr.isco, c.kerr.photon_orbit, c.kerr.horizon_plus)]
            elif k == 5:
                p = c.CosmoParams(); p.Om = v(); p.Ok = v(); p.w0 = v(); p.wa = v()
                if rng.random() < .05: b = c.Background(p); b.age(); b.comoving_distance(v()); b.event_horizon(v())
            elif k == 6 and rng.random() < .1:
                cam = c.camera_at(s, v(), v(), v(), v(), rng.choice([8, 0, -1]), 8); q = c.SceneSpec(); q.disk_rin = v(); q.disk_rout = v(); q.r_far = v(); q.rtol = rng.choice([1e-6, v()]); q.max_steps = 500; c.raytrace(s, cam, q)
            n["ok"] += 1
        except Exception as e: n[type(e).__name__] = n.get(type(e).__name__, 0) + 1
    rec("20000 random calls without a crash", 0, 0, 0, str(n))


def layouts():
    from genrel import _core as c
    S = c.MetricSpec("kerr", 1.0, 0.9); y = c.state_from_constants(S, 0.95, 3.0, 1.0, 1.0, 10.0, 1.5)
    o = c.IntegratorConfig(); o.t_max = 100; o.max_samples = 11; o.dt_sample = 10
    A = np.array([y, y]); ref = c.integrate(S, [y, y], o, [], [], "cpu")[0][0].states
    for nm, B in {"C order": A, "Fortran order": np.asfortranarray(A), "reversed view": A[::-1], "strided": np.repeat(A, 2, 1)[:, ::2], "float32": A.astype(np.float32), "integers in floats": A.astype(object)}.items():
        try: r = c.integrate(S, B, o, [], [], "cpu")[0][0].states; rec(f"array layout: {nm}", float(abs(r - ref).max()), 0, 1e-3 if "32" in nm else 0)
        except TypeError as e: rec(f"array layout: {nm}", 0, 0, 0, "refused with TypeError (pass .tolist())")
    s = c.integrate(S, [y], o, [], [], "cpu")[0][0].states; rec("returned array owns its data", 0 if s.flags["C_CONTIGUOUS"] and s.dtype == np.float64 and s.shape == (11, 8) else 1, 0, 0)


def leaks():
    from genrel import _core as c
    S = c.MetricSpec("kerr", 1.0, 0.9); y = c.state_from_constants(S, 0.95, 3.0, 1.0, 1.0, 10.0, 1.5); o = c.IntegratorConfig(); o.t_max = 20; o.max_samples = 50; o.dt_sample = .4
    for nm, f, N in (("integrate", lambda: c.integrate(S, [y], o, [], [], "cpu")[0][0].states, 100000), ("invariants", lambda: c.invariants(S, y), 100000), ("refused calls", lambda: _t(lambda: c.invariants(S, [1.0])), 100000),
                     ("GPU integrate", lambda: c.integrate(S, [y] * 4, o, [], [], "gpu"), 5000), ("raytrace", lambda: c.raytrace(S, c.camera_at(S, 30, 80, 0, 30, 64, 36)), 2000), ("Background", lambda: c.Background(), 500)):
        for _ in range(min(200, N // 10)): f()
        a = rss(); t = time.time()
        for _ in range(N): f()
        rec(f"memory growth over {N} x {nm} [MB]", float(rss() - a), 0, 5.0, f"{(time.time()-t)/N*1e6:.1f} us per call")


def _t(f):
    try: f()
    except Exception: pass


def threads():
    """The GIL is released during long calls, and concurrent calls give the right answer."""
    from genrel import _core as c
    S = c.MetricSpec("kerr", 1.0, 0.9); y = c.state_from_constants(S, 0.95, 3.0, 1.0, 1.0, 10.0, 1.5); o = c.IntegratorConfig(); o.t_max = 3e5; o.max_samples = 2; o.dt_sample = 3e5
    ref = c.integrate(S, [y], o, [], [], "cpu")[0][0].states[-1]; ticks = [0]; run = [True]
    def tick():
        while run[0]: ticks[0] += 1; time.sleep(0.001)
    th = threading.Thread(target=tick); th.start(); t = time.time(); c.integrate(S, [y] * 40, o, [], [], "cpu"); dt = time.time() - t; run[0] = False; th.join()
    rec("other Python threads keep running during a long call (ticks per ms)", float(ticks[0] / dt / 1e3), note=f"{dt:.2f}s call", ref=0.8, tol=0.5)
    out = []; T = [threading.Thread(target=lambda: out.append(c.integrate(S, [y], o, [], [], "cpu")[0][0].states[-1])) for _ in range(8)]
    [x.start() for x in T]; [x.join() for x in T]; rec("8 concurrent calls: largest deviation", float(max(abs(v - ref).max() for v in out)) if len(out) == 8 else 1e9, 0, 0)


def shutdown():
    """Use after finalize, repeated import, use in a forked child: must not crash."""
    for nm, code in {"call after finalize()": "from genrel import _core as c; c.finalize()\ntry: c.integrate(c.MetricSpec('kerr'), [[0,10,0,0,-1,0,.2,0]], c.IntegratorConfig()); print('ran')\nexcept RuntimeError as e: print('refused', e)",
                     "initialize twice, finalize twice": "from genrel import _core as c; c.initialize(); c.initialize(); c.finalize(); c.finalize(); print('fine')",
                     "reload the package": "import importlib, genrel; importlib.reload(genrel); print(genrel.device_name())",
                     "exception at exit with live objects": "import genrel; b = genrel.Background(); t = genrel.integrate(genrel.MetricSpec('kerr'), [[0,10,0,0,-1,0,.2,0]], genrel.IntegratorConfig()); raise SystemExit(0)"}.items():
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60); rec(nm, r.returncode, 0, 0, (r.stdout + r.stderr[-120:]).strip().replace("\n", " ")[:160])


def jax_sharing():
    """JAX grabs 75% of the GPU by default: do both fit in one process?  (GW environment)"""
    for pre in ("true", "false"):
        code = """
import jax, jax.numpy as jnp
x = jnp.ones((4000, 4000)); (x @ x).block_until_ready()
from genrel import _core as c
S = c.MetricSpec('kerr', 1.0, .9); ok = []
for w, h in ((1920, 1080), (15360, 8640)):
    try: d = c.raytrace(S, c.camera_at(S, 50, 80, 0, 40, w, h)); ok.append(f'{w}x{h} ok')
    except RuntimeError as e: ok.append(f'{w}x{h} refused: ' + str(e)[:70])
print(ok, float((x @ x)[0, 0]))"""
        r = subprocess.run([os.path.expanduser(os.environ.get("GENREL_DEPS", "~/genrel-deps") + "/gw/bin/python"), "-c", code], capture_output=True, text=True, env=dict(os.environ, XLA_PYTHON_CLIENT_PREALLOCATE=pre), timeout=200)
        rec(f"JAX and genrel in one process, preallocation {pre}", r.returncode, 0, 0, (r.stdout.strip() or r.stderr[-200:]).replace("\n", " "))


if __name__ == "__main__":
    for f in (layouts, shutdown, threads, jax_sharing, leaks, fuzz):
        if len(sys.argv) < 2 or f.__name__ in sys.argv[1:]: guard(f)
