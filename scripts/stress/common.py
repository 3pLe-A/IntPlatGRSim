# SPDX-License-Identifier: GPL-3.0-or-later
"""Small recorder for the stress campaign: one JSON line per check."""
import json, math, os, sys, time, traceback

OUT = os.path.expanduser(os.environ.get("GENREL_STRESS_DIR", "~/genrel-data/stress"))
os.makedirs(OUT, exist_ok=True)
_n = os.path.basename(sys.argv[0]).replace(".py", "") + ("_" + sys.argv[1] if len(sys.argv) > 1 else "")
_f = open(os.path.join(OUT, _n + ".jsonl"), "w")


def rec(name, value, ref=None, tol=None, note=""):
    """tol given: pass if |value - ref| <= tol; otherwise informational."""
    ok = None
    if tol is not None:
        ok = isinstance(value, (int, float)) and math.isfinite(value) and abs(value - (ref or 0)) <= tol
    d = dict(name=name, value=value if not isinstance(value, float) or math.isfinite(value) else str(value), ref=ref, tol=tol, ok=ok, note=note)
    _f.write(json.dumps(d, default=str) + "\n"); _f.flush()
    v = f"{value:.6g}" if isinstance(value, float) else value
    print(f"[{'ok  ' if ok else 'INFO' if ok is None else 'FAIL'}] {name}: {v}" + (f"  (ref {ref:.6g}, tol {tol:.1e})" if tol is not None else "") + (f"  -- {note}" if note else ""), flush=True)
    return ok


def must_raise(name, fn):
    """Invalid input must give a clean Python exception."""
    try:
        r = fn()
    except (ValueError, RuntimeError, TypeError, IndexError, OverflowError) as e:
        return rec(name, 0, 0, 0, f"refused: {type(e).__name__}: {str(e)[:90]}")
    return rec(name, 1, 0, 0, f"ACCEPTED, returned {str(r)[:90]}")


def guard(fn):
    t = time.time()
    try:
        fn()
    except Exception as e:
        rec(fn.__name__ + " crashed", 1, 0, 0, f"{type(e).__name__}: {str(e)[:160]}")
        traceback.print_exc()
    print(f"   ... {fn.__name__} {time.time()-t:.1f} s", flush=True)
