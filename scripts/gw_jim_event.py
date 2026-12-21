# SPDX-License-Identifier: GPL-3.0-or-later
# Run jim on a GWOSC event: python gw_jim_event.py EVENT APPROXIMANT [precessing] [mc_min mc_max dl_max]
import os, sys, json, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from genrel.gw import pe, data
ev, appx = sys.argv[1], sys.argv[2]
prec = len(sys.argv) > 3 and sys.argv[3] == "1"
mc = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (20.0, 40.0)
dlmax = float(sys.argv[6]) if len(sys.argv) > 6 else 2000.0
gps = data.event_gps(ev)
out = os.path.join(os.path.expanduser(os.environ.get("GENREL_DATA", "~/genrel-data")), "runs", f"{ev}_jim_{appx}")
cfg = pe.jim_toml(out, gps=gps, approximant=appx, precessing=prec, mc=mc, dl_max=dlmax,
                  chain_batch_size=int(os.environ.get("JIM_CHAIN_BATCH", "0")))
s, wall = pe.run_jim(cfg, out)
res = {"event": ev, "approximant": appx, "wall_s": wall, "n": int(len(next(iter(s.values()))))}
for k in ("M_c", "q", "s1_z", "s2_z", "d_L", "ra", "dec", "iota"):
    if k in s:
        res[k] = [float(v) for v in pe.summary(s[k])]
json.dump(res, open(out + "/summary.json", "w"), indent=1)
print(json.dumps(res))
