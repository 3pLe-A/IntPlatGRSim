# SPDX-License-Identifier: GPL-3.0-or-later
# Q-transform spectrograms of the GWOSC strain around each event.
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
from genrel.gw import data
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for ev in ("GW150914", "GW250114_082203"):
    gps, d = data.fetch(ev, ("H1", "L1"), before=16, after=16, psd_span=128)
    for ifo, (ts, _) in d.items():
        p = data.qtransform_png(ts, gps, f"{out}/{ev}_{ifo}_qtransform.png", title=f"{ev} {ifo} (GWOSC open data)")
        print("wrote", p)
