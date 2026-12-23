# SPDX-License-Identifier: GPL-3.0-or-later
"""Movie and waveform of a black-hole collision computed by AthenaK (extern/athenak).
Works for the head-on run and the orbiting one (chosen by the names of the files in bin/).
Left: rate of clocks (lapse) in the plane of the collision, with the paths of orbiting holes.  Right: outgoing waves (r Psi4) and the wave signal.
Usage: nr_merger_movie.py RUN_DIR OUTDIR [--still]     (RUN_DIR holds bin/ and waveforms/; total mass 1)"""
import glob
import sys

import numpy as np

from cosmo_style import *  # noqa: F403


def read_slice(path, *var):
    """Blocks of an AthenaK slice at constant z (or y): time and [(x0, x1, y0, y1, values[y, x])], coarse to fine.
    In a slice at constant y the second coordinate is z.  Several variables: values[variable, y, x]."""
    with open(path, "rb") as f:
        assert f.readline().startswith(b"Athena binary output")
        head = {}
        for _ in range(int(f.readline().split(b"=")[1]) - 1):
            k, v = f.readline().decode().split("=", 1)
            head[k.strip()] = v.strip()
        f.readline()
        names = f.readline().decode().split()[1:]
        text = f.read(int(f.readline().split(b"=")[1]))
        assert b"<mesh>" in text
        loc, val = (np.dtype(f"f{head['size of ' + k]}") for k in ("location", "variable"))
        blocks = []
        while raw := f.read(24):
            i = np.frombuffer(raw, "i4")
            shape = (len(names), i[5] - i[4] + 1, i[3] - i[2] + 1, i[1] - i[0] + 1)
            f.read(16)
            x = np.frombuffer(f.read(6 * loc.itemsize), loc)
            d = np.frombuffer(f.read(int(np.prod(shape)) * val.itemsize), val).reshape(shape)
            flat = shape[2] == 1  # constant y
            d = d[[names.index(v) for v in var]]
            d = d[:, :, 0] if flat else d[:, 0]
            blocks.append((*x[:2], *(x[4:6] if flat else x[2:4]), d[0] if len(var) == 1 else d))
    return float(head["time"]), sorted(blocks, key=lambda b: b[0] - b[1])


def sample(blocks, x, y):
    """Nearest-cell values on the grid x, y; fine blocks overwrite coarse ones."""
    out = np.full((y.size, x.size), np.nan)
    for x0, x1, y0, y1, d in blocks:
        i, j = np.flatnonzero((x >= x0) & (x < x1)), np.flatnonzero((y >= y0) & (y < y1))
        if i.size and j.size:
            out[np.ix_(j, i)] = d[((y[j] - y0) / (y1 - y0) * d.shape[0]).astype(int)][:, ((x[i] - x0) / (x1 - x0) * d.shape[1]).astype(int)]
    return out


def stale(p):
    """AthenaK writes old wave data into blocks it has just rearranged.  Equal masses look the same after half a turn;
    a picture that does not is damaged."""
    q = np.nan_to_num(p)
    return np.linalg.norm(q - q[::-1, ::-1]) > 0.25 * np.linalg.norm(q)


def mode(run, radius, l, m):
    """r Psi4 mode over the full sphere.  The run integrates over z > 0 only; mirror symmetry supplies the rest."""
    re, im = (np.loadtxt(f"{run}/waveforms/rpsi4_{p}_{radius:04d}.txt") for p in ("real", "imag"))
    col = lambda n: 1 + sum(2 * k + 1 for k in range(2, l)) + n + l
    z = lambda n: re[:, col(n)] + 1j * im[:, col(n)]
    return re[:, 0], z(m) + (-1) ** l * np.conj(z(-m))


if __name__ == "__main__":
    run, out = sys.argv[1:3]
    lap, wey = (sorted(glob.glob(f"{run}/bin/*.{k}.*.bin")) for k in ("z4c", "weyl"))
    orbit = "/orbit." in lap[0]
    paths = [np.loadtxt(f"{run}/orbit.co_{i}.txt")[:, 1:4] for i in (0, 1)] if orbit else []
    n = min(len(lap), len(wey)) - (0 if "--still" not in sys.argv else 1)
    g1, g2 = np.linspace(-6, 6, 1080), np.linspace(-60, 60, 760)
    t, h = mode(run, 30, 2, 2)
    name = "nr_orbit" if orbit else "nr_merger"
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100)
    A = fig.add_axes([0, 0, 1080 / 1920, 1]); A.axis("off")
    a = A.imshow(np.zeros((2, 2)), extent=(-6, 6, -6, 6), origin="lower", cmap="magma", vmin=0, vmax=1, interpolation="bilinear")
    A.text(-5.7, 5.5, "Two black holes orbit and merge" if orbit else "Two black holes collide head-on", fontsize=20, color="black")
    A.text(-5.7, 5.15, "colour: rate of clocks, black = stopped", fontsize=13, color="black")
    A.plot([-5.7, -3.7], [-5.6] * 2, color="black", lw=3); A.text(-5.7, -5.45, "2 GM/c\u00b2", fontsize=13, color="black")
    X = 0.60
    fig.text(X, 0.945, "Full Einstein equations in 3D", fontsize=24)
    fig.text(X, 0.91, "AthenaK (Z4c), equal masses without spin, starting 6.5 GM/c\u00b2 apart" if orbit
             else "AthenaK (Z4c), equal masses released from rest 6 GM/c\u00b2 apart", fontsize=13, color=MUTED)
    txt = fig.text(X, 0.875, "", fontsize=14)
    B = fig.add_axes([X, 0.345, 0.37 * 0.9, 0.48]); B.grid(False); B.set_ylabel("y  GM/c\u00b2")
    lim = (0.6 if orbit else 1.2) * np.abs(h[t > 40]).max() if t[-1] > 45 else 1e-3
    b = B.imshow(np.zeros((2, 2)), extent=(-60, 60, -60, 60), origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
    B.set_title("gravitational waves: Re(r \u03a8\u2084)", loc="left")
    W = fig.add_axes([X, 0.075, 0.37, 0.155]); W.set_xlim(0, t[-1]); W.set_ylim(-1.1 * np.abs(h.real).max(), 1.1 * np.abs(h.real).max())
    W.set_xlabel("time  GM/c\u00b3"); W.set_title("signal at r = 30, l = m = 2 mode", loc="left"); W.ticklabel_format(axis="y", scilimits=(0, 0))
    line, = W.plot([], [], color=C[1])
    trail = [A.plot([], [], color=c, lw=2)[0] for c, _ in zip((C[0], "white"), paths)]
    A.set_xlim(-6, 6); A.set_ylim(-6, 6)

    skipped = []

    def draw(k):
        T, bl = read_slice(lap[k], "z4c_alpha")
        a.set_data(sample(bl, g1, g1))
        T2, bl = read_slice(wey[k], "weyl_rpsi4")
        assert abs(T - T2) < 1e-6
        p = sample(bl, g2, g2); p[np.hypot(*np.meshgrid(g2, g2)) < 8] = np.nan  # not a wave near the holes
        if orbit and stale(p):
            skipped.append(T)  # keep showing the previous picture
        else:
            b.set_data(p)
        s = t <= T; line.set_data(t[s], h.real[s])
        for q, c in zip(trail, paths):
            u = c[:, 0] <= T; q.set_data(c[u, 1], c[u, 2])
        txt.set_text(f"t = {T:.1f} GM/c\u00b3")

    if "--still" in sys.argv:
        draw(n - 1); fig.savefig(out + f"/{name}_still.png")
    else:
        w = writer()
        with w.saving(fig, out + f"/{name}.mp4", dpi=100):
            for k in range(n):
                draw(k)
                for _ in range(2):
                    w.grab_frame()
    print(f"{n} pictures, wave panel held in {len(skipped)}:", *skipped)
