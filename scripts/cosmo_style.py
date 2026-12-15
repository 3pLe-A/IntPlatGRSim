# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared look of the cosmology figures and a small H.264 writer."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter

BG, INK, MUTED, GRID = "#191919", "#efefef", "#9c9c9c", "#383838"
C = ["#338ced", "#e76624", "#00a888", "#d28e05"]
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
    "font.size": 14, "axes.titlesize": 15, "legend.frameon": False, "mathtext.fontset": "dejavusans"})
if os.environ.get("GENREL_FFMPEG"):
    plt.rcParams["animation.ffmpeg_path"] = os.environ["GENREL_FFMPEG"]


def writer(fps=30):
    return FFMpegWriter(fps=fps, codec="libx264", extra_args=["-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])


def params():
    """The shared genrel cosmology (Planck 2018-like, massless neutrinos)."""
    from genrel import CosmoParams
    p = CosmoParams()
    p.set_radiation_from_Tcmb()
    return p
