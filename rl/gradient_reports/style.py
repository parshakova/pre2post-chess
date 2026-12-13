"""Typography/layout adapted from ../GPT-opt/sweeps/paper_style.py."""
import math
import shutil

import numpy as np

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, NullFormatter


PAPER_URL = "https://arxiv.org/abs/2610.24839"
METHODS = ("adamw", "muon")
LABELS = {"adamw": "AdamW", "muon": "Muon"}
COLORS = {"adamw": "green", "muon": "blue"}
MARKERS = {"adamw": "o", "muon": "^"}
RATE_COLORS = ("#4477AA", "#EE6677", "#228833", "#CC9900", "#66AABB", "#AA3377", "#BBBBBB", "#000000")
AXES_BOX_ASPECT = (2.8 * (.83 - .20)) / (7 * (.995 - .085) / (2 + .24))
PAPER_RC = {
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{bm}\newcommand{\vw}{\bm{w}}",
    "font.family": "serif", "font.size": 8., "mathtext.fontset": "cm",
    "axes.labelsize": 10., "figure.labelsize": 10., "axes.titlesize": 9.,
    "xtick.labelsize": 7., "ytick.labelsize": 7., "legend.fontsize": 9., "legend.frameon": False,
    "axes.grid": True, "axes.grid.axis": "both", "axes.grid.which": "major", "axes.axisbelow": True,
    "grid.color": "0.85", "grid.alpha": .7, "grid.linewidth": .4, "grid.linestyle": "--",
    "axes.spines.top": True, "axes.spines.right": True, "axes.spines.bottom": True,
    "axes.spines.left": True, "axes.linewidth": .8, "lines.linewidth": 1.25,
    "lines.markersize": 3.5, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": .025,
    "figure.dpi": 140, "savefig.dpi": 220,
}


def apply_style(tex="auto"):
    available = bool(shutil.which("latex") and shutil.which("dvipng"))
    enabled = available if tex == "auto" else bool(tex)
    plt.rcParams.update(PAPER_RC)
    plt.rcParams["text.usetex"] = enabled
    error = None
    if enabled:
        probe = plt.figure(figsize=(1, .4))
        try:
            probe.text(.05, .3, r"$\eta=10^{-5}$; GRPO")
            probe.canvas.draw()
        except (RuntimeError, FileNotFoundError) as exc:
            if tex is True:
                raise
            enabled, error = False, str(exc).splitlines()[0]
            plt.rcParams["text.usetex"] = False
        finally:
            plt.close(probe)
    return dict(usetex=enabled, fallback_reason=error, reference=PAPER_URL)


def scientific(value):
    exponent = int(math.floor(math.log10(value)))
    mantissa = value / 10**exponent
    return rf"$10^{{{exponent}}}$" if abs(mantissa - 1) < 1e-8 else rf"${mantissa:g}\!\times\!10^{{{exponent}}}$"


def pair(*, height=3.05, sharey=False):
    fig, axes = plt.subplots(1, 2, figsize=(7.14, height), sharey=sharey)
    fig.subplots_adjust(left=.09, right=.985, bottom=.19, top=.78, wspace=.3)
    for axis in axes:
        axis.set_box_aspect(AXES_BOX_ASPECT)
        axis.tick_params(direction="out", length=2.5)
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
    return fig, axes


def rate_axis(axis, rates):
    axis.set_xscale("log")
    ticks = np.asarray(rates)[np.linspace(0, len(rates)-1, min(4, len(rates))).round().astype(int)] if len(rates) else []
    axis.set_xticks(ticks)
    axis.set_xticklabels([scientific(rate) for rate in ticks])
    axis.xaxis.set_minor_formatter(NullFormatter())
    axis.grid(True, which="minor", axis="x", color=".9", alpha=.5, linewidth=.3, linestyle="--")
    axis.set_xlabel(r"Learning rate $\eta$")
    if len(rates):
        axis.set_xlim(min(rates) / 1.25, max(rates) * 1.25)


def empty(axis, message="No observations yet"):
    axis.text(.5, .5, message, transform=axis.transAxes, ha="center", va="center", color=".4", fontsize=8)


def export_figure(fig, directory, stem):
    from pathlib import Path

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for extension in ("pdf", "svg", "png"):
        path = directory / f"{stem}.{extension}"
        fig.savefig(path)
        paths.append(path)
    return paths
