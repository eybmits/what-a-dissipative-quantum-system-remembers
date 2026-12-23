"""Style of the data figures and access to results/: Helvetica set by LaTeX, REVTeX widths, one format for every panel."""
import json, os, shutil
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import numpy as np
from matplotlib import colors as mc, patheffects as pe, pyplot as plt, ticker
from matplotlib.lines import Line2D
from scipy.interpolate import PchipInterpolator

if shutil.which("latex") is None:
    os.environ["PATH"] = "/Library/TeX/texbin:" + os.environ["PATH"]
HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "results"
PAGE, COL = 510 / 72.27, 246 / 72.27                      # text width and column width of REVTeX, in inches

# One rule for all figures. Every decay channel keeps its colour, orange is the input and the bright modes.
# Solid lines are the fixed amplitude, dashed lines the scaled one.
INK, INK2, INK3, RULE = "#1a1a1a", "#3f3f3f", "#6f7280", "#d3d4da"
C = {"separate": "#c8553d", "shared": "#16325c", "signed": "#7b5ea7", "dephasing": "#6b7385",
     "groups": "#4f86c6", "pair": "#2a9d8f", "exchange": "#c9852a", "gainloss": "#8f2d56"}
N = {"separate": "independent decay", "exchange": "exchange", "gainloss": "gain and loss", "dephasing": "dephasing",
     "pair": "pairwise decay", "signed": "opposite phases", "groups": "two groups", "shared": "equal phases"}
ORDER = ("separate", "shared", "signed", "dephasing", "groups", "pair", "exchange", "gainloss")
LOSS, UNITS, STEPS = r"Loss rate $\gamma$", "Capacity (units)", "(steps)"
DASH = (0, (3.4, 1.7))
ramp = lambda name, stops: mc.LinearSegmentedColormap.from_list(name, stops)
RAMP = {"separate": ramp("terra", ["#f7d9cf", "#e79a84", "#c8553d", "#8d2f1d", "#4f150b"]),
        "shared": ramp("navy", ["#cfdcec", "#86a6cd", "#3f6ba6", "#16325c", "#081731"])}
MEMORY = ramp("memory", ["#ffffff", "#fbe7c6", "#f4a259", "#c8553d", "#6b2242", "#21102b"])
BRIGHT = ramp("bright", ["#ffffff", "#fde9b8", "#f8c04e", "#ee9420", "#c9660c"])
DARK = ramp("dark", ["#ffffff", "#b9d0ea", "#4f86c6", "#1f4a8a", "#0d2147"])

mpl.rcParams.update({
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{helvet}\usepackage{amsmath}\usepackage{sansmath}"
                           r"\renewcommand{\familydefault}{\sfdefault}\sansmath"
                           r"\DeclareMathSymbol{-}{\mathbin}{operators}{123}",
    "font.family": "sans-serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2, "legend.fontsize": 7, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.55, "axes.axisbelow": True, "axes.grid": False,
    "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.major.size": 2.6, "ytick.major.size": 2.6, "xtick.minor.size": 1.4, "ytick.minor.size": 1.4,
    "xtick.major.width": 0.55, "ytick.major.width": 0.55, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.major.pad": 2.4, "ytick.major.pad": 2.4, "axes.labelpad": 2.6, "lines.linewidth": 1.4,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "legend.frameon": False,
    "legend.handlelength": 1.6, "legend.handletextpad": 0.5, "legend.labelspacing": 0.3, "legend.columnspacing": 1.3,
    "axes.unicode_minus": False, "savefig.dpi": 300, "pdf.compression": 9, "figure.dpi": 150})


def J(path):
    return [json.loads(l) for l in open(RES / path) if l.strip()]


def tone(c, f):
    rgb = np.array(mc.to_rgb(c))
    return mc.to_hex(rgb + (1 - rgb) * f if f >= 0 else rgb * (1 + f))


def halo(w=2.2, c="white"):
    return [pe.Stroke(linewidth=w, foreground=c), pe.Normal()]


def letter(ax, l, t="", x=0.0, y=1.0, dx=0, dy=6):
    ax.annotate(rf"\textbf{{({l})}}" + (rf"\enspace {t}" if t else ""), xy=(x, y), xycoords="axes fraction", xytext=(dx, dy),
                textcoords="offset points", ha="left", va="baseline", fontsize=8.2, color=INK, annotation_clip=False)


def note(ax, x, y, s, ha="left", va="center", c=INK2, fs=7, coords="data", box=False, **k):
    k.setdefault("path_effects", halo(2.4) if not box else None)
    return ax.text(x, y, s, ha=ha, va=va, color=c, fontsize=fs,
                   transform=ax.transData if coords == "data" else ax.transAxes, **k)


def pow2(v):
    v = float(v)
    return f"{v:g}" if v >= 1 or v == 0.1 or v == 0.5 else rf"$1/{round(1 / v)}$" if abs(1 / v - round(1 / v)) < 1e-6 else f"{v:g}"


def logticks(ax, which="x", every=1, plain=False):
    a = ax.xaxis if which == "x" else ax.yaxis
    a.set_major_locator(ticker.LogLocator(base=10 ** every, numticks=20))
    a.set_minor_locator(ticker.LogLocator(base=10, subs=np.arange(1, 10) if every > 1 else np.arange(2, 10), numticks=60))
    a.set_minor_formatter(ticker.NullFormatter())
    if plain:
        a.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color="#ececef", lw=0.5)


def box(ax):
    for s in ax.spines.values():
        s.set_visible(True)


def H(c, ls="-", lw=1.4, m=None, mfc=None, ms=4, **k):
    return Line2D([], [], color=c, ls=ls, lw=lw, marker=m, mfc=c if mfc is None else mfc, mec=k.pop("mec", c), ms=ms, **k)


def cbar(fig, im, rect, label, ticks=None, labels=None, horizontal=True):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal" if horizontal else "vertical")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=2, width=0.4, pad=1.5, labelsize=7.2)
    if ticks is not None:
        cb.set_ticks(ticks); cb.ax.minorticks_off()
    if labels is not None:
        cb.set_ticklabels(labels)
    cb.set_label(label, fontsize=8, labelpad=2)
    return cb


def smooth(v, w=0.2):
    v = np.asarray(v, float); n = len(v); out = v.copy()
    for i in range(n):
        h = min(w * (i + 1), n - 1 - i)
        if h > 1:
            j = np.arange(-int(np.ceil(h)) + 1, int(np.ceil(h))); q = 1 - np.abs(j) / h
            out[i] = q @ v[i + j] / q.sum()
    return out


def curve(v, w=0.2, n=600):
    y = smooth(v, w); x = np.log(np.arange(1, len(y) + 1)); xf = np.linspace(0, x[-1], n)
    return np.exp(xf), PchipInterpolator(x, y)(xf)


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print("saved", name, flush=True)
