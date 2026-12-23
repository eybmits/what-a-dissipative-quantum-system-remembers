"""Style of the data figures and access to results/: the font of the text, REVTeX widths, framed square panels, one format for all."""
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

# One rule for all figures. The three main decay channels keep their colours, orange is the input and the bright modes.
# Solid lines with filled symbols are the fixed amplitude, dashed lines with open symbols the scaled one.
INK, INK2, INK3, FRAME = "#1a1a1a", "#3f3f3f", "#6b6b6b", "#333333"
C = {"separate": "#c8553d", "shared": "#3a1535", "signed": "#f0953f"}      # every other channel is grey
GREY = "#b3adab"
MARK = {"separate": "s", "shared": "o", "signed": "D"}                         # one symbol per main channel
N = {"separate": "independent decay", "exchange": "exchange", "gainloss": "gain and loss", "dephasing": "dephasing",
     "pair": "pairwise decay", "signed": "opposite phases", "groups": "two groups", "shared": "equal phases"}
ORDER = ("separate", "shared", "signed", "dephasing", "groups", "pair", "exchange", "gainloss")
LOSS, UNITS, STEPS = r"Loss rate $\gamma$", "Capacity (units)", "(steps)"
DASH = (0, (3.0, 1.3))
ramp = lambda name, stops: mc.LinearSegmentedColormap.from_list(name, stops)
RAMP = {"separate": ramp("terra", ["#f7d9cf", "#e79a84", "#c8553d", "#8d2f1d", "#4f150b"]),
        "shared": ramp("navy", ["#cfdcec", "#86a6cd", "#3f6ba6", "#16325c", "#081731"])}
MEMORY = ramp("memory", ["#ffffff", "#fbe7c6", "#f4a259", "#c8553d", "#6b2242", "#21102b"])
BRIGHT = ramp("bright", ["#ffffff", "#fde9b8", "#f8c04e", "#ee9420", "#c9660c"])
DARK = ramp("dark", ["#ffffff", "#b9d0ea", "#4f86c6", "#1f4a8a", "#0d2147"])

mpl.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}", "font.family": "serif",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8.2, "ytick.labelsize": 8.2,
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": FRAME, "xtick.color": FRAME, "ytick.color": FRAME,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.linewidth": 1.1, "axes.axisbelow": True, "axes.grid": False,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.size": 3.4, "ytick.major.size": 3.4, "xtick.minor.size": 1.8,
    "ytick.minor.size": 1.8, "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.minor.width": 0.7, "ytick.minor.width": 0.7,
    "xtick.major.pad": 3, "ytick.major.pad": 3, "axes.labelpad": 2.6, "lines.linewidth": 2.0,
    "legend.fontsize": 8, "legend.frameon": True, "legend.fancybox": True, "legend.framealpha": 0.95, "legend.edgecolor": "#d9d9d9",
    "legend.borderpad": 0.4, "legend.handlelength": 2.0, "legend.handletextpad": 0.5, "legend.labelspacing": 0.28, "legend.borderaxespad": 0.5,
    "axes.unicode_minus": False, "savefig.dpi": 300, "pdf.compression": 9, "figure.dpi": 150})


def J(path):
    return [json.loads(l) for l in open(RES / path) if l.strip()]


def tone(c, f):
    rgb = np.array(mc.to_rgb(c))
    return mc.to_hex(rgb + (1 - rgb) * f if f >= 0 else rgb * (1 + f))


def halo(w=2.2, c="white"):
    return [pe.Stroke(linewidth=w, foreground=c), pe.Normal()]


def below(fig, x, y, l, t):
    """Panel letter and name, centred under the panel, at x and y in inches."""
    w, h = fig.get_size_inches(); fig.text(x / w, y / h, f"({l}) {t}", ha="center", va="baseline", fontsize=9, color=INK)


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


def tag(ax, s, right=False, top=False):
    """Name of a panel in a small white box in one of its corners."""
    ax.text(0.95 if right else 0.05, 0.94 if top else 0.06, s, transform=ax.transAxes, ha="right" if right else "left", va="top" if top else "bottom", fontsize=8,
            zorder=8, bbox=dict(boxstyle="round,pad=0.22,rounding_size=0.15", fc="white", ec="#d9d9d9", lw=0.8, alpha=0.95))


def cbar(fig, im, rect, label, ticks=None, labels=None, horizontal=True):
    cax = fig.add_axes(rect)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal" if horizontal else "vertical")
    cb.outline.set_linewidth(1.1); cb.outline.set_edgecolor(FRAME)
    cb.ax.tick_params(length=3, width=1.0, pad=2, labelsize=8.2, direction="out")
    if ticks is not None:
        cb.set_ticks(ticks); cb.ax.minorticks_off()
    if labels is not None:
        cb.set_ticklabels(labels)
    cb.set_label(label, fontsize=9, labelpad=2)
    return cb


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf", metadata={"CreationDate": None})
    plt.close(fig)
    print("saved", name, flush=True)
