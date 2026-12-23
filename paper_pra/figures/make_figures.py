#!/usr/bin/env python3
"""Data figures of the Physical Review A version, drawn from the stored runs in results/. Fig. 1 is fig1_concept.tex (pdflatex).

Run with:  python paper_pra/figures/make_figures.py [fig2 fig3 fig4]
Symbols in Fig. 3 are means of the stored values, circles in Fig. 4 are vertices of a parabola through the best amplitude and its two neighbours.
The colours of Figs. 2(c) and 4 and the contour lines are interpolated for display.
"""
import sys
from collections import defaultdict

from scipy.interpolate import Akima1DInterpolator
from scipy.ndimage import gaussian_filter1d

from style import *

NDARK, SEED = 99, 198305900                                # number of dark modes, and the reservoir of flow.jsonl


def panel(fig, l, b, a):
    """Square axes, as in every figure, from the left and bottom edge and the side length in inches."""
    w, h = fig.get_size_inches(); return fig.add_axes([l / w, b / h, a / w, a / h])


def units(ax):
    """The same capacity axis in every line plot."""
    ax.set_ylim(-1.8, 50); ax.set_yticks([0, 10, 20, 30, 40]); ax.tick_params(which="both", direction="out")


def ten(k):
    return rf"$10^{{{k}}}$"


def points(ax, x, Y, c, m=None, scaled=False, lw=1.8, ms=3.9, z=3, bars=True, **k):
    """Means over the reservoirs (rows of Y) at the stored values, with bars from the 16th to the 84th percentile."""
    y = Y.mean(0); lo, hi = np.percentile(Y, [16, 84], 0)
    if bars: ax.errorbar(x, y, yerr=[np.maximum(y - lo, 0), np.maximum(hi - y, 0)], fmt="none", ecolor=c, elinewidth=1.1, capsize=1.8, capthick=1.1, zorder=z)
    ax.plot(x, y, color=c, ls=DASH if scaled else "-", lw=lw, marker=m, ms=ms, mfc="white" if scaled else c, mec=c, mew=1.1 if scaled else 0.5, zorder=z + 0.1, **k)


# --------------------------------------------------------------------------------------------------------- Fig. 2: modes
def flow():
    """Loss rates and relaxation times in steps of all 1023 modes, longest first: equal phases, one reservoir."""
    rows = sorted(J("dark_projection/flow.jsonl"), key=lambda r: r["gamma"])
    return np.array([r["gamma"] for r in rows]), 2 / np.array([r["rates"] for r in rows])


def longest(fam, seed=None):
    """Loss rates and the longest relaxation time in steps, one row per reservoir."""
    rows = [r for r in J("dark_projection/rates.jsonl") if r["design"] == fam and seed in (None, r["seed"])]
    g, s = sorted({r["gamma"] for r in rows}), sorted({r["seed"] for r in rows})
    d = {(r["seed"], r["gamma"]): 2 / r["slowest"] for r in rows}
    return np.array(g), np.array([[d[q, k] for k in g] for q in s])


def slow(fam):
    """Loss rates and eigenvalues of the 99 slowest modes of the mean step: array (reservoir, loss rate, mode)."""
    rows = [r for r in J("dark_projection/spectrum.jsonl") if r["design"] == fam]
    g, s = sorted({r["gamma"] for r in rows}), sorted({r["seed"] for r in rows})
    d = {(r["seed"], r["gamma"]): (np.array(r["re"]) + 1j * np.array(r["im"]))[1:100] for r in rows}
    return np.array(g), np.array([[d[q, k] for k in g] for q in s])


def powers(ax, every=2):
    logticks(ax, "y", every); ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: "1" if v == 1 else ten(round(np.log10(v)))))


def opened(g):
    """0 where the 99 slowest modes still belong to the common stream, 1 where a gap separates them (it opens near a loss rate of 3)."""
    u = np.clip((np.log(g) - np.log(1.6)) / (np.log(5) - np.log(1.6)), 0, 1)
    return u * u * (3 - 2 * u)


def along(ax, x, y, s, slope, c, fs, **k):
    """A label parallel to a power law of the given exponent."""
    p = ax.transData.transform([(1, 1), (10, 10.0 ** slope)]); d = p[1] - p[0]
    ax.text(x, y, s, color=c, fontsize=fs, rotation=np.degrees(np.arctan2(d[1], d[0])), rotation_mode="anchor", ha=k.pop("ha", "center"), va="center", zorder=9, **k)


def disk(ax, fam, s=3.4, words=False):
    t = np.linspace(0, 2 * np.pi, 400); norm = mc.LogNorm(0.1, 64)
    ax.set_aspect("equal"); ax.set_xlim(-1.01, 1.01); ax.set_ylim(-1.01, 1.01); ax.axis("off")
    ax.fill(np.cos(t), np.sin(t), color="#fafafc", zorder=0); ax.plot(np.cos(t), np.sin(t), color=INK2, lw=1.2, zorder=1)
    ax.plot(0.5 * np.cos(t), 0.5 * np.sin(t), color="#dedee4", lw=0.5, zorder=0.5)
    ax.plot([-1, 1], [0, 0], color="#e4e4ea", lw=0.5, zorder=0.5); ax.plot([0, 0], [-1, 1], color="#e4e4ea", lw=0.5, zorder=0.5)
    g, z = slow(fam)
    for k in range(len(g)):
        w = z[:, k].ravel(); big = fam == "separate" and k >= len(g) - 2    # these dots all fall on the center and get a larger size
        if big: ax.scatter(w.real, w.imag, color="white", s=14, lw=0, zorder=2 + k - 0.1, rasterized=True)
        ax.scatter(w.real, w.imag, c=np.full(len(w), g[k]), cmap=RAMP[fam], norm=norm, s=11 if big else s, lw=0, alpha=1 if big else 0.8, zorder=2 + k, rasterized=True)
    ax.plot(1, 0, "o", ms=5, mfc="white", mec=INK, mew=1.2, zorder=20, clip_on=False)
    if words:
        ax.text(0, 0, "lost", color=INK2, fontsize=8.6, ha="center", va="center", zorder=21, bbox=dict(fc="#fafafc", ec="none", pad=1.2))
        q = np.radians(225); ax.text(1.075 * np.cos(q), 1.075 * np.sin(q), "kept", color=INK2, fontsize=8.6, rotation=-45, rotation_mode="anchor", ha="center", va="center")


def disks(fig, h, x0, d, dx, y0, ysub):
    """Both disks, with a small strip below each one: light means weak loss, dark means strong loss."""
    W = fig.get_figwidth()
    for k, fam in enumerate(("separate", "shared")):
        x = x0 + k * dx
        ax = panel(fig, x, y0, d); disk(ax, fam, words=k == 1)
        below(fig, x + d / 2, ysub, "ab"[k], N[fam])
        w = 0.55; b = fig.add_axes([(x + d / 2 - w / 2) / W, (y0 - 0.19) / h, w / W, 0.065 / h]); b.axis("off")
        b.imshow(np.linspace(0, 1, 256)[None], cmap=RAMP[fam], aspect="auto", extent=(0, 1, 0, 1))
        for q, t, a in ((-0.09, "weak loss", "right"), (1.09, "strong loss", "left")):
            b.text(q, 0.42, t, ha=a, va="center", fontsize=8.2, color=INK, transform=b.transAxes)


def split(ax, fs=8.4, w=0.03, labels=((135, 14.5), (140, 0.091), (13, 0.0045))):
    """Modes per decade of relaxation time of all 1023 modes at 81 loss rates, kernel of w decades, darker for more modes."""
    g, L = flow(); lo, hi, m = -4, 4, 1600; x = np.geomspace(g[0], g[-1], 700); dy = (hi - lo) / m
    F = Akima1DInterpolator(np.log(g), np.log10(L), axis=0)(np.log(x))
    def density(V):
        d = np.zeros((len(x), m)); q = (V - lo) / dy - 0.5; j = np.floor(q).astype(int); f = q - j; r = np.arange(len(x))[:, None] * np.ones_like(j)
        for a, u in ((j, 1 - f), (j + 1, f)):
            np.add.at(d, (r, np.clip(a, 0, m - 1)), u * ((a >= 0) & (a < m)))
        return gaussian_filter1d(d, w / dy, axis=1, mode="constant") / dy
    a, b = density(F[:, :NDARK]), density(F[:, NDARK:]); s = opened(x)[:, None]
    norm = lambda top: mc.LogNorm(4, top, clip=True); paint = lambda cm, d, top: cm(norm(top)(np.maximum(d, 1e-9)))[..., :3]
    one = paint(BRIGHT, a + b, 3000); dark = paint(DARK, a, 250); two = dark * paint(BRIGHT, b, 3000)
    img = (1 - s[..., None]) * one + s[..., None] * two; veil = (2.0 * s * (1 - s))[..., None] * (1 - dark.min(2, keepdims=True))
    img = img + (1 - img) * veil                             # the change of colour runs through a light tone
    ax.pcolormesh(x, 10 ** (lo + dy * (np.arange(m) + 0.5)), np.clip(img, 0, 1).transpose(1, 0, 2), shading="nearest", rasterized=True)
    gi, S = longest("separate", SEED); ax.plot(gi, S[0], color="#a8321c", lw=2.4, zorder=2.3, path_effects=halo(3.6)); ax.set_axisbelow(False)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.1, 1000); ax.set_ylim(1e-4, 1e4); logticks(ax, "x", plain=True); powers(ax)
    ax.set_xlabel(LOSS); ax.set_ylabel("Relaxation time (steps)", labelpad=1)
    ax.figure.canvas.draw()
    along(ax, *labels[0], r"\textbf{99 dark modes}", 1, C["shared"], fs, path_effects=halo())
    along(ax, *labels[1], "independent decay", -1, "#a8321c", 8, path_effects=halo())
    along(ax, *labels[2], r"\textbf{924 bright modes}", -1, "#b4590a", fs, path_effects=halo())


def fig2():
    """Eigenvalues of one step for two channels, and the relaxation times of all modes of one equal-phase reservoir."""
    a, b = 1.74, 0.58; h = b + a + 0.07; l = 0.03 + 2 * a + 0.14 + 0.72; fig = plt.figure(figsize=(l + a + 0.14, h))
    with mpl.rc_context({"savefig.dpi": 600}):             # for the rasterized layers
        disks(fig, h, 0.03, a, a + 0.14, b, 0.06)
        split(panel(fig, l, b, a)); below(fig, l + a / 2, 0.06, "c", "equal phases, all modes")
        save(fig, "fig2_modes")


# ------------------------------------------------------------------------------------------- Fig. 3: capacity
def capacities():
    """Loss rates and linear memory capacity (first 300 delays) of the eight reservoirs, for every channel."""
    D = defaultdict(lambda: defaultdict(dict))
    for r in J("dark_projection/memory.jsonl") + J("jump_families/memory.jsonl") + J("review_runs/extend.jsonl"):
        if r["gamma"] <= (256 if r["design"] in ("signed", "pair") else 64):
            D[r["design"]][r["gamma"]][r["seed"]] = sum(r["memory"])
    return {f: (np.array(sorted(d)), np.array([[d[g][s] for g in sorted(d)] for s in sorted(d[min(d)])])) for f, d in D.items()}


def orders(fam, fixed):
    """Exact five-spin results of one channel by loss rate, sorted by lifetime: mean memory lifetime, and capacity of each reservoir."""
    amp = lambda g: 1.0 if fixed else min(1.0, g ** (-0.5 if fam == "signed" else 0.5))
    by = defaultdict(list)
    for r in J("lifetime/lifetime.jsonl"):
        if r["design"] == fam and "t_mem" in r and abs(r["eta"] - amp(r["gamma"])) < 1e-12: by[r["gamma"]].append(r)
    if not fixed: by = {g: v for g, v in by.items() if (g <= 1 if fam == "separate" else g > 1)}      # elsewhere both amplitudes coincide
    t = np.array([np.mean([r["t_mem"] for r in v]) for v in by.values()]); M = np.array([[r["memory"] for r in sorted(v, key=lambda r: r["seed"])] for v in by.values()]).T
    k = np.argsort(t); return t[k], M[:, k]


def line(ax, x, Y, fam, scaled=False, z=3):
    """One curve of Fig. 3 in the colour and with the symbol of its channel."""
    points(ax, x, Y, C[fam], MARK[fam], scaled=scaled, lw=1.5, ms=3.0 if fam == "signed" else 3.4, z=z)


def key(c, m=None, scaled=False, ls=None, lw=1.5):
    """Legend entry of Fig. 3."""
    return Line2D([], [], color=c, ls=ls or (DASH if scaled else "-"), lw=lw, marker=m, ms=3.0 if m == "D" else 3.4, mfc="white" if scaled else c, mec=c, mew=1.1 if scaled else 0.5)


def legend(ax, entries, **k):
    """Small legend inside a panel, entries as (name, line)."""
    ax.legend([e[1] for e in entries], [e[0] for e in entries], **{**dict(loc="upper left", fontsize=7.4, handlelength=1.7, handletextpad=0.4, borderpad=0.32, labelspacing=0.2, borderaxespad=0.4), **k})


def storing(ax):
    """Capacity of all eight channels at the fixed amplitude."""
    D = capacities()
    for fam in ("dephasing", "gainloss", "exchange", "pair", "groups"):
        g, Y = D[fam]; ax.plot(g, Y.mean(0), color=GREY, lw=1.1, zorder=2)
    for fam in ("separate", "signed", "shared"): line(ax, *D[fam], fam, z=4)
    ax.set_xscale("log"); ax.set_xlim(0.075, 350); logticks(ax, "x", plain=True); ax.set_xlabel(LOSS)
    legend(ax, [("equal", key(C["shared"], "o")), ("opposite", key(C["signed"], "D")), ("independent", key(C["separate"], "s"))])


def mixing(ax):
    """Mean number of combined inputs against the prediction of Theorem 1, one symbol per reservoir and loss rate, fixed amplitude."""
    x = np.array([0.3, 3e3]); ax.plot(x, x, color=INK2, lw=1.2, zorder=2)
    for fam in ("separate", "signed"):
        R = [r for r in J("lifetime/lifetime.jsonl") + J("lifetime/far.jsonl") if r["design"] == fam and r["eta"] == 1.0 and "t_mem" in r]
        ax.plot([r["s"] * r["t_mem"] for r in R], [r["mean_order"] for r in R], ls="none", marker=MARK[fam], ms=3.0 if fam == "signed" else 3.2, mfc=C[fam], mec="white", mew=0.3, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(4e-4, 1500); ax.set_ylim(0.65, 1000); logticks(ax, "x", 2, plain=True); logticks(ax, "y", plain=True)
    ax.set_xlabel(r"Predicted number $s\,t_{\mathrm{mem}}$"); ax.set_ylabel(r"Combined inputs $\bar D$", labelpad=0)
    legend(ax, [("opposite", key(C["signed"], "D", ls="none")), ("independent", key(C["separate"], "s", ls="none")), ("Theorem 1", key(INK2, lw=1.2))])


def writing(ax):
    """Exact capacity against the memory lifetime."""
    for fam in ("separate", "signed"):
        for fixed in (True, False): line(ax, *orders(fam, fixed), fam, scaled=not fixed)
    ax.set_xscale("log"); ax.set_xlim(0.75, 7e3); logticks(ax, "x", plain=True); ax.set_xlabel(r"Lifetime $t_{\mathrm{mem}}$ (steps)")
    legend(ax, [(r"scaled $\eta$", key(INK2, "o", True)), (r"fixed $\eta$", key(INK2, "o"))], loc="center right", bbox_to_anchor=(1, 0.53))


def reading(ax):
    """Recovered capacity against the number of shots."""
    rows = J("clock/replay_shots.jsonl")
    for fam, rule, g in (("shared", "fixed", 64.0), ("separate", "gentle_weak", 1 / 32), ("signed", "gentle_strong", 64.0)):
        R = [r for r in rows if (r["design"], r["rule"], r["gamma"]) == (fam, rule, g)]; assert len(R) == 8
        line(ax, np.array(R[0]["shots"], float), np.array([r["memory"] for r in R]), fam, scaled=rule != "fixed")
    ax.set_xscale("log"); ax.set_xlim(6e2, 5.6e8); ax.set_xlabel("Shots per setting")
    ax.set_xticks([1e4, 1e6, 1e8], [ten(k) for k in (4, 6, 8)]); ax.set_xticks([1e3, 1e5, 1e7], minor=True); ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    legend(ax, [("independent", key(C["separate"], "s", True)), ("opposite", key(C["signed"], "D", True)), ("equal", key(C["shared"], "o"))])


def grid(ax):
    ax.grid(True, which="major", color="#dedede", lw=0.5, ls=(0, (4, 2)))


def fig3():
    """Storing, the test of Theorem 1, writing and reading in one row."""
    l, gaps, b, top = 0.41, (0.52, 0.43, 0.11), 0.56, 0.05; a = (PAGE - l - sum(gaps) - 0.04) / 4; h = b + a + top; fig = plt.figure(figsize=(PAGE, h)); x = l
    for k, draw in enumerate((storing, mixing, writing, reading)):
        ax = panel(fig, x, b, a); draw(ax); grid(ax); below(fig, x + a / 2, 0.05, "abcd"[k], ("storing", "mixing", "writing", "reading")[k])
        ax.xaxis.set_label_coords(0.5, -0.30 / a); ax.xaxis.label.set_va("baseline")
        if k != 1: ax.set_ylim(-1.5, 48); ax.set_yticks([0, 10, 20, 30, 40])
        if k in (0, 2): ax.set_ylabel(UNITS, labelpad=1)
        ax.tick_params(labelleft=k < 3); x += a + (gaps + (0,))[k]
    save(fig, "fig3_capacity")


# ----------------------------------------------------------------------------------------------------- Fig. 4: landscape
def landscape(fam, key):
    """Mean capacity over four reservoirs on the grid of loss rate and amplitude, both as base-2 logarithms."""
    D = defaultdict(list)
    for r in J("amplitude_map/map.jsonl"):
        if r["design"] == fam and r["gamma"] > 1 / 256: D[r["gamma"], r["eta"]].append(r[key])      # below, the washout is too short
    g, e = sorted({k[0] for k in D}), sorted({k[1] for k in D})
    return np.log2(g), np.log2(e), np.array([[np.mean(D[x, y]) for x in g] for y in e])


def best_amplitude(e, Z):
    """Vertex of the parabola through the best grid point and its two neighbours, at each loss rate."""
    out = []
    for z in Z.T:
        k = int(np.argmax(z)); b = e[k]
        if 0 < k < len(e) - 1: b += 0.5 * (z[k - 1] - z[k + 1]) / (z[k - 1] - 2 * z[k] + z[k + 1]) * (e[1] - e[0])
        out.append(b)
    return np.array(out)


EDGE = [pe.Stroke(linewidth=2.9, foreground="#21102b", alpha=0.75), pe.Normal()]      # keeps a white line visible on white


def fig4():
    """One column: a channel in each column, exact values and two numbers of shots in the rows, so that all panels share their axes."""
    a, l, b, gx, gy = 1.08, 0.53, 0.40, 0.16, 0.09; h = b + 3 * a + 2 * gy + 0.21; fig = plt.figure(figsize=(COL, h))
    frac = {-6: "1/64", -4: "1/16", -2: "1/4", 0: "1", 2: "4", 4: "16", 6: "64", 8: "256"}
    for j, fam in enumerate(("separate", "signed")):
        for i, (key_, name) in enumerate((("exact", "exact"), ("shots_100000000", r"$10^8$ shots"), ("shots_1000000", r"$10^6$ shots"))):
            ax = panel(fig, l + j * (a + gx), b + (2 - i) * (a + gy), a); ax.tick_params(which="both", direction="out")
            g, e, Z = landscape(fam, key_); xx, ee = np.linspace(g[0], g[-1], 300), np.linspace(e[0], e[-1], 300)
            Zf = PchipInterpolator(g, PchipInterpolator(e, Z, axis=0)(ee), axis=1)(xx)
            im = ax.imshow(Zf, origin="lower", aspect="auto", extent=(g[0], g[-1], e[0], e[-1]), cmap=MEMORY, vmin=0, vmax=45, interpolation="bilinear")
            ax.contour(xx, ee, Zf, levels=[10, 20, 30, 40], colors="white", linewidths=0.8)
            x = g[[0, -1]]; ax.plot(x, (0.5 if fam == "separate" else -0.5) * x, color="white", lw=1.8, ls=(0, (2.6, 1.2)), path_effects=EDGE)
            if i: ax.plot(g, best_amplitude(e, Z), "o", ms=4.2, mfc="white", mec="#21102b", mew=1.0, zorder=6, clip_on=False)
            ax.set_xlim(g[0], g[-1]); ax.set_ylim(e[0], e[-1])
            ax.set_yticks([-6, -4, -2, 0], [frac[k] for k in (-6, -4, -2, 0)])
            t = [k for k in frac if g[0] <= k <= g[-1]]; ax.set_xticks(t, [frac[k] for k in t])
            ax.tick_params(labelleft=j == 0, labelbottom=i == 2)
            tag(ax, f"({'abcdef'[2 * i + j]}) {name}", right=j == 0)
            if i == 0: ax.set_title(N[fam], pad=4)
            if i == 2: ax.set_xlabel(LOSS, va="baseline"); ax.xaxis.set_label_coords(0.5, -0.30)
    fig.text(0.005, (b + 1.5 * a + gy) / h, r"Input amplitude $\eta$", rotation=90, ha="left", va="center", fontsize=9)
    cbar(fig, im, [(l + 2 * a + gx + 0.08) / COL, b / h, 0.08 / COL, (3 * a + 2 * gy) / h], UNITS, [0, 10, 20, 30, 40], horizontal=False)
    save(fig, "fig4_landscape")


if __name__ == "__main__":
    for name in sys.argv[1:] or [f"fig{k}" for k in range(2, 5)]: globals()[name]()
