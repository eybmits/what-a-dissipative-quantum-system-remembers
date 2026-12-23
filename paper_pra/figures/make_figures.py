#!/usr/bin/env python3
"""Data figures of the Physical Review A version, drawn from the stored runs in results/. Fig. 1 is fig1_concept.tex (pdflatex).

Run with:  python paper_pra/figures/make_figures.py [fig2 fig6 ...]
Lines and colours are interpolated between the stored loss rates for display only. Every number in the text uses the stored values.
"""
import sys
from collections import defaultdict

from scipy.interpolate import Akima1DInterpolator
from scipy.ndimage import gaussian_filter1d

from style import *

NDARK, SEED = 99, 198305900                                # number of dark modes, and the reservoir of flow.jsonl
title = lambda f: N[f][0].upper() + N[f][1:]


def panel(fig, h, l, b, w, t):
    """Axes from the left and bottom edge, width and top edge, all in inches."""
    return fig.add_axes([l / fig.get_figwidth(), b / h, w / fig.get_figwidth(), (t - b) / h])


def units(ax):
    """The same capacity axis in every line plot."""
    grid(ax); ax.set_ylim(0, 45); ax.set_yticks([0, 15, 30, 45])


def ten(k):
    """Power of ten with the exponent at 6.6 pt."""
    return rf"10\raisebox{{0.55ex}}{{\fontsize{{6.6}}{{7}}\selectfont ${k}$}}"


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


def disk(ax, fam, s=2.4, words=False):
    t = np.linspace(0, 2 * np.pi, 400); norm = mc.LogNorm(0.1, 64)
    ax.set_aspect("equal"); ax.set_xlim(-1.03, 1.03); ax.set_ylim(-1.03, 1.03); ax.axis("off")
    ax.fill(np.cos(t), np.sin(t), color="#fafafc", zorder=0); ax.plot(np.cos(t), np.sin(t), color=INK2, lw=0.7, zorder=1)
    ax.plot(0.5 * np.cos(t), 0.5 * np.sin(t), color="#dedee4", lw=0.5, zorder=0.5)
    ax.plot([-1, 1], [0, 0], color="#e4e4ea", lw=0.5, zorder=0.5); ax.plot([0, 0], [-1, 1], color="#e4e4ea", lw=0.5, zorder=0.5)
    g, z = slow(fam)
    for k in range(len(g)):
        w = z[:, k].ravel(); big = fam == "separate" and k >= len(g) - 2    # these dots all fall on the center and get a larger size
        if big: ax.scatter(w.real, w.imag, color="white", s=14, lw=0, zorder=2 + k - 0.1, rasterized=True)
        ax.scatter(w.real, w.imag, c=np.full(len(w), g[k]), cmap=RAMP[fam], norm=norm, s=9 if big else s, lw=0, alpha=1 if big else 0.8, zorder=2 + k, rasterized=True)
    ax.plot(1, 0, "o", ms=3.8, mfc="white", mec=INK, mew=0.8, zorder=20, clip_on=False)
    if words:
        ax.text(0, 0, "lost", color=INK3, fontsize=7.2, ha="center", va="center", zorder=21, bbox=dict(fc="#fafafc", ec="none", pad=1.2))
        q = np.radians(225); ax.text(1.075 * np.cos(q), 1.075 * np.sin(q), "kept", color=INK3, fontsize=7.2, rotation=-45, rotation_mode="anchor", ha="center", va="center")


def disks(fig, h, x0, d, dx, y0, ytitle):
    """Both disks, with a small strip below each one: light means weak loss, dark means strong loss."""
    W = PAGE
    for k, fam in enumerate(("separate", "shared")):
        x = x0 + k * dx
        ax = fig.add_axes([x / W, y0 / h, d / W, d / h]); disk(ax, fam, words=k == 1)
        fig.text((x + 0.02) / W, ytitle / h, rf"\textbf{{({'ab'[k]})}}\enspace {title(fam)}", fontsize=8.2)
        w = 0.55; b = fig.add_axes([(x + d / 2 - w / 2) / W, (y0 - 0.17) / h, w / W, 0.055 / h]); b.axis("off")
        b.imshow(np.linspace(0, 1, 256)[None], cmap=RAMP[fam], aspect="auto", extent=(0, 1, 0, 1))
        for q, t, a in ((-0.09, "weak loss", "right"), (1.09, "strong loss", "left")):
            b.text(q, 0.42, t, ha=a, va="center", fontsize=7, color=INK3, transform=b.transAxes)


RAMP_DARK = ramp("dark", ["#ffffff", "#b5e3db", "#4dbba9", "#0a8a75", "#034a3f"])


def split(ax, fs=8.2, w=0.03, labels=((95, 10.5), (95, 0.115), (13, 0.0051))):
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
    one = paint(GREYS, a + b, 3000); dark = paint(RAMP_DARK, a, 250); two = dark * paint(GREYS, b, 3000)
    img = (1 - s[..., None]) * one + s[..., None] * two; veil = (2.0 * s * (1 - s))[..., None] * (1 - dark.min(2, keepdims=True))
    img = img + (1 - img) * veil                             # the change of colour runs through a light tone
    ax.pcolormesh(x, 10 ** (lo + dy * (np.arange(m) + 0.5)), np.clip(img, 0, 1).transpose(1, 0, 2), shading="nearest", rasterized=True)
    gi, S = longest("separate", SEED); ax.plot(gi, S[0], color=C["separate"], lw=1.5, zorder=5, path_effects=halo(2.6))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.1, 1000); ax.set_ylim(1e-4, 1e4); logticks(ax, "x", plain=True); powers(ax); box(ax)
    ax.set_xlabel(LOSS); ax.set_ylabel("Relaxation time (steps)", labelpad=1)
    ax.figure.canvas.draw()
    along(ax, *labels[0], r"\textbf{99 dark modes}", 1, tone(C["shared"], -0.35), fs, path_effects=halo())
    along(ax, *labels[1], "independent decay", -1, C["separate"], 7.4, path_effects=halo())
    along(ax, *labels[2], r"\textbf{924 bright modes}", -1, SLATE, fs, path_effects=halo())


def fig2():
    """Eigenvalues of one step for two channels, and the relaxation times of all modes of one equal-phase reservoir."""
    h = 2.42; fig = plt.figure(figsize=(PAGE, h)); ty = h - 0.12; l = 4.52
    with mpl.rc_context({"savefig.dpi": 600}):             # for the rasterized layers
        disks(fig, h, 0.03, 1.9, 2.05, 0.27, ty)
        split(fig.add_axes([l / PAGE, 0.38 / h, (PAGE - l - 0.14) / PAGE, (h - 0.25 - 0.38) / h]))
        fig.text(l / PAGE, ty / h, r"\textbf{(c)}\enspace Equal phases, all modes", fontsize=8.2)
        save(fig, "fig2_modes")


# ------------------------------------------------------------------------------------------- Fig. 3: capacity by channel
def capacities():
    """Loss rates and linear memory capacity (first 300 delays) of the eight reservoirs, for every channel."""
    D = defaultdict(lambda: defaultdict(dict))
    for r in J("dark_projection/memory.jsonl") + J("jump_families/memory.jsonl") + J("review_runs/extend.jsonl"):
        if r["gamma"] <= (256 if r["design"] in ("signed", "pair") else 64):
            D[r["design"]][r["gamma"]][r["seed"]] = sum(r["memory"])
    return {f: (np.array(sorted(d)), np.array([[d[g][s] for g in sorted(d)] for s in sorted(d[min(d)])])) for f, d in D.items()}


def fig3():
    """Each panel highlights one channel, with every reservoir as a thin line, against the means of all others in grey."""
    D, h = capacities(), 2.42
    fig = plt.figure(figsize=(PAGE, h))
    for i, fam in enumerate(ORDER):
        r, c = divmod(i, 4); b = 1.42 - r * 1.05
        ax = panel(fig, h, 0.36 + c * 1.69, b, 1.55, b + 0.80); units(ax)
        for f in ORDER:
            ax.plot(D[f][0], D[f][1].mean(0), color=RULE, lw=0.8, zorder=1)
        g, Y = D[fam]; m = Y.mean(0); k = int(m.argmax())
        ax.plot(g, Y.T, color=tone(C[fam], 0.35), lw=0.45, alpha=0.75, zorder=2)
        ax.plot(g, m, color=C[fam], lw=1.8, zorder=4, path_effects=halo(3) if fam != "dephasing" else None, clip_on=fam != "dephasing")
        if fam != "dephasing":
            ax.plot(g[k], m[k], "o", ms=4.6, mfc=C[fam], mec="white", mew=0.9, zorder=5)
            ax.annotate(f"{m[k]:.1f}", (g[k], m[k]), xytext={"signed": (0, -11.5), "groups": (5, -2.6)}.get(fam, (2 if k == 0 else 0, 5.5)),
                        textcoords="offset points", ha="left" if k == 0 or fam == "groups" else "center", fontsize=7.4, path_effects=halo())
        ax.set_xscale("log"); ax.set_xlim(0.085, 330)
        logticks(ax, "x", plain=True); letter(ax, "abcdefgh"[i], title(fam), dy=4)
        ax.tick_params(labelleft=c == 0, labelbottom=r == 1)
        if c == 0: ax.set_ylabel(UNITS)
        if r: ax.set_xlabel(LOSS)
    save(fig, "fig3_capacity")


# ----------------------------------------------------------------------------------------------- Fig. 4: memory lifetime
def orders(fam, fixed):
    """Exact five-spin results of one channel by loss rate, averaged over the reservoirs: memory lifetime and capacity."""
    amp = lambda g: 1.0 if fixed else min(1.0, g ** (-0.5 if fam == "signed" else 0.5))
    by = defaultdict(list)
    for r in J("lifetime/lifetime.jsonl"):
        if r["design"] == fam and "t_mem" in r and abs(r["eta"] - amp(r["gamma"])) < 1e-12: by[r["gamma"]].append(r)
    if not fixed: by = {g: v for g, v in by.items() if (g <= 1 if fam == "separate" else g > 1)}      # elsewhere both amplitudes coincide
    M = np.array([[np.mean([r[k] for r in v]) for k in ("t_mem", "memory")] for v in by.values()])
    return M[np.argsort(M[:, 0])].T


HC = 2.1                                                  # height of the two single-column figures
AMPLITUDES = [H(INK3, ls=DASH, m="o", ms=3.6, lw=1.4), H(INK3, lw=1.4)], ["scaled amplitude", "fixed amplitude"]


def column():
    """The one panel of a single-column figure, the same in Figs. 4 and 5."""
    fig = plt.figure(figsize=(COL, HC)); ax = panel(fig, HC, 0.40, 0.37, COL - 0.46, HC - 0.07); units(ax); ax.set_ylabel(UNITS)
    ax.legend(*AMPLITUDES, loc="upper left", bbox_to_anchor=(0.01, 1.02), borderaxespad=0, fontsize=7.4, handlelength=2.6)
    return fig, ax


def fig4():
    """Exact capacity against the memory lifetime, means of eight reservoirs."""
    fig, ax = column()
    for fam in ("separate", "signed"):
        for fixed in (True, False):
            t, m = orders(fam, fixed); x = np.linspace(np.log(t[0]), np.log(t[-1]), 400)
            ax.plot(np.exp(x), PchipInterpolator(np.log(t), m)(x), color=C[fam], ls="-" if fixed else DASH, lw=1.5, zorder=3, dash_capstyle="butt")
            if not fixed: ax.plot(t, m, "o", ms=3.8, mfc=C[fam], mec="white", mew=0.5, zorder=4, clip_on=False)
    ax.set_xscale("log"); ax.set_xlim(0.6, 6e3); logticks(ax, "x", plain=True); ax.set_xlabel("Memory lifetime (steps)")
    note(ax, 9.3, 34.2, "opposite phases", ha="right", c=C["signed"], fs=7.8); note(ax, 20, 28.4, "independent decay", c=C["separate"], fs=7.8)
    save(fig, "fig4_lifetime")


# ------------------------------------------------------------------------------------------------------ Fig. 5: sampling
def fig5():
    """Recovered capacity against shots, means of eight reservoirs with the 16 to 84 percent band."""
    fig, ax = column(); rows = J("clock/replay_shots.jsonl")
    for fam, rule, g in (("separate", "gentle_weak", 1 / 32), ("signed", "gentle_strong", 64.0), ("separate", "fixed", 1 / 32),
                         ("signed", "fixed", 64.0), ("shared", "fixed", 64.0)):
        S = [r for r in rows if (r["design"], r["rule"], r["gamma"]) == (fam, rule, g)]; assert len(S) == 8
        x, Y, scaled = np.array(S[0]["shots"], float), np.array([r["memory"] for r in S]), rule != "fixed"
        ax.fill_between(x, *np.percentile(Y, [16, 84], 0), color=C[fam], alpha=0.13, lw=0)
        ax.plot(x, Y.mean(0), color=C[fam], ls=DASH if scaled else "-", lw=1.5, zorder=3, dash_capstyle="butt")
        if scaled: ax.plot(x, Y.mean(0), "o", ms=3.8, mfc=C[fam], mec="white", mew=0.5, zorder=4, clip_on=False)
    ax.set_xscale("log"); ax.set_xlim(8e2, 4e8); logticks(ax, "x")
    ax.xaxis.set_minor_locator(ticker.NullLocator()); ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: ten(round(np.log10(v)))))
    ax.set_xlabel("Shots per setting")
    note(ax, 3.4e8, 35.6, "independent decay", ha="right", c=C["separate"], fs=7.8); note(ax, 3.4e8, 19.4, "opposite phases", ha="right", c=C["signed"], fs=7.8)
    note(ax, 3.4e8, 4.2, "equal phases", ha="right", c=C["shared"], fs=7.8)
    save(fig, "fig5_sampling")


# ----------------------------------------------------------------------------------------------------- Fig. 6: landscape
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


EDGE = [pe.Stroke(linewidth=2.3, foreground="#1a1f57", alpha=0.7), pe.Normal()]      # keeps a white line visible on white


def fig6():
    h = 2.62; fig = plt.figure(figsize=(PAGE, h)); frac = {-6: "1/64", -4: "1/16", -2: "1/4", 0: "1", 2: "4", 4: "16", 6: "64"}
    for i, fam in enumerate(("separate", "signed")):
        for j, (key, name) in enumerate((("exact", "exact"), ("shots_100000000", r"$10^8$ shots"), ("shots_1000000", r"$10^6$ shots"))):
            b = 1.63 - i * 1.13; ax = panel(fig, h, 0.46 + j * 2.05, b, 1.91, b + 0.79); box(ax)
            g, e, Z = landscape(fam, key); gx, ex = np.linspace(g[0], g[-1], 300), np.linspace(e[0], e[-1], 300)
            Zf = PchipInterpolator(g, PchipInterpolator(e, Z, axis=0)(ex), axis=1)(gx)
            im = ax.imshow(Zf, origin="lower", aspect="auto", extent=(g[0], g[-1], e[0], e[-1]), cmap=MEMORY, vmin=0, vmax=45, interpolation="bilinear")
            ax.contour(gx, ex, Zf, levels=[10, 20, 30, 40], colors="white", linewidths=0.7)
            x = g[[0, -1]]; ax.plot(x, (0.5 if fam == "separate" else -0.5) * x, color="white", lw=1.3, ls=DASH,
                                    path_effects=EDGE)
            if j: ax.plot(g, best_amplitude(e, Z), "o", ms=4, mfc="white", mec="#1a1f57", mew=0.8, zorder=6, clip_on=False)
            ax.set_xlim(g[0], g[-1]); ax.set_ylim(e[0], e[-1])
            ax.set_yticks([-6, -4, -2, 0]); ax.set_yticklabels([frac[k] for k in (-6, -4, -2, 0)])
            t = [k for k in frac if g[0] <= k <= g[-1]]; ax.set_xticks(t); ax.set_xticklabels([frac[k] for k in t])
            letter(ax, "abcdef"[3 * i + j], f"{title(fam)}, {name}", dy=4)
            ax.tick_params(labelleft=j == 0)
            if j == 0: ax.set_ylabel(r"Input amplitude $\eta$")
            if i: ax.set_xlabel(LOSS)
    fig.legend([H("white", ls=DASH, lw=1.3, path_effects=EDGE), H(INK2, ls="", m="o", mfc="white", mec="#1a1f57", ms=4.2)], [r"scaled amplitude, $\nu=1$", "best amplitude at each loss rate"],
               loc="lower center", ncol=2, bbox_to_anchor=(0.49, -0.02), fontsize=7.4, handlelength=3.4)
    cbar(fig, im, [6.58 / PAGE, 0.50 / h, 0.09 / PAGE, 1.92 / h], UNITS, [0, 15, 30, 45], horizontal=False)
    save(fig, "fig6_landscape")


if __name__ == "__main__":
    for name in sys.argv[1:] or [f"fig{k}" for k in range(2, 7)]: globals()[name]()
