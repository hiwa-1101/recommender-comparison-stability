"""
make_figures.py - draws the five figures of the paper from the values in results/printed/.

These CSV files hold the numbers as the analysis scripts printed them (three or four decimals), so the figures can
be redrawn without the raw data:
  effects.csv   c_tables.py    difference and user interval per comparison, dataset and deployment
  two_way.csv   c_twoway.py    the same for three comparisons, with user and two-way intervals
  levels.csv    r5_contrast.py mean error of AC per group (N, E, O), group shares, constant m0 of AC+P
  parts.csv     c_tables.py    AC - SC on newcomers: total, level part, rest

  python scripts/make_figures.py                 (from the repository root; writes figures/*.png)
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK, BLUE, RED, GREY, LIGHT = "black", "#2B5C8A", "#B03A2E", "#7F7F7F", "#D0D0D0"
DS = ["VG", "Toys", "CDs", "Movies", "Google"]
FULL = dict(VG="Video Games", Toys="Toys and Games", CDs="CDs and Vinyl", Movies="Movies and TV", Google="Google Local")
WRAP = dict(VG="Video\nGames", Toys="Toys and\nGames", CDs="CDs and\nVinyl", Movies="Movies\nand TV", Google="Google\nLocal")
SHADE = ["white", "#A9C1D9", BLUE]                                 # first, second, third deployment
num = lambda v: ("+" if v > 0 else "\u2212" if v < 0 else "") + str(abs(int(v)))  # noqa: E731


def style():
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 10,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "axes.linewidth": 0.8, "legend.frameon": False,
                         "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": True, "hatch.linewidth": 0.6,
                         "savefig.dpi": 400, "savefig.bbox": "tight", "savefig.pad_inches": 0.04})


def plain(ax, digits):
    ax.yaxis.set_major_formatter(lambda v, _: "0" if abs(v) < 1e-9 else f"{v:.{digits}f}".replace("-", "\u2212"))


# ---------------------------------------------------------------- 1. deployments
def fig_design():
    fig, ax = plt.subplots(figsize=(7.05, 2.7), layout="constrained")
    for i, s in enumerate([-2, -1, 0, 1, 2]):
        t0 = 70 + 7.5 * s
        ax.barh(i, t0 - 40, left=40, height=0.55, color=LIGHT, edgecolor=INK, lw=0.7)
        ax.barh(i, 7.5, left=t0, height=0.55, color="white", edgecolor=INK, lw=0.7, hatch="////")
        ax.barh(i, 7.5, left=t0 + 7.5, height=0.55, color=BLUE, edgecolor=INK, lw=0.7)
    ax.set(xlim=(40, 100), ylim=(4.6, -0.6), yticks=range(5), xticks=[40, 55, 62.5, 70, 77.5, 85, 92.5, 100])
    ax.set_xticklabels(["40", "55", "62.5", "70", "77.5", "85", "92.5", "100"])
    ax.set_yticklabels([f"s = {num(s)}" for s in (-2, -1, 0, 1, 2)])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Percentile of the dataset's timestamps")
    ax.set_ylabel("Deployment")
    for x, lo, hi, y, name in ((102.0, -0.3, 2.3, 0.6, "Video Games,\nToys and Games,\nCDs and Vinyl"), (103.6, 1.7, 4.3, 3.4, "Movies and TV,\nGoogle Local")):
        ax.plot([x, x], [lo, hi], color=INK, lw=0.9, clip_on=False)
        ax.text(104.6, y, name, va="center")
    fig.legend(handles=[Patch(facecolor=LIGHT, edgecolor=INK, lw=0.7, label="Base models trained"), Patch(facecolor="white", edgecolor=INK, lw=0.7, hatch="////", label="Combiner fitted"),
                        Patch(facecolor=BLUE, edgecolor=INK, lw=0.7, label="Ratings scored")], loc="outside upper center", ncols=3)
    return fig


# ---------------------------------------------------------------- 2. effects: bars with 95% intervals
def fig_effects(x):
    fig, axs = plt.subplots(2, 3, figsize=(7.05, 4.9), layout="constrained")
    panels = [("AC - SC", DS[:2], 1), ("AC - SC", DS[2:], 2), ("LAST - AC", DS, 2), ("AC+P - AC", DS, 2), ("MEAN - AC", DS, 3), ("AC3 - AC", DS, 2)]
    for i, (ax, (c, group, digits)) in enumerate(zip(axs.flat, panels)):
        z = x[x["comparison"] == c]
        for j, d in enumerate(group):
            for k, r in enumerate(z[z["dataset"] == d].sort_values("target").itertuples()):
                ax.bar(j + (k - 1) * 0.27, r.est, 0.27, color=SHADE[k], edgecolor=INK, lw=0.7)
                ax.errorbar(j + (k - 1) * 0.27, r.est, yerr=[[r.est - r.lo], [r.hi - r.est]], color=INK, lw=0.8, capsize=1.6, capthick=0.8)
        ax.axhline(0, color=INK, lw=0.8)
        ax.margins(y=0.1)
        ax.set_xticks(range(len(group)))
        ax.set_xticklabels([WRAP[d] if len(group) < 5 else {"VG": "VG"}.get(d, d) for d in group])
        ax.tick_params(axis="x", length=0)
        if len(group) == 5:
            ax.tick_params(axis="x", labelsize=8)
        plain(ax, digits)
        ax.set_title(f"({'abcdef'[i]}) " + c.replace(" - ", " \u2212 ") + (", newcomers" if c == "AC - SC" else ""))
    fig.supylabel("Difference in mean squared error (stars\u00b2)", fontsize=10)
    fig.legend(handles=[Patch(facecolor=SHADE[k], edgecolor=INK, lw=0.7, label=t) for k, t in enumerate(("First deployment", "Second deployment", "Third deployment"))],
               loc="outside upper center", ncols=3)
    return fig


# ---------------------------------------------------------------- 3. two kinds of interval
def fig_two_way(w):
    fig, axs = plt.subplots(3, 1, figsize=(7.05, 5.9), sharex=True, layout="constrained")
    for i, (ax, c) in enumerate(zip(axs, ("LAST - AC", "MEAN - AC", "AC+P - AC"))):
        x, ticks, names = 0.0, [], []
        for j, d in enumerate(DS):
            q, x0 = w[(w["comparison"] == c) & (w["dataset"] == d)].sort_values("target"), x
            for r in q.itertuples():
                for off, lo, hi, col, mk in ((-0.15, r.user_lo, r.user_hi, BLUE, "o"), (0.15, r.lo, r.hi, RED, "s")):
                    ax.errorbar(x + off, r.est, yerr=[[r.est - lo], [hi - r.est]], color=col, marker=mk, ms=3.8, lw=1.0, capsize=2.6, capthick=1.0,
                                mfc="white" if lo <= 0 <= hi and not (mk == "s" and r.sig) else col)
                ticks.append(x)
                names.append(num(r.target))
                x += 1
            if i == 2:
                ax.text((x0 + x - 1) / 2, -0.2, FULL[d], transform=ax.get_xaxis_transform(), ha="center", va="top")
            if j < 4:
                ax.axvline(x - 0.25, color=GREY, lw=0.6, ls=":")
            x += 0.5
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(ticks)
        ax.set_xticklabels(names)
        ax.margins(x=0.02, y=0.08)
        plain(ax, 3 if c == "MEAN - AC" else 2)
        ax.set_title(f"({'abc'[i]}) " + c.replace(" - ", " \u2212 "), loc="left")
    fig.supylabel("Difference in mean squared error (stars\u00b2)", fontsize=10)
    fig.supxlabel("Deployment s", fontsize=10)
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=4, lw=1, label="Users resampled"), Line2D([], [], color=RED, marker="s", ms=4, lw=1, label="Users and items resampled"),
                        Line2D([], [], ls="", marker="o", ms=4, mfc="white", mec=INK, label="Open marker: interval contains 0")], loc="outside upper center", ncols=3)
    return fig


# ---------------------------------------------------------------- 4. the moving level error, and what it predicts
def predicted(lev):
    """sum over groups of pi (d^2 - 2 d b), from rounded level errors; no clipping."""
    out, G = [], ["N", "E", "O"]
    for ds, q in lev.groupby("dataset", sort=False):
        q = q.set_index("deployment")
        for s in ([-2, -1, 0] if ds in ("VG", "Toys", "CDs") else [0, 1, 2]):
            b, pi = q.loc[s, G].to_numpy(float), q.loc[s, ["pi_N", "pi_E", "pi_O"]].to_numpy(float)
            past = [j for j in range(s - 1, s - 7, -1) if j in q.index]
            shifts = {"LAST - AC": q.loc[s - 1, G].to_numpy(float), "MEAN - AC": q.loc[past, G].to_numpy(float).mean(axis=0),
                      "AC+P - AC": np.array([float(q.loc[s, "m0"]), 0.0, 0.0])}
            for c, d in shifts.items():
                out.append(dict(dataset=ds, target=s, comparison=c, predicted=float((pi * (d ** 2 - 2 * d * b)).sum())))
    return pd.DataFrame(out)


def fig_level(lev, eff):
    fig = plt.figure(figsize=(7.05, 5.6), layout="constrained")
    top, low = fig.subfigures(2, 1, height_ratios=[1, 1.3])
    axs = top.subplots(1, 5, sharey=True)
    lines = (("N", RED, "-", "o", "Newcomers"), ("O", BLUE, "--", "s", "Others"), ("E", GREY, ":", "^", "Established"))
    for i, (ax, d) in enumerate(zip(axs, DS)):
        q = lev[lev["dataset"] == d].sort_values("deployment")
        ax.axhline(0, color=INK, lw=0.6)
        for g, col, ls, mk, _ in lines:
            ax.plot(q["deployment"], q[g], color=col, ls=ls, marker=mk, ms=3, lw=1.1)
        ax.set_title(("(a) " if i == 0 else "") + FULL[d], fontsize=9)
        ax.set_xticks([-6, -3, 0] if d in DS[:3] else [-6, -3, 0, 2])
        ax.set_xticklabels([num(v) for v in ax.get_xticks()])
    axs[0].set_ylabel("Mean error of AC (stars)")
    plain(axs[0], 1)
    axs[2].set_xlabel("Deployment s")
    top.legend(handles=[Line2D([], [], color=c, ls=ls, marker=mk, ms=4, lw=1.1, label=t) for _, c, ls, mk, t in lines], loc="outside upper center", ncols=3)

    ax, th = low.subplots(1, 2, width_ratios=[1.15, 1])
    p = predicted(lev).merge(eff[["dataset", "target", "comparison", "est"]], on=["dataset", "target", "comparison"])
    ax.plot([-0.027, 0.027], [-0.027, 0.027], color=INK, lw=0.8, zorder=1)
    for c, mk, col in (("LAST - AC", "o", RED), ("MEAN - AC", "s", BLUE), ("AC+P - AC", "^", "white")):
        q = p[p["comparison"] == c]
        ax.scatter(q["predicted"], q["est"], s=20, marker=mk, facecolor=col, edgecolor=INK, linewidths=0.6, label=c.replace(" - ", " \u2212 "), zorder=3)
    k = [-0.02, -0.01, 0, 0.01, 0.02]
    ax.set(xlim=(-0.027, 0.027), ylim=(-0.027, 0.027), xticks=k, yticks=k)
    plain(ax, 2)
    ax.xaxis.set_major_formatter(ax.yaxis.get_major_formatter())
    ax.set_xlabel("Difference predicted from the level error (stars\u00b2)")
    ax.set_ylabel("Observed difference (stars\u00b2)")
    ax.set_title("(b) Predicted and observed effect", fontsize=9)
    ax.legend(loc="lower right")

    r = np.linspace(-1.5, 2.5, 50)
    th.axhline(0, color=INK, lw=0.6)
    th.axvline(0.5, color=GREY, lw=0.8, ls=":")
    th.plot(r, 1 - 2 * r, color=INK, lw=1.3)
    th.plot(0.5, 0, marker="o", ms=5, mfc="white", mec=INK, ls="")
    th.text(-1.35, 0.35, "correction hurts", va="bottom")
    th.text(2.4, -0.35, "correction helps", ha="right", va="top")
    th.text(0.62, 3.1, "b = d/2", va="center")
    th.set(xlim=(-1.5, 2.5), ylim=(-4.2, 4.2), xticks=[-1, 0, 1, 2], yticks=[-4, -2, 0, 2, 4])
    plain(th, 0)
    th.xaxis.set_major_formatter(th.yaxis.get_major_formatter())
    th.set_xlabel("Current error / correction, b/d")
    th.set_ylabel("Change in squared error, \u0394/d\u00b2")
    th.set_title("(c) When a correction helps", fontsize=9)
    return fig, p


# ---------------------------------------------------------------- 5. AC against SC
def fig_parts(q):
    fig, axs = plt.subplots(1, 2, figsize=(7.05, 3.0), gridspec_kw=dict(width_ratios=[6, 9]), layout="constrained")
    for i, (ax, group) in enumerate(zip(axs, (DS[:2], DS[2:]))):
        x, ticks, names = 0.0, [], []
        for d in group:
            z, x0 = q[q["dataset"] == d].sort_values("target"), x
            for r in z.itertuples():
                ax.bar(x - 0.2, r.level_part, 0.38, color=BLUE, edgecolor=INK, lw=0.7)
                ax.bar(x + 0.2, r.rest, 0.38, color="white", edgecolor=INK, lw=0.7, hatch="////")
                ax.plot(x, r.total, marker="D", ms=4, color=RED, mec=INK, mew=0.5, ls="", zorder=4)
                ticks.append(x)
                names.append(num(r.target))
                x += 1
            ax.text((x0 + x - 1) / 2, -0.13, FULL[d], transform=ax.get_xaxis_transform(), ha="center", va="top")
            x += 0.6
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xticks(ticks)
        ax.set_xticklabels(names)
        ax.tick_params(axis="x", length=0)
        ax.margins(y=0.08)
        plain(ax, 2)
        ax.set_title(f"({'ab'[i]})", loc="left")
    fig.supxlabel("Deployment s", fontsize=10)
    axs[0].set_ylabel("MSE(AC) \u2212 MSE(SC) on newcomers\n(stars\u00b2)")
    fig.legend(handles=[Patch(facecolor=BLUE, edgecolor=INK, lw=0.7, label="Level part"), Patch(facecolor="white", edgecolor=INK, lw=0.7, hatch="////", label="Rest"),
                        Line2D([], [], ls="", marker="D", ms=4, color=RED, mec=INK, mew=0.5, label="Total")], loc="outside upper center", ncols=3)
    return fig


def build(data):
    style()
    eff, two, lev, parts = (pd.read_csv(data / f) for f in ("effects.csv", "two_way.csv", "levels.csv", "parts.csv"))
    level, p = fig_level(lev, eff)
    return {"Figure_1_deployments": fig_design(), "Figure_2_effects": fig_effects(eff), "Figure_3_two_way": fig_two_way(two),
            "Figure_4_level_error": level, "Figure_5_decomposition": fig_parts(parts)}, p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="results/printed")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    figs, _ = build(Path(a.data))
    for name, fig in figs.items():
        fig.savefig(out / f"{name}.png")
        print(out / f"{name}.png")


if __name__ == "__main__":
    main()
