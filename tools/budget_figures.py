"""Figures of the two training-data experiments (E3: levels per factor, E4: combined training tasks) on all systems.

    python tools/budget_figures.py OUT E3E4_CSV [E3E4_CSV ...]

Reads the per-target records of e3 and e4 (any mix of files) and writes budget_seven.pdf (main text, means over the
systems), levels_seven.pdf and combos_seven.pdf (one panel per system). Bands: one sample standard deviation over seeds.
"""
import collections
import csv
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

csv.field_size_limit(10 ** 9)
ENVS = {"Quad3D_fixg": "Quad3D", "ArmPayload_fixg": "ArmPayload", "AUV": "AUV", "Arm7": "Arm7",
        "Panda7": "Panda7", "BlueROV2": "BlueROV2", "TriFinger": "TriFinger"}
SEEDS, LEVELS, COUNTS = ("41", "42", "43", "44", "45"), ("one", "two", "four"), (0, 4, 16, 64)
STY = {"ALLOY": ("#1739e8", "o", "-"), "Joint": ("#1739e8", "o", "-"), "Combined": ("#1739e8", "o", "-"),
       "Sum": ("#009289", "^", "-"), "Single": ("#627281", "v", (0, (3, 1.5))),
       "cMLP": ("#cd1653", "D", "-"), "DeLaN-c": ("#883fc1", "P", "-")}
mpl.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
    "axes.titleweight": "bold", "axes.titlepad": 3, "axes.linewidth": 0.6, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#bac4d1", "grid.linewidth": 0.45,
    "grid.linestyle": (0, (3, 2)), "legend.frameon": False, "pdf.fonttype": 42})


def load(files):
    """(env, method, group) -> seed -> weighted mean. Groups: single, joint (e3, equal weights), test (e4)."""
    acc, seen = collections.defaultdict(lambda: [0.0, 0.0]), set()
    for f in files:
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("split") not in ("e3", "test") or "@" not in r.get("method", ""):
                    continue
                key = (r["env"], r["split"], r["method"], r["seed"], r["task_id"])
                if key in seen:
                    continue
                seen.add(key)
                assert r["status"] == "ok", key
                g = "test" if r["split"] == "test" else "single" if r["edits"] == "1" else "joint"
                w = float(r["weight"]) if g == "test" else 1.0
                a = acc[(r["env"], r["method"], g, r["seed"])]
                a[0] += w * float(r["rmse"])
                a[1] += w
    return {k: a / b for k, (a, b) in acc.items()}


def curve(D, env, method, tags, group):
    return np.array([[D[(env, f"{method}@{t}", group, s)] for t in tags] for s in SEEDS])


def draw(ax, name, Y):
    c, m, ls = STY[name]
    x, mu, sd = np.arange(Y.shape[1]), Y.mean(0), Y.std(0, ddof=1)
    ax.fill_between(x, mu - sd, mu + sd, color=c, alpha=0.22, lw=0)
    ax.plot(x, mu, color=c, ls=ls, lw=1.2, marker=m, ms=3.8, mec="white", mew=0.5, label=name)


def axis(ax, labels, title=None):
    ax.set_xticks(range(len(labels)), [str(v) for v in labels])
    ax.set_xlim(-0.2, len(labels) - 0.8)
    if title:
        ax.set_title(title)


def fmt(ax, vals):
    ax.yaxis.set_major_locator(mpl.ticker.FixedLocator(vals))
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    D = load(sys.argv[2:])
    lv, ct = [f"levels={v}" for v in LEVELS], [f"M={v}" for v in COUNTS]
    E3 = {e: {"Joint": curve(D, e, "psd_v2", lv, "joint"), "Sum": curve(D, e, "same_sum:psd_v2", lv, "joint"),
              "Single": curve(D, e, "psd_v2", lv, "single")} for e in ENVS}
    E4 = {e: {n: curve(D, e, m, ct, "test") for n, m in (("ALLOY", "psd_v2"), ("cMLP", "ctx"), ("DeLaN-c", "ctx_spd"))}
          for e in ENVS}
    mean = lambda X, n: np.mean([X[e][n] for e in ENVS], 0)

    fig = plt.figure(figsize=(3.25, 1.75))                     # the frame of the earlier two-system figure
    a, b = fig.add_axes([0.140, 0.245, 0.345, 0.61]), fig.add_axes([0.640, 0.245, 0.345, 0.61])
    draw(a, "Combined", mean(E3, "Joint"))
    draw(a, "Single", mean(E3, "Single"))
    axis(a, (1, 2, 4), "(a)  Coverage")
    a.set_ylim(0.03, 0.102)
    fmt(a, [0.04, 0.06, 0.08, 0.1])
    a.set_xlabel("Levels per factor", labelpad=1.5)
    for n in ("ALLOY", "cMLP", "DeLaN-c"):
        draw(b, n, mean(E4, n))
    axis(b, COUNTS, "(b)  Supervision")
    b.set_ylim(0.04, 0.28)
    fmt(b, [0.05, 0.15, 0.25])
    b.set_xlabel("Combined tasks", labelpad=1.5)
    for ax in (a, b):
        ax.legend(loc="upper right", fontsize=7, handlelength=1.7, handletextpad=0.35, labelspacing=0.15,
                  borderaxespad=0.15)
    fig.text(0.012, 0.55, "nRMSE", rotation=90, va="center", ha="left")
    fig.savefig(out / "budget_seven.pdf")
    fig.savefig(out / "budget_seven.png", dpi=200)

    for name, X, xs, xlab in (("levels_seven", E3, (1, 2, 4), "Levels per factor"),
                              ("combos_seven", E4, COUNTS, "Combined training tasks")):
        fig, axs = plt.subplots(2, 4, figsize=(6.75, 2.95))
        fig.subplots_adjust(left=0.075, right=0.995, top=0.94, bottom=0.115, wspace=0.27, hspace=0.38)
        axs = axs.ravel()
        for ax, e in zip(axs, list(ENVS) + ["mean"]):
            for n in next(iter(X.values())):
                draw(ax, n, X[e][n] if e != "mean" else mean(X, n))
            axis(ax, xs, ENVS.get(e, "System mean"))
            if X is E4:
                ax.set_yscale("log")
                lo, hi = ax.get_ylim()
                fmt(ax, [v for v in (0.02, 0.05, 0.1, 0.2, 0.4) if lo <= v <= hi])
            else:
                ax.set_ylim(0, None)
                ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
        h, l = axs[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.535, 0.985), ncol=len(l), handlelength=2)
        fig.text(0.535, 0.005, xlab, ha="center", va="bottom", fontsize=8.5)
        fig.text(0.004, 0.52, "One-step nRMSE", rotation=90, va="center", ha="left", fontsize=8.5)
        fig.savefig(out / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
        fig.savefig(out / f"{name}.png", dpi=180, bbox_inches="tight", pad_inches=0.02)
    print("E3 means", {n: mean(E3, n).mean(0).round(4).tolist() for n in ("Joint", "Sum", "Single")})
    print("E4 means", {n: mean(E4, n).mean(0).round(4).tolist() for n in ("ALLOY", "cMLP", "DeLaN-c")})


if __name__ == "__main__":
    main()
