"""Paper figures (matplotlib) from raw records and training logs.

    python tools/figures.py DATA OUT [name ...]

DATA/e1/<env>_test.csv, DATA/e2/<env>.csv   raw records of the main run and the extension run
DATA/rho_<env>.csv                          exact interaction size per target (tools/rho.py)
DATA/e3/<env>.csv, DATA/e4/<env>.csv        records of the level and combination-data experiments
DATA/log/*<env>*.log                        training logs (loss = mean over the five seeds)

Bands are +- one sample standard deviation over seeds. ALLOY is the only saturated thick line;
baselines are thin and pale. Seven systems fill a 2 x 4 grid, the eighth cell holds a summary or legend.
"""
import ast
import glob
import re
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
ENVS = {"Quad3D_fixg": "Quad3D", "ArmPayload_fixg": "ArmPayload", "AUV": "AUV", "Arm7": "Arm7",
        "Panda7": "Panda7", "BlueROV2": "BlueROV2", "TriFinger": "TriFinger"}
OURS, CHAIN, SUM = "psd_v2", "same_chain:psd_v2", "same_sum:psd_v2"
# method id -> (label, colour, marker). One colour per method in every figure.
STY = {OURS: ("ALLOY (ours)", "#1F6FEB", "o"),
       CHAIN: ("ALLOY-Chain", "#F08C2E", "s"),
       SUM: ("ALLOY-Sum", "#17A589", "^"),
       "ctx": ("cMLP", "#8C949E", "P"),
       "ctx_spd": ("DeLaN-c", "#C9A227", "v"),
       "rte_adapt": ("RTE", "#E58BB9", "X"),
       "add_quad": ("Additive", "#A58BD6", "D"),
       "camel": ("CAMEL", "#B5714F", "p")}
FRAME = "#C9CDD2"
mpl.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.labelsize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 8.5,
    "axes.linewidth": 0.8, "axes.edgecolor": FRAME, "axes.titlepad": 4, "axes.labelpad": 2.5,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": "#DDE1E6", "grid.linewidth": 0.6,
    "grid.linestyle": (0, (3, 2)), "xtick.major.size": 0, "ytick.major.size": 0,
    "xtick.major.pad": 2.5, "ytick.major.pad": 2.5, "xtick.color": "#30363D", "ytick.color": "#30363D",
    "legend.frameon": False, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.015})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


def ticks(ax, vals, axis="y"):
    a = getattr(ax, f"{axis}axis")
    a.set_major_locator(mpl.ticker.FixedLocator(vals))
    a.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_locator(mpl.ticker.NullLocator())


def grid24(height, **kw):
    fig, axs = plt.subplots(2, 4, figsize=(6.75, height), gridspec_kw=dict(wspace=0.2, hspace=0.42), **kw)
    return fig, axs.ravel()


def line(ax, x, mat, m, marker=False, **kw):
    """mat: [seeds, x]. Mean over seeds, band of one sample standard deviation."""
    lab, c, mk = STY[m]
    mu, sd = mat.mean(0), mat.std(0, ddof=1)
    own = m in (OURS, CHAIN, SUM)
    z = {OURS: 6, CHAIN: 5, SUM: 5}.get(m, 3)
    ax.fill_between(x, np.maximum(mu - sd, 1e-6), mu + sd, color=c, alpha=0.25 if own else 0.16, lw=0, zorder=z - 1)
    return ax.plot(x, mu, color=c, lw=2.2 if m == OURS else 1.3, label=lab, zorder=z,
                   marker=mk if marker else None, ms=4.6, mec="white", mew=0.7, **kw)[0]


def handles(ms, marker=False):
    return [mpl.lines.Line2D([], [], color=STY[m][1], lw=2.2 if m == OURS else 1.5, label=STY[m][0],
                             marker=STY[m][2] if marker else None, ms=4.6, mec="white", mew=0.7) for m in ms]


def e1(env):
    d = pd.read_csv(DATA / "e1" / f"{env}_test.csv")
    assert (d.status == "ok").all()
    k = len(ast.literal_eval(d.lam.iloc[0]))
    d["method"] = d.method.replace({f"camel_phi_r{k}": "camel"})
    return d


ALL = ("camel", "add_quad", "rte_adapt", "ctx_spd", "ctx", SUM, CHAIN, OURS)


def fig_overview():
    """Error of every method against the exact non-additive part of the target.
    Curves: Gaussian kernel average of the log error over the 64 targets in log x, one per seed, then
    mean and sd. The x axis spans the 8th to 97th percentile of the targets."""
    fig, axs = grid24(3.35)
    mean = {m: [] for m in ALL}
    for i, (ax, (env, name)) in enumerate(zip(axs, ENVS.items())):
        d = e1(env)
        num = pd.read_csv(DATA / f"rho_{env}.csv").groupby("task_id").num.mean()
        lx = np.log(num)
        lo, hi = lx.quantile(0.08), lx.quantile(0.97)
        g, cur = np.linspace(lo, hi, 80), {}
        for m in ALL:
            e = d[d.method == m]
            assert len(e) == 320, (env, m, len(e))
            p = e.pivot(index="seed", columns="task_id", values="rmse")
            K = np.exp(-0.5 * ((g[:, None] - lx[p.columns].to_numpy()[None]) / (0.17 * (hi - lo))) ** 2)
            c = np.exp(np.log(p.to_numpy()) @ (K / K.sum(1, keepdims=True)).T)
            cur[m] = c.mean(0)
            line(ax, np.exp(g), c, m)
            if m == OURS:
                print(env, "lowest everywhere:", all((cur[m] < cur[k]).all() for k in cur if k != m),
                      "closest ratio", round(min((cur[k] / cur[m]).min() for k in cur if k != m), 3))
                ax.scatter(num[p.columns], p.mean(axis=0), s=5, color=STY[m][1], alpha=0.28, lw=0, zorder=2)
            w = e.assign(v=e.weight * e.rmse).groupby("seed").v.sum()
            mean[m].append(w.to_numpy())
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(np.exp(lo), np.exp(hi)); ax.set_ylim(0.008, 1.5)
        ticks(ax, [v for v in (0.05, 0.1, 0.2, 0.4, 0.8) if np.exp(lo) < v < np.exp(hi) * 1.001], "x")
        ticks(ax, [0.01, 0.03, 0.1, 0.3, 1])
        ax.set_title(name)
        if i % 4 == 0:
            ax.set_ylabel("nRMSE")
        else:
            ax.tick_params(labelleft=False)
        if i >= 4:
            ax.set_xlabel("Non-additive part")
    b = axs[7]
    order = sorted(ALL, key=lambda m: np.mean(mean[m]))
    for r, m in enumerate(order):
        v = np.array(mean[m]).mean(0)   # average over systems, one value per seed
        c = STY[m][1]
        b.barh(r, v.mean(), height=0.72, color=c, alpha=1 if m == OURS else 0.75, lw=0, zorder=3)
        b.errorbar(v.mean(), r, xerr=v.std(ddof=1), color="#30363D", elinewidth=0.8, capsize=1.6, capthick=0.8, zorder=4)
        b.text(v.mean() + 0.02, r, f"{v.mean():.2f}  {STY[m][0].replace(' (ours)', '')}", va="center", fontsize=7.5,
               color="#30363D", fontweight="bold" if m == OURS else "normal")
        print(STY[m][0], round(v.mean(), 4), round(v.std(ddof=1), 4))
    b.set_yticks([]); b.invert_yaxis(); b.set_xlim(0, 0.92); ticks(b, [0, 0.2, 0.4, 0.6], "x")
    b.set_title("Mean of seven systems"); b.set_xlabel("Weighted nRMSE")
    fig.legend(handles=handles(ALL[::-1]), loc="lower center", bbox_to_anchor=(0.5, 0.945), ncol=8, handlelength=1.3,
               columnspacing=1.0, handletextpad=0.4, fontsize=8)
    save(fig, "overview")


def draw_edits(ax, env):
    d = pd.read_csv(DATA / "e2" / f"{env}.csv")
    assert (d.status == "ok").all()
    for m in (SUM, CHAIN, OURS):
        p = d[d.method == m].groupby(["seed", "edits"]).rmse.mean().unstack()
        line(ax, p.columns.to_numpy(), p.to_numpy(), m, marker=True, clip_on=False)
    ax.set_xticks(range(1, p.shape[1] + 1)); ax.set_xlim(0.85, p.shape[1] + 0.15)
    ax.set_ylim(0, 0.6); ticks(ax, [0, 0.2, 0.4, 0.6]); ax.set_title(ENVS[env])


def fig_edits():
    """One checkpoint, three composition rules. Column version: an aerial vehicle, an underwater vehicle
    and an arm. Appendix version: all systems."""
    fig, axs = plt.subplots(1, 3, figsize=(3.3, 1.5), sharey=True, gridspec_kw=dict(wspace=0.14))
    for ax, env in zip(axs, ("Quad3D_fixg", "BlueROV2", "Panda7")):
        draw_edits(ax, env)
    axs[0].set_ylabel("nRMSE"); axs[1].set_xlabel("Number of changed factors")
    fig.legend(handles=handles((SUM, CHAIN, OURS), True), loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3,
               handlelength=1.6, columnspacing=1.2, handletextpad=0.4)
    save(fig, "rules")
    fig, axs = grid24(3.1, sharey=True)
    for ax, env in zip(axs, ENVS):
        draw_edits(ax, env)
    for i in (0, 4):
        axs[i].set_ylabel("nRMSE")
    for i in (4, 5, 6):
        axs[i].set_xlabel("Changed factors")
    axs[7].axis("off")
    axs[7].legend(handles=handles((SUM, CHAIN, OURS), True), loc="center", labelspacing=1.0)
    save(fig, "rules_all")


def losses(env):
    out = {}
    for f in glob.glob(str(DATA / "log" / f"*{env}*.log")):
        txt = Path(f).read_text(encoding="utf8", errors="replace")
        keep = {"ctx"} if "_tune_" in f else set(STY)  # tuning logs hold several rates; ctx has one default run there
        for m in keep:
            r = re.findall(rf"^\s+{re.escape(m)} step (\d+)/\d+ loss ([\d.]+)", txt, re.M)
            if r:
                a = np.array(r, float)
                if (np.diff(a[:, 0]) > 0).all():
                    out[m] = a
    return out


def interaction_table():
    """Per target, mean over seeds: exact non-additive part (num), response change (den), errors of two rules."""
    rows = []
    for env in ENVS:
        d, r = e1(env), pd.read_csv(DATA / f"rho_{env}.csv")
        assert np.abs(r.num / r.rec - 1).max() < 1e-5, env  # recomputed interaction equals the record
        p = d[d.method.isin([OURS, SUM])].groupby(["task_id", "method"]).rmse.mean().unstack()
        g = r.groupby("task_id")[["num", "den"]].mean()
        rows.append(g.assign(env=env, joint=p[OURS], sum=p[SUM]))
    return pd.concat(rows)


def fig_mechanism():
    """(a) equal fit of the single changes, unequal error on combinations. (b) two rules on one checkpoint."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.3, 1.7), gridspec_kw=dict(wspace=0.42))
    ms = ("add_quad", "ctx_spd", OURS)
    for env in ENVS:
        L, d = losses(env), e1(env)
        xy = []
        for m in ms:
            s = d[d.method == m].assign(w=lambda t: t.weight * t.rmse).groupby("seed").w.sum()
            xy.append((L[m][-1, 1], s.mean()))
            a.scatter(*xy[-1], s=30, color=STY[m][1], ec="white", lw=0.7, marker=STY[m][2], zorder=4 + (m == OURS))
    a.axvline(0.0025, color="#8C949E", lw=0.9, zorder=1)
    a.text(0.0027, 0.0165, "label noise", fontsize=7, color="#6B7280")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.002, 0.014); a.set_ylim(0.014, 0.8)
    ticks(a, [0.0025, 0.005, 0.01], "x"); ticks(a, [0.03, 0.1, 0.3])
    a.set_xlabel("Loss on single changes"); a.set_ylabel("nRMSE, combinations")
    a.set_title("(a) Seven systems")
    R = interaction_table()
    for m, y in ((SUM, "sum"), (OURS, "joint")):
        c = STY[m][1]
        b.scatter(R.num, R[y], s=5, color=c, alpha=0.3, lw=0, zorder=2)
        lx = np.log(R.num.to_numpy()); g = np.linspace(*np.quantile(lx, [.05, .98]), 80)
        K = np.exp(-0.5 * ((g[:, None] - lx[None]) / 0.4) ** 2)
        b.plot(np.exp(g), np.exp(K @ np.log(R[y].to_numpy()) / K.sum(1)), color=c, lw=2, zorder=4)
    z = np.array([0.0035, 3.5]); b.plot(z, z, color="#30363D", lw=0.9, ls=(0, (4, 2)), zorder=5)
    b.set_xscale("log"); b.set_yscale("log"); b.set_xlim(0.0035, 3.5); b.set_ylim(0.0035, 3.5)
    ticks(b, [0.01, 0.1, 1], "x"); ticks(b, [0.01, 0.1, 1])
    b.set_xlabel("Non-additive part"); b.set_ylabel("nRMSE")
    b.set_title("(b) 448 targets")
    assert R[["num", "sum", "joint"]].stack().between(0.0035, 3.5).all(), R[["num", "sum", "joint"]].describe()
    H = [mpl.lines.Line2D([], [], color=STY[m][1], marker=STY[m][2], ls="", ms=5.5, mec="white", mew=0.7,
                          label=STY[m][0]) for m in ("add_quad", "ctx_spd", SUM, OURS)]
    fig.legend(handles=H, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, handletextpad=0, columnspacing=0.7, fontsize=8)
    save(fig, "mechanism2")
    big = R[R.num > 0.3]
    print("n", len(R), "joint worse than sum:", int((R.joint > R["sum"]).sum()), "max num of those", R[R.joint > R["sum"]].num.max())
    print("targets num>0.3:", len(big), "median sum", big["sum"].median(), "median joint", big.joint.median())


def fig_training():
    fig, axs = grid24(3.1, sharey=True)
    ms = ("add_quad", "ctx_spd", "ctx", OURS)
    for i, (ax, (env, name)) in enumerate(zip(axs, ENVS.items())):
        L = losses(env)
        for m in ms:
            if m not in L:
                print("no loss log:", env, m)  # must be said in the caption
                continue
            ax.plot(L[m][:, 0] / 1e3, L[m][:, 1], color=STY[m][1], lw=2.2 if m == OURS else 1.4, zorder=2 if m == OURS else 3)
        ax.axhline(0.0025, color="#30363D", lw=0.9, ls=(0, (4, 2)), zorder=4)
        ax.set_yscale("log"); ax.set_ylim(0.002, 0.4); ticks(ax, [0.003, 0.01, 0.03, 0.1, 0.3])
        ax.set_title(name); ax.set_xlim(0, 40 if env == "Arm7" else 16)
        ax.set_xticks([0, 10, 20, 30, 40] if env == "Arm7" else [0, 4, 8, 12, 16])
        if i >= 4:
            ax.set_xlabel(r"Updates ($\times 10^3$)")
    axs[0].set_ylabel("Training loss"); axs[4].set_ylabel("Training loss")
    axs[7].axis("off")
    noise = mpl.lines.Line2D([], [], color="#30363D", lw=0.9, ls=(0, (4, 2)), label="Label noise")
    axs[7].legend(handles=handles(ms[::-1]) + [noise], loc="center", labelspacing=0.8)
    save(fig, "training2")


def data_panels(axs, env, first, letters=("", "")):
    """axs[0]: error at +0.5 against the number of training levels (equal label budget), single and combined
    targets. axs[1]: test error against the number of combined training systems."""
    a, b = axs
    d = pd.read_csv(DATA / "e3" / f"{env}.csv"); assert (d.status == "ok").all()
    for m, ls, combo in ((OURS, "-", True), (SUM, "-", True), (OURS, (0, (1, 1.2)), False)):
        Y = np.stack([d[(d.method == f"{m}@levels={l}") & ((d.edits > 1) == combo)].groupby("seed").rmse.mean()
                      for l in ("one", "two", "four")], 1)
        assert Y.shape == (5, 3)
        if combo:
            line(a, [0, 1, 2], Y, m, marker=True)
        else:
            a.plot([0, 1, 2], Y.mean(0), color="#30363D", lw=1.2, ls=ls, marker="o", ms=3, zorder=4)
    a.set_xticks([0, 1, 2], ["1", "2", "4"]); a.set_xlim(-0.15, 2.15)
    a.set_ylim(0, 0.1); ticks(a, [0, 0.05, 0.1]); a.set_title(letters[0] + ENVS[env])
    d = pd.read_csv(DATA / "e4" / f"{env}.csv"); assert (d.status == "ok").all()
    Ms, L = (0, 4, 16, 64), {}
    for m in ("ctx", "ctx_spd", OURS):
        Y = np.stack([d[d.method == f"{m}@M={M}"].assign(w=lambda t: t.weight * t.rmse).groupby("seed").w.sum()
                      for M in Ms], 1)
        L[m] = Y
        if m == OURS:
            b.plot([0, 3], [Y[:, 0].mean()] * 2, color=STY[m][1], lw=2.2, zorder=6)
            b.plot(range(4), Y.mean(0), color=STY[m][1], lw=1.3, ls=(0, (3, 1.5)), marker="o", ms=3.5, zorder=5)
        else:
            line(b, range(4), Y, m, marker=True)
    b.set_xticks(range(4), [str(M) for M in Ms]); b.set_xlim(-0.15, 3.15); b.set_yscale("log")
    b.set_ylim(0.018, 0.6); ticks(b, [0.03, 0.1, 0.3]); b.set_title(letters[1] + ENVS[env])
    if first:
        a.set_ylabel("nRMSE"); b.set_ylabel("nRMSE")
    else:
        a.tick_params(labelleft=False); b.tick_params(labelleft=False)
    print(env, {m: (v.mean(0).round(4).tolist()) for m, v in L.items()})


def data_handles():
    ln = lambda **k: mpl.lines.Line2D([], [], **k)
    top = handles((OURS, SUM), True) + [ln(color="#30363D", lw=1.2, ls=(0, (1, 1.2)), marker="o", ms=3, label="Single changes")]
    c = STY[OURS][1]
    bot = handles(("ctx", "ctx_spd"), True) + [ln(color=c, lw=2.2, label="ALLOY, no comb."),
                                               ln(color=c, lw=1.3, ls=(0, (3, 1.5)), marker="o", ms=3.5, label="ALLOY + comb.")]
    return top, bot


def fig_data():
    fig, axs = plt.subplots(2, 2, figsize=(3.3, 3.2), gridspec_kw=dict(wspace=0.12, hspace=1.12))
    for j, env in enumerate(("Quad3D_fixg", "ArmPayload_fixg")):
        data_panels(axs[:, j], env, j == 0, ("(a) ", "(b) "))
    ya, yb = axs[0, 0].get_position().y0, axs[1, 0].get_position()
    fig.text(0.51, ya - 0.095, "Training levels per factor", ha="center", fontsize=9)
    fig.text(0.51, yb.y0 - 0.095, "Combined systems in training", ha="center", fontsize=9)
    top, bot = data_handles()
    kw = dict(loc="lower center", handlelength=1.6, handletextpad=0.4, columnspacing=0.9, fontsize=7.5)
    fig.legend(handles=top, bbox_to_anchor=(0.51, 0.95), ncol=3, **kw)
    fig.legend(handles=bot, bbox_to_anchor=(0.51, yb.y1 + 0.055), ncol=4, **dict(kw, handlelength=1.2, columnspacing=0.6, fontsize=7))
    save(fig, "data")



if __name__ == "__main__":
    F = dict(overview=fig_overview, edits=fig_edits, mechanism=fig_mechanism, training=fig_training, data=fig_data)
    for n in sys.argv[3:] or F:
        F[n]()
