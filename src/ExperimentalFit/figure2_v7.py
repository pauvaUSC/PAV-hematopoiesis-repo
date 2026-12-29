"""Revised Figure 2 and Table 1 values: 100 runs of model v7 with experimental-level (1.04%) labelling.

Run fit_busch_v7.py first. Writes Fig2_revised.png, Fig2_revised.pdf and table1_values_v7.json.
"""
import json
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import hematopoiesis_model_v7 as m
from fit_busch_v7 import DATA, DAYS, FIT, HERE, SEM, Y

LAST, RUNS = 402, 100
LT, ST, RATIO, INK, MUTED = "#257de0", "#f47230", "#6a4ce2", "#0b0b0b", "#52514e"


def one(seed):
    c = m.simulate_hematopoiesis(**m.homeostatic_start(m.params), params=m.params, time_steps=LAST,
                                 sample_days=range(LAST + 1), seed=1000 + seed)[0]
    return np.array([*m.label_observables(c), *m.pool_sizes(c), c["LT-HSC_divisions_cum"], c["ST-HSC_divisions_cum"],
                     c["ST-HSC_from_LT_cum"], c["MPP_total"],
                     np.add(c["LT-HSC_nonquiescent_inactive_labeled"], c["LT-HSC_nonquiescent_inactive_unlabeled"])])


def lines(ax, t, y, color, label=None, ls="-"):
    ax.plot(t, y.T, color=color, alpha=0.10, lw=0.5)
    ax.plot(t, y.mean(0), color=color, lw=2.2, ls=ls, label=label)


def main():
    with Pool() as pool:
        r = np.array(pool.map(one, range(RUNS)))
    f_lt, f_st, ratio, n_lt, n_st, d_lt, d_st, influx, mpp, inactive = r.transpose(1, 0, 2)
    t = np.arange(LAST + 1)
    fit = json.loads((HERE / "busch_fit_v7.json").read_text())

    half = np.array([np.argmax(x >= 0.5) if (x >= 0.5).any() else np.nan for x in ratio])
    pair = lambda x: [float(np.nanmean(x)), float(np.nanstd(x, ddof=1))]
    table = dict(
        runs=RUNS, note="[mean, SD across runs]; intervals are 95% profile-likelihood intervals from the fit",
        residence_time=fit["rates"]["ST_residence_time"], residence_time_95=fit["rate_ranges"]["ST_residence_time"],
        half_time_expected=float(np.log(2) * fit["rates"]["ST_residence_time"]),
        half_time_runs=pair(half), half_time_runs_not_reached=int(np.isnan(half).sum()),
        ratio_day226=pair(ratio[:, 226]), ratio_day402=pair(ratio[:, 402]),
        lt_label_pct_day0=pair(100 * f_lt[:, 0]), lt_label_pct_day226=pair(100 * f_lt[:, 226]),
        st_label_pct_day226=pair(100 * f_st[:, 226]), st_label_pct_day402=pair(100 * f_st[:, 402]),
        max_mean_st_label_pct=float(100 * f_st.mean(0).max()),
        lt_pool_day402_relative=pair(n_lt[:, -1] / n_lt[:, 0]), st_pool_day402_relative=pair(n_st[:, -1] / n_st[:, 0]),
        lt_divisions_per_day=pair(d_lt[:, -1] / n_lt[:, :-1].sum(1)),
        lt_to_st_per_day=pair(influx[:, -1] / n_lt[:, :-1].sum(1)),
        st_to_mpp_per_day=pair(mpp[:, -1] / n_st[:, :-1].sum(1)),
        lt_cells_at_division_limit_day402=pair(inactive[:, -1]))
    (HERE / "table1_values_v7.json").write_text(json.dumps(table, indent=1) + "\n")
    print(json.dumps(table, indent=1))
    print("mean ratio at Busch days", np.round(ratio.mean(0)[DAYS], 3), "SD", np.round(ratio.std(0, ddof=1)[DAYS], 3))

    plt.rcParams.update({"font.size": 9.5, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": "#c3c2b7", "pdf.fonttype": 42})
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13, 4.5), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    lines(a, t[1:], ratio[:, 1:], RATIO, "Model, mean of 100 runs")
    a.errorbar(DAYS[FIT], Y[FIT], SEM[FIT], fmt="o", ms=6.5, color=INK, mec="w", label="Busch et al., fitted (± s.e.m.)")
    a.errorbar(DAYS[~FIT], Y[~FIT], SEM[~FIT], fmt="D", ms=6.5, mfc="w", mec=INK, ecolor=INK, label="Busch et al., held out")
    a.set(ylim=(0, 1.15), ylabel="ST-HSC label frequency / LT-HSC label frequency")
    a.set_title("A  Normalised label frequency", loc="left")
    a.legend(frameon=False, fontsize=8.5, loc="upper left")
    lines(b, t, 100 * f_lt, LT)
    lines(b, t, 100 * f_st, ST)
    b.plot(DAYS[FIT], 100 * DATA[FIT, 1], "o", ms=6, color=INK, mec="w", label="Busch et al., HSC")
    b.set(ylim=(0, 1.8), ylabel="Labelled cells (% of compartment)")
    b.set_title("B  Raw label frequency", loc="left")
    b.text(300, 1.33, "LT-HSC", color=INK), b.text(300, 0.33, "ST-HSC", color=INK)
    b.legend(frameon=False, fontsize=8.5, loc="upper left")
    lines(c, t, n_lt / 1000, LT)
    lines(c, t, n_st / 1000, ST)
    c.set(ylim=(0, 60), ylabel="Cells (thousands)")
    c.set_title("C  Compartment size", loc="left")
    c.text(300, 20, "LT-HSC"), c.text(300, 53, "ST-HSC")
    for ax in (a, b, c):
        ax.set(xlim=(0, 420), xlabel="Days since labelling")
        ax.grid(color="#e1e0d9", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(HERE / "Fig2_revised.png", dpi=200)
    fig.savefig(HERE / "Fig2_revised.pdf")


if __name__ == "__main__":
    main()
