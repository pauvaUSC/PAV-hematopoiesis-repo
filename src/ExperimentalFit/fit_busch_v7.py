"""Refit of model v7 to Busch et al. (2015), Fig. 3c: ST-HSC label frequency relative to HSC label frequency.

One parameter is fitted: the quiescent fraction of LT-HSCs, set through PQA at fixed P_EXIT_QUIESCENCE_A.
P1 and P4 follow from the steady-state condition. Everything else is fixed in hematopoiesis_model_v7.params.

A permanent label is neutral, so the EXPECTED ratio does not depend on how many cells are labelled. The fit therefore
labels every LT-HSC, which removes the sampling noise of ~1% labelling. Figure 2 uses the experimental 1.04%.

Run: python fit_busch_v7.py    (writes busch_fit_v7.json)
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2

import hematopoiesis_model_v7 as m

HERE = Path(__file__).resolve().parent
DATA = np.genfromtxt(HERE / "busch_2015_fig3c.csv", delimiter=",", comments="#", skip_header=4)
DAYS, Y, SEM = DATA[:, 0].astype(int), DATA[:, 2], DATA[:, 3]
FIT = DATA[:, 4] == 1
GRID = np.round(np.arange(0.30, 0.901, 0.05), 3)
RATIO, N_LT = 2.9, 17000


def make_params(quiescent, ratio=RATIO, **changes):
    p = dict(m.params, **changes)
    p["PQA"] = p["P_EXIT_QUIESCENCE_A"] * quiescent / (1 - quiescent)
    return m.homeostatic_params(p, ratio)


def _one(job):
    q, seed, ratio, changes = job
    p = make_params(q, ratio, **{**changes, "LABELING_PROB": 1.0})
    c = m.simulate_hematopoiesis(**m.homeostatic_start(p, N_LT, ratio), params=p, time_steps=int(DAYS[-1]),
                                 sample_days=DAYS, seed=seed)[0]
    return m.label_observables(c)[2]


def expected_curves(pool, seeds, ratio=RATIO, **changes):
    """Mean ratio at every grid value (rows) and observation day (columns), as a smooth function of the parameter."""
    jobs = [(q, s, ratio, changes) for q in GRID for s in range(seeds)]
    out = np.array(pool.map(_one, jobs, chunksize=4)).reshape(len(GRID), seeds, len(DAYS))
    return CubicSpline(GRID, out.mean(1)), float((out.std(1, ddof=1) / np.sqrt(seeds)).max())


def fit(curve, y=Y, sem=SEM, keep=FIT):
    loss = lambda q: float((((curve(q) - y) / sem)[keep] ** 2).sum())
    best = minimize_scalar(loss, bounds=(GRID[0], GRID[-1]), method="bounded", options=dict(xatol=1e-6))
    return best.x, best.fun, loss


def interval(loss, best, minimum, level=3.841):
    f = lambda q: loss(q) - minimum - level
    ends = []
    for edge in (GRID[0], GRID[-1]):
        ends.append(brentq(f, *sorted((edge, best))) if f(edge) > 0 else float("nan"))
    return ends


def main():
    rng = np.random.default_rng(0)
    with Pool() as pool:
        curve, mc_error = expected_curves(pool, seeds=20)
        q, c2, loss = fit(curve)
        lo, hi = interval(loss, q, c2)
        boot = np.array([fit(curve, curve(q) + rng.normal(0, SEM))[0] for _ in range(4000)])
        loo = [fit(curve, keep=FIT & (DAYS != d))[0] for d in DAYS[FIT]]
        n = int(FIT.sum())
        rate = {k: m.expected_rates(make_params(x)) for k, x in (("best", q), ("low", lo), ("high", hi))}
        out = dict(
            fitted_parameter="LT-HSC quiescent fraction", quiescent_fraction=q, profile_95=[lo, hi],
            bootstrap_95=np.percentile(boot, [2.5, 97.5]).tolist(), leave_one_out=loo,
            chi2=c2, dof=n - 1, p_value=float(chi2.sf(c2, n - 1)),
            sse=float(((curve(q) - Y)[FIT] ** 2).sum()), max_monte_carlo_error=mc_error,
            days=DAYS.tolist(), observed=Y.tolist(), predicted=curve(q).tolist(),
            predicted_low=np.minimum(curve(lo), curve(hi)).tolist(),
            predicted_high=np.maximum(curve(lo), curve(hi)).tolist(),
            parameters=make_params(q), rates=rate["best"],
            rate_ranges={k: sorted((rate["low"][k], rate["high"][k])) for k in rate["best"]},
            loss_profile=[[float(x), loss(x)] for x in np.linspace(GRID[0], GRID[-1], 61)])
        print(json.dumps({k: v for k, v in out.items() if k != "loss_profile"}, indent=1), flush=True)

        scenarios = {
            "baseline": {}, "ST:LT ratio 2.3": dict(ratio=2.3), "ST:LT ratio 3.5": dict(ratio=3.5),
            "LT cycle 30 d": dict(LT_HSC_TIME_MEAN=30), "LT cycle 50 d": dict(LT_HSC_TIME_MEAN=50),
            "LT cycle SD 8 d": dict(LT_HSC_TIME_STD=8), "LT quiescence exit 0.02/d": dict(P_EXIT_QUIESCENCE_A=0.02),
            "LT quiescence exit 0.10/d": dict(P_EXIT_QUIESCENCE_A=0.10),
            "P2A 0.05": dict(P2A=0.05), "P2A 0.75": dict(P2A=0.75), "P3A 0": dict(P3A=0.0), "P3A 0.20": dict(P3A=0.20),
            "P2B 0.40": dict(P2B=0.40), "P3B 0.01": dict(P3B=0.01),
            "ST cycle 8 d": dict(ST_HSC_TIME_MEAN=8), "ST cycle 18 d": dict(ST_HSC_TIME_MEAN=18),
            "attrition 0.001/d": dict(PAA=0.001, PAB=0.001), "attrition 0.005/d": dict(PAA=0.005, PAB=0.005)}
        out["scenarios"] = []
        for name, change in scenarios.items():
            ratio = change.pop("ratio", RATIO)
            c, _ = expected_curves(pool, 4, ratio, **change)
            x, y, l = fit(c)
            r = m.expected_rates(make_params(x, ratio, **change), ratio)
            row = dict(name=name, quiescent_fraction=x, interval=interval(l, x, y), chi2=y, day402=float(c(x)[-1]),
                       residence=r["ST_residence_time"], lt_division=r["LT-HSC_division"], st_to_mpp=r["ST_to_MPP"])
            out["scenarios"].append(row)
            print(f"{name:28s} q {x:.3f} [{row['interval'][0]:.3f}, {row['interval'][1]:.3f}] chi2 {y:.2f} "
                  f"day402 {row['day402']:.3f} tau {row['residence']:.0f} LT div 1/{1/row['lt_division']:.0f} "
                  f"ST->MPP {row['st_to_mpp']:.4f}", flush=True)
    (HERE / "busch_fit_v7.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
