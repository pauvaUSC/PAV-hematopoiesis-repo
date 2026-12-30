"""Stochastic agent-based model of LT-HSC and ST-HSC dynamics, version 7.

Every LT-HSC and ST-HSC is still an individual agent (one row of a table) with its own state, division timer,
division count, label, parent and founder. Cells are processed as arrays instead of Python objects, so pools of
in vivo size (17,000 LT-HSCs and 49,300 ST-HSCs) run in a few seconds and no down-scaling is needed.

Changes from v6
 1. Label is permanent and heritable, and is applied once, on LABELING_DAY. No dilution, no threshold.
 2. Self-renewal (P1A, P1B) is derived from the steady-state condition: see `homeostatic_params`.
 3. The division timer pauses during quiescence. In v6 it was discarded and redrawn on leaving quiescence.
 4. Both daughters of a self-renewing division inherit the division count. In v6 the new daughter restarted at 0.
 5. A division limit can be None (no limit). This is the default for ST-HSCs.
 6. Fate probabilities are validated; unknown or withdrawn parameter names raise an error.
 7. `homeostatic_start` gives one starting population for every analysis; initial timers are staggered.
 8. Division times follow a truly truncated normal distribution (redrawn, not clipped, below TIME_MIN).
 9. Entering quiescence and attrition compete within one random draw per cell per day.
10. Attrition applies in every state. Inactive cells use the active-state probability (PAA, PAB); in v6 and
    earlier they were an absorbing state and never died, so they accumulated in the reported pool.
Bookkeeping: founder IDs, death and differentiation recorded separately, MPPs are counted rather than stored,
each division is logged once, and event logs are kept only when record_lineages=True.

Time: day 0 is the starting population and day d is the population after d daily steps.
"""
import math
from types import SimpleNamespace

import numpy as np

params = {
    # Maximum number of divisions before a cell becomes inactive (None = no limit)
    "LT_HSC_DIVISION_THRESHOLD": 10,
    "ST_HSC_DIVISION_THRESHOLD": None,
    # Daily probability of attrition: active cells, then quiescent cells
    "PAA": 0.0025, "PAB": 0.0025,
    "PAQA": 0.0, "PAQB": 0.0,
    # Daily probability of entering and leaving quiescence. PQA is the one parameter fitted to Busch et al.
    "PQA": 0.0647, "PQB": 0.15,
    "P_EXIT_QUIESCENCE_A": 0.05, "P_EXIT_QUIESCENCE_B": 0.15,
    # Fate probabilities per division. P2 and P3 are assumptions (Busch's data do not identify them). P1 and P4
    # are derived from the steady-state condition at ST:LT = 2.9; if you change a baseline value above or below, rerun
    # homeostatic_params() to update them.
    "P1A": 0.3994, "P2A": 0.3090, "P3A": 0.0147, "P4A": 0.2769,
    "P1B": 0.4717, "P2B": 0.0117, "P3B": 0.2160, "P4B": 0.3006,
    # Time to divide, in days spent ACTIVE (normal, truncated below at TIME_MIN)
    "LT_HSC_TIME_MEAN": 40, "LT_HSC_TIME_STD": 19.6,
    "ST_HSC_TIME_MEAN": 12, "ST_HSC_TIME_STD": 3.8,
    "TIME_MIN": 2,
    # Labelling: every living LT-HSC is labelled with this probability, once
    "LABELING_DAY": 0, "LABELING_PROB": 0.0104,
}

STATES = ("Non-quiescent Active", "Quiescent", "Non-quiescent Inactive")
ACTIVE, QUIESCENT, INACTIVE = 0, 1, 2
FATES = ("symmetric_self_renewal", "asymmetric_division", "symmetric_differentiation", "full_differentiation")


# ---------------------------------------------------------------- parameters
def _view(p, kind):
    """Parameters of one cell type under type-independent names."""
    s = "A" if kind == "LT-HSC" else "B"
    k = kind.replace("-", "_")
    return SimpleNamespace(
        kind=kind, enter=p["PQ" + s], leave=p["P_EXIT_QUIESCENCE_" + s], die=p["PA" + s], die_q=p["PAQ" + s],
        fate=tuple(p[f"P{i}{s}"] for i in (1, 2, 3, 4)), mean=p[k + "_TIME_MEAN"], sd=p[k + "_TIME_STD"],
        tmin=p["TIME_MIN"], limit=p[k + "_DIVISION_THRESHOLD"])


def validate(p):
    """Raise ValueError for anything that would otherwise be silently misread."""
    extra, missing = set(p) - set(params), set(params) - set(p)
    if extra or missing:
        raise ValueError(f"Unknown parameters {sorted(extra)}; missing parameters {sorted(missing)}.")
    for kind in ("LT-HSC", "ST-HSC"):
        v = _view(p, kind)
        if min(v.fate) < 0 or max(v.fate) > 1 or not math.isclose(sum(v.fate), 1, abs_tol=1e-9):
            raise ValueError(f"Invalid {kind} fate probabilities {v.fate}.")
        if min(v.enter, v.leave, v.die, v.die_q) < 0 or v.enter + v.die > 1 or v.leave + v.die_q > 1:
            raise ValueError(f"Invalid {kind} daily probabilities.")
        if v.limit is not None and (v.limit != int(v.limit) or v.limit < 1):
            raise ValueError(f"{kind} division threshold must be a positive integer or None.")
        if v.sd <= 0 or v.tmin < 1:
            raise ValueError(f"Invalid {kind} division-time distribution.")
    if not 0 <= p["LABELING_PROB"] <= 1:
        raise ValueError("LABELING_PROB must be between 0 and 1.")


def _time_pmf(v):
    """Probabilities of each whole-day division time (truncated normal rounded to days)."""
    cdf = lambda x: 0.5 * (1 + math.erf((x - v.mean) / (v.sd * math.sqrt(2))))
    days = np.arange(round(v.tmin), int(v.mean + 9 * v.sd) + 2)
    lower = [max(d - 0.5, v.tmin) for d in days]
    w = np.array([cdf(d + 0.5) - cdf(lo) for d, lo in zip(days, lower)])
    return days, w / w.sum()


def _cycle(v):
    """Expected fate of one cell cycle, from the model's daily rules (exact).

    Returns (phi, stay): phi is the probability that a newborn or newly divided cell reaches its next division,
    stay the expected number of days (active plus quiescent) until it divides or is lost.
    """
    days, w = _time_pmf(v)
    survive_q = v.leave / (v.leave + v.die_q) if v.enter else 1.0
    loss = v.die + v.enter * (1 - survive_q)           # loss per active day, directly or while quiescent
    before = w @ (1 - loss) ** (days - 1)              # survives until the timer runs out
    early = w @ (days - 1) if loss == 0 else (1 - before) / loss
    retry = v.enter * survive_q                        # due to divide, but enters quiescence first
    phi = before * (1 - v.enter - v.die) / (1 - retry)
    active = early + before / (1 - retry)
    q_days = v.enter / (v.leave + v.die_q) if v.enter else 0.0
    return phi, active * (1 + q_days)


def homeostatic_params(p, st_lt_ratio=2.9):
    """Return a copy of p with P1 and P4 set so that both pools are stationary on average.

    LT-HSC: self-renewal exactly replaces losses by differentiation and attrition.
    ST-HSC: self-renewal plus influx from LT-HSCs replaces losses, at the given ST:LT pool ratio.
    P2 (asymmetric) and P3 (differentiation) are kept. Division limits are not part of the balance, so a limit that
    is reached during a run breaks it. Perturb parameters (for example, for stress) AFTER calling this function.
    """
    p = dict(p)
    lt, st = _view(p, "LT-HSC"), _view(p, "ST-HSC")
    phi, stay = _cycle(lt)
    p["P1A"] = (1 / phi - p["P2A"]) / 2
    p["P4A"] = 1 - p["P1A"] - p["P2A"] - p["P3A"]
    influx = phi / stay * (p["P2A"] + p["P3A"] + 2 * p["P4A"])    # new ST-HSCs per LT-HSC per day
    phi, stay = _cycle(st)
    p["P1B"] = ((1 - influx * stay / st_lt_ratio) / phi - p["P2B"]) / 2
    p["P4B"] = 1 - p["P1B"] - p["P2B"] - p["P3B"]
    p.update({k: float(p[k]) for k in ("P1A", "P4A", "P1B", "P4B")})
    validate(p)
    return p


def expected_rates(p, st_lt_ratio=2.9):
    """Rates implied by homeostatic parameters, per cell per day."""
    out = {}
    for kind, down in (("LT-HSC", "LT_to_ST"), ("ST-HSC", "ST_to_MPP")):
        v = _view(p, kind)
        phi, stay = _cycle(v)
        out[kind + "_division"] = phi / stay
        out[down] = phi / stay * (v.fate[1] + v.fate[2] + 2 * v.fate[3])
        out[kind + "_quiescent_fraction"] = quiescent_fraction(p, kind)
    out["ST_residence_time"] = st_lt_ratio / out["LT_to_ST"]
    return out


def quiescent_fraction(p, kind="LT-HSC"):
    v = _view(p, kind)
    return v.enter / (v.enter + v.leave + v.die_q) if v.enter else 0.0


def homeostatic_start(p, n_lt=17000, st_lt_ratio=2.9):
    """Starting numbers for simulate_hematopoiesis, split between active and quiescent at equilibrium."""
    n_st = round(n_lt * st_lt_ratio)
    q_lt = round(n_lt * quiescent_fraction(p, "LT-HSC"))
    q_st = round(n_st * quiescent_fraction(p, "ST-HSC"))
    return dict(initial_lt_hsc_count=n_lt - q_lt, initial_st_hsc_count=n_st - q_st,
                initial_lt_quiescent=q_lt, initial_st_quiescent=q_st)


# ---------------------------------------------------------------- cells
_FIELDS = ("uid", "parent", "founder", "state", "timer", "divisions", "labeled", "born", "age")


def _draw_times(rng, v, n):
    t = rng.normal(v.mean, v.sd, n)
    while (low := t < v.tmin).any():
        t[low] = rng.normal(v.mean, v.sd, low.sum())
    return np.rint(t).astype(int)


def _staggered_times(rng, v, n):
    """Remaining active days in a population that has been at steady state for a long time."""
    days, w = _time_pmf(v)
    survive_q = v.leave / (v.leave + v.die_q) if v.enter else 1.0
    keep = 1 - v.die - v.enter * (1 - survive_q)
    left = np.arange(1, days[-1] + 1)
    pmf = np.array([(w * np.where(days >= r, keep ** np.maximum(days - r, 0), 0)).sum() for r in left])
    return rng.choice(left, size=n, p=pmf / pmf.sum())


def _new_cells(uid, parent, founder, timer, divisions, labeled, day):
    n = len(uid)
    return dict(uid=uid, parent=parent, founder=founder, state=np.zeros(n, int), timer=timer, divisions=divisions,
                labeled=labeled, born=np.full(n, day), age=np.zeros(n, int))


def _join(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in _FIELDS}


class _Ids:
    def __init__(self):
        self.next = 0

    def take(self, n):
        self.next += n
        return np.arange(self.next - n, self.next)


def _step(pool, v, rng, ids, day, log):
    """Advance one cell type by one day. Returns the pool, the differentiated daughters and the day's totals."""
    n = len(pool["uid"])
    active, quiescent = pool["state"] == ACTIVE, pool["state"] == QUIESCENT
    inactive = pool["state"] == INACTIVE
    pool["timer"] = pool["timer"] - active                       # the timer runs only while the cell is active
    u = rng.random(n)                                            # one draw decides between competing events
    enter = active & (u < v.enter)
    died = ((active & ~enter & (u < v.enter + v.die)) | (quiescent & (u < v.die_q))
            | (inactive & (u < v.die)))                          # inactive cells are subject to attrition too
    leave = quiescent & ~died & (u < v.die_q + v.leave)
    divide = np.flatnonzero(active & ~enter & ~died & (pool["timer"] <= 0))
    pool["state"][enter], pool["state"][leave] = QUIESCENT, ACTIVE

    fate = np.searchsorted(np.cumsum(v.fate)[:3], rng.random(len(divide)), side="right")
    pool["divisions"][divide] += 1
    pool["timer"][divide] = _draw_times(rng, v, len(divide))
    differentiated = np.zeros(n, bool)
    differentiated[divide[fate >= 2]] = True

    m = divide[fate == 0]                                        # self-renewal: daughter inherits count and label
    same = _new_cells(ids.take(len(m)), pool["uid"][m], pool["founder"][m], _draw_times(rng, v, len(m)),
                      pool["divisions"][m].copy(), pool["labeled"][m], day)
    m = np.concatenate([divide[fate == 1], divide[fate == 2], np.repeat(divide[fate == 3], 2)])
    down = dict(parent=pool["uid"][m], founder=pool["founder"][m], labeled=pool["labeled"][m])

    if log is not None:
        _log_day(log, pool, v, day, divide, fate, died, differentiated)
    pool["age"] = pool["age"] + 1
    gone = died | differentiated
    pool = _join({k: pool[k][~gone] for k in _FIELDS}, same)
    if v.limit is not None:
        pool["state"][pool["divisions"] >= v.limit] = INACTIVE
    return pool, down, (len(divide), int(died.sum()), int(differentiated.sum()))


def _log_day(log, pool, v, day, divide, fate, died, differentiated):
    down = "ST-HSC" if v.kind == "LT-HSC" else "MPP"
    made = ([v.kind], [down], [down], [down, down])
    for i, f in zip(divide, fate):
        log["divisions"].append(dict(time=day, parent_id=int(pool["uid"][i]), parent_type=v.kind,
                                     parent_age=int(pool["age"][i]), daughter_types=list(made[f]), fate=FATES[f]))
    for i in np.flatnonzero(died | differentiated):
        reason = "attrition" if died[i] else "differentiation"
        parent = int(pool["parent"][i])
        log["history"].append(dict(
            unique_id=int(pool["uid"][i]), cell_type=v.kind, start_time=int(pool["born"][i]), end_time=day,
            end_reason=reason, parent_id=None if parent < 0 else parent, founder_id=int(pool["founder"][i]),
            division_count=int(pool["divisions"][i]), labeled=bool(pool["labeled"][i])))
        if died[i]:
            log["attrition"].append(dict(time=day, cell_id=int(pool["uid"][i]), cell_type=v.kind,
                                         cell_age=int(pool["age"][i]), reason=reason))


# ---------------------------------------------------------------- simulation
def simulate_hematopoiesis(initial_lt_hsc_count, initial_st_hsc_count, params, time_steps, sample_days,
                           initial_lt_quiescent, initial_st_quiescent, seed=None, record_lineages=False,
                           founder_stats=None):
    """Simulate time_steps days. Same leading arguments and same five return values as v5 and v6.

    Returns counts, cells, cells_history, division_events, apoptosis_events. The last four are filled only when
    record_lineages=True. counts holds one value per sample day (0 = starting population); MPP_total and all *_cum
    entries are cumulative since day 0. Pass a dict as founder_stats to receive, per founder ID, its living LT-HSC
    and ST-HSC descendants and the MPPs its clone has produced.
    """
    p = dict(params)
    validate(p)
    lt_v, st_v = _view(p, "LT-HSC"), _view(p, "ST-HSC")
    sample = sorted({int(d) for d in sample_days})
    if not sample or sample[0] < 0 or sample[-1] > time_steps:
        raise ValueError("sample_days must lie between 0 and time_steps.")
    lt_rng, st_rng, label_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3))
    ids = _Ids()

    def start(v, rng, n_active, n_quiescent):
        n = n_active + n_quiescent
        uid = ids.take(n)
        pool = _new_cells(uid, np.full(n, -1), uid.copy(), _staggered_times(rng, v, n), np.zeros(n, int),
                          np.zeros(n, bool), 0)
        pool["state"][n_active:] = QUIESCENT
        return pool

    lt = start(lt_v, lt_rng, initial_lt_hsc_count, initial_lt_quiescent)
    st = start(st_v, st_rng, initial_st_hsc_count, initial_st_quiescent)
    n_founders = ids.next
    clone_mpp = np.zeros(n_founders, int)
    log = dict(divisions=[], history=[], attrition=[], mpp=[]) if record_lineages else None
    total = dict.fromkeys(("LT-HSC_divisions_cum", "LT-HSC_attrition_cum", "LT-HSC_differentiated_cum",
                           "ST-HSC_divisions_cum", "ST-HSC_attrition_cum", "ST-HSC_differentiated_cum",
                           "ST-HSC_from_LT_cum", "MPP_total"), 0)
    counts = {}

    def record():
        row = {}
        for kind, pool in (("LT-HSC", lt), ("ST-HSC", st)):
            for name, code in (("active", ACTIVE), ("quiescent", QUIESCENT), ("nonquiescent_inactive", INACTIVE)):
                here = pool["state"] == code
                marked = int((here & pool["labeled"]).sum())
                row[f"{kind}_{name}_labeled"], row[f"{kind}_{name}_unlabeled"] = marked, int(here.sum()) - marked
        row.update(total)
        for k, x in row.items():
            counts.setdefault(k, []).append(x)

    for day in range(time_steps + 1):
        if day == p["LABELING_DAY"]:
            lt["labeled"] = lt["labeled"] | (label_rng.random(len(lt["uid"])) < p["LABELING_PROB"])
        if day in sample:
            record()
        if day == time_steps:
            break
        lt, to_st, a = _step(lt, lt_v, lt_rng, ids, day + 1, log)
        st, to_mpp, b = _step(st, st_v, st_rng, ids, day + 1, log)
        k = len(to_st["parent"])
        st = _join(st, _new_cells(ids.take(k), to_st["parent"], to_st["founder"], _draw_times(st_rng, st_v, k),
                                  np.zeros(k, int), to_st["labeled"], day + 1))
        np.add.at(clone_mpp, to_mpp["founder"], 1)
        for kind, x in (("LT-HSC", a), ("ST-HSC", b)):
            for name, value in zip(("divisions", "attrition", "differentiated"), x):
                total[f"{kind}_{name}_cum"] += value
        total["ST-HSC_from_LT_cum"] += k
        total["MPP_total"] += len(to_mpp["parent"])
        if log is not None:
            for uid, par, f, lab in zip(ids.take(len(to_mpp["parent"])), *to_mpp.values()):
                log["mpp"].append(SimpleNamespace(
                    unique_id=int(uid), parent_id=int(par), founder_id=int(f), cell_type="MPP", state=STATES[0],
                    division_count=0, creation_time=day + 1, end_reason=None, labeled=bool(lab)))

    if founder_stats is not None:
        founder_stats.update(
            founder_type=np.where(np.arange(n_founders) < initial_lt_hsc_count + initial_lt_quiescent,
                                  "LT-HSC", "ST-HSC"),
            lt_cells=np.bincount(lt["founder"], minlength=n_founders),
            st_cells=np.bincount(st["founder"], minlength=n_founders), mpp_produced=clone_mpp)
    if log is None:
        return counts, [], [], [], []
    cells = [SimpleNamespace(
        unique_id=int(x["uid"][i]), parent_id=None if x["parent"][i] < 0 else int(x["parent"][i]),
        founder_id=int(x["founder"][i]), cell_type=kind, state=STATES[x["state"][i]], age=int(x["age"][i]),
        division_count=int(x["divisions"][i]), creation_time=int(x["born"][i]), end_reason=None,
        labeled=bool(x["labeled"][i])) for kind, x in (("LT-HSC", lt), ("ST-HSC", st)) for i in range(len(x["uid"]))]
    return counts, cells + log["mpp"], log["history"], log["divisions"], log["attrition"]


def label_observables(counts):
    """Label quantities as Busch et al. define them, per sample day.

    Returns (fraction of LT-HSCs labelled, fraction of ST-HSCs labelled, ST fraction / LT fraction).
    """
    def fraction(kind):
        parts = [(np.asarray(counts[f"{kind}_{s}_labeled"], float), np.asarray(counts[f"{kind}_{s}_unlabeled"], float))
                 for s in ("active", "quiescent", "nonquiescent_inactive")]
        marked, rest = sum(a for a, _ in parts), sum(b for _, b in parts)
        with np.errstate(invalid="ignore", divide="ignore"):
            return marked / (marked + rest)
    lt, st = fraction("LT-HSC"), fraction("ST-HSC")
    with np.errstate(invalid="ignore", divide="ignore"):
        return lt, st, st / lt


def pool_sizes(counts):
    """Total living LT-HSCs and ST-HSCs per sample day."""
    return tuple(sum(np.asarray(counts[f"{k}_{s}_{x}"]) for s in ("active", "quiescent", "nonquiescent_inactive")
                     for x in ("labeled", "unlabeled")) for k in ("LT-HSC", "ST-HSC"))


if __name__ == "__main__":
    result = simulate_hematopoiesis(**homeostatic_start(params), params=params, time_steps=226,
                                    sample_days=[0, 44, 107, 161, 226], seed=42)[0]
    print("ST/LT label ratio:", np.round(label_observables(result)[2], 3))
    print("LT and ST pools:  ", *pool_sizes(result))
