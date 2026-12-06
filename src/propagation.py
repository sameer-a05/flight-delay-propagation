"""Measuring how a delay on an aircraft's first flight of the day carries into its
later flights (Q3).

Q3 looks back at what happened, so it uses the rotations ordered by *actual*
departure time (the legs each aircraft really flew, in the order it flew them).
That is the right order for describing the past; the prediction model (Q2) may
only use the scheduled order.

The method, in three steps:
  1. Keep "complete" aircraft-days: every flight the tail was assigned that day
     flew and landed where planned, and the recorded sequence is clean.
  2. For days with exactly L legs, put one aircraft-day per row with leg 1's
     delay, leg k's delay, leg k's scheduled hour, the carrier, and the
     scheduled ground time between legs 1 and k.
  3. For each later leg k, regress leg k's delay on leg 1's delay with those
     controls. The slope says how many minutes of leg k's delay each extra
     minute of leg-1 delay brings with it.

Fixed-length days keep the comparison fair: every leg k is estimated on the
same set of aircraft-days, so the curve shows decay rather than a changing mix
of short and long days.
"""

import numpy as np
import pandas as pd

from src.clean import EXTREME_DELAY_MIN

FIRST_LEG_DELAY_MIN = 30   # the headline scenario: a 30-minute first-leg delay


def complete_day_ids(df):
    """aircraft_day ids whose recorded day is complete and clean.

    An aircraft-day is dropped if any flight on that carrier + tail + date
      * was cancelled (the rest of the day was re-planned around a gap),
      * was diverted (it never reached the next leg's origin),
      * breaks the chain (a leg leaves from somewhere the aircraft did not land),
      * or conflicts with another record of the same tail at the same minute.
    Cancelled flights with no tail number cannot be linked to an aircraft, so
    they cannot remove a day; BTS leaves the tail blank on about 12,500 of them.
    """
    has_tail = df["aircraft_day"] >= 0
    flags = (
        df.loc[has_tail, ["aircraft_day"]]
        .assign(
            cancelled=df["CANCELLED"].eq(1),
            diverted=df["DIVERTED"].eq(1),
            chain_break=df["chain_break"],
            tail_conflict=df["tail_conflict"],
        )
        .groupby("aircraft_day")
        .max()
    )
    bad = flags.any(axis=1)
    return bad.index[~bad]


def leg_table(df, n_legs, day_ids):
    """One row per complete aircraft-day with exactly `n_legs` flown legs.

    Delays are departure delays in minutes with early departures counted as 0
    (DEP_DELAY_NEW) and capped at 12 hours, the same cap used in the EDA, so a
    flight re-timed to the next day cannot dominate a regression.

    Columns: delay_1..delay_L, hour_2..hour_L (scheduled local departure hour),
    ground_2..ground_L (scheduled ground time from leg 1's arrival to leg k's
    departure, summed over the turnarounds in between), carrier, FL_DATE.
    """
    legs = df.loc[
        df["aircraft_day"].isin(day_ids) & df["n_legs"].eq(n_legs),
        ["aircraft_day", "leg_num", "OP_UNIQUE_CARRIER", "FL_DATE", "dep_hour",
         "DEP_DELAY_NEW", "sched_turn_min"],
    ].copy()
    legs["leg_num"] = legs["leg_num"].astype(int)
    legs["delay"] = legs["DEP_DELAY_NEW"].astype("float64").clip(upper=EXTREME_DELAY_MIN)
    # Scheduled turnarounds come from the published times, so they are known in
    # advance. In actual order a few are negative (the aircraft was swapped onto a
    # flight scheduled to leave before its previous one was due in); count those as
    # zero slack rather than negative slack.
    legs["turn"] = legs["sched_turn_min"].astype("float64").clip(lower=0)

    wide = legs.pivot(index="aircraft_day", columns="leg_num", values=["delay", "dep_hour", "turn"])
    out = pd.DataFrame(index=wide.index)
    for k in range(1, n_legs + 1):
        out[f"delay_{k}"] = wide[("delay", k)]
    for k in range(2, n_legs + 1):
        out[f"hour_{k}"] = wide[("dep_hour", k)].astype(int)
        out[f"ground_{k}"] = wide[[("turn", j) for j in range(2, k + 1)]].sum(axis=1)
    first = legs[legs["leg_num"] == 1].set_index("aircraft_day")
    out["carrier"] = first["OP_UNIQUE_CARRIER"].astype(str)
    out["FL_DATE"] = first["FL_DATE"]
    return out.dropna()


def ols_clustered(y, X, clusters):
    """Ordinary least squares with standard errors clustered by `clusters`.

    Aircraft flying on the same date share that day's weather and air-traffic
    problems, so their errors are correlated. Clustering by date makes the
    confidence intervals honest about that instead of treating every aircraft-day
    as independent information.

    Returns
    -------
    beta, se : coefficients and standard errors (Series indexed like X's columns)
    influence : DataFrame, one row per cluster, one column per coefficient. Each
        entry is that cluster's contribution to the coefficient's sampling error,
        so the variance of a coefficient is the sum of its squared column. Keeping
        it lets headline_n combine several legs' slopes correctly.
    """
    Xv = X.to_numpy(dtype="float64")
    yv = np.asarray(y, dtype="float64")
    XtX_inv = np.linalg.inv(Xv.T @ Xv)
    beta = XtX_inv @ (Xv.T @ yv)
    resid = yv - Xv @ beta
    # Sum each cluster's score contributions (x times residual) ...
    scores = pd.DataFrame(Xv * resid[:, None]).groupby(np.asarray(clusters)).sum()
    n, p = Xv.shape
    g = len(scores)
    correction = g / (g - 1) * (n - 1) / (n - p)   # the usual small-sample adjustment
    # ... and map them onto the coefficients. influence' influence is the usual
    # "sandwich" covariance matrix.
    influence = pd.DataFrame(np.sqrt(correction) * scores.to_numpy() @ XtX_inv,
                             index=scores.index, columns=X.columns)
    se = np.sqrt((influence ** 2).sum())
    return pd.Series(beta, index=X.columns), se, influence


def design_matrix(table, k, date_effects=False):
    """Regressors for leg k: leg-1 delay, scheduled ground time before leg k, and
    indicator columns for leg k's scheduled hour and for the carrier.

    With date_effects=True every variable is demeaned within its flight date,
    which is the same as adding one indicator per date (a robustness check that
    removes shocks shared by all aircraft on a bad day).
    """
    X = pd.DataFrame({
        "delay_1": table["delay_1"],
        "ground_min": table[f"ground_{k}"],
    }, index=table.index)
    hours = pd.get_dummies(table[f"hour_{k}"], prefix="hour", drop_first=True, dtype=float)
    carriers = pd.get_dummies(table["carrier"], prefix="carrier", drop_first=True, dtype=float)
    X = pd.concat([X, hours, carriers], axis=1)
    y = table[f"delay_{k}"]
    if date_effects:
        dates = table["FL_DATE"]
        X = X - X.groupby(dates).transform("mean")
        y = y - y.groupby(dates).transform("mean")
        X = X.loc[:, X.abs().sum() > 0]    # drop columns that are constant within dates
    else:
        X.insert(0, "const", 1.0)
    return y, X


def decay_slopes(table, n_legs, date_effects=False):
    """Slope on leg-1 delay for each later leg k = 2..n_legs, with a 95% CI.

    Returns the slope table and, for headline_n, each cluster's influence on each
    leg's slope (one column per leg).
    """
    rows, influence = [], {}
    for k in range(2, n_legs + 1):
        y, X = design_matrix(table, k, date_effects=date_effects)
        beta, se, infl = ols_clustered(y, X, table["FL_DATE"])
        influence[k] = infl["delay_1"]
        rows.append({
            "leg": k,
            "slope": beta["delay_1"],
            "ci_low": beta["delay_1"] - 1.96 * se["delay_1"],
            "ci_high": beta["delay_1"] + 1.96 * se["delay_1"],
            "std_err": se["delay_1"],
            "aircraft_days": len(y),
        })
    return pd.DataFrame(rows).set_index("leg"), pd.DataFrame(influence)


def headline_n(slopes, influence, first_leg_delay=FIRST_LEG_DELAY_MIN):
    """Extra delay minutes across the rest of the day from a first-leg delay.

    N = first_leg_delay x (sum of the leg-k slopes).

    The legs' slopes are estimated on the same aircraft-days, so their errors are
    positively correlated. Adding each date's influence across legs before squaring
    accounts for that; treating the slopes as independent would make the interval
    too narrow.
    """
    n = first_leg_delay * slopes["slope"].sum()
    se = first_leg_delay * np.sqrt((influence.sum(axis=1) ** 2).sum())
    return n, n - 1.96 * se, n + 1.96 * se


def first_leg_comparison(df, day_ids):
    """First-leg departure delay on complete aircraft-days versus the days that were
    dropped (a cancellation, diversion or data problem somewhere in the day).

    If dropped days started worse, the airline's own response to big early delays
    (cancelling or swapping) is removing exactly the days that would propagate most.
    """
    first = df.loc[df["leg_num"].eq(1), ["aircraft_day", "DEP_DELAY_NEW"]]
    delay = first["DEP_DELAY_NEW"].astype("float64").clip(upper=EXTREME_DELAY_MIN)
    kept = first["aircraft_day"].isin(day_ids).map(
        {True: "complete day (kept)", False: "cancellation, diversion or data problem (dropped)"})
    return delay.groupby(kept).agg(
        aircraft_days="size",
        mean_first_leg_delay="mean",
        pct_first_leg_60_plus=lambda d: (d >= 60).mean() * 100,
    )
