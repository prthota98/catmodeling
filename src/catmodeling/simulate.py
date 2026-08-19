import math

import numpy as np
import pandas as pd

from catmodeling.checks import input_checks
from catmodeling.uncertainty import calc_beta_params
from catmodeling.ylt import ylt_long2short


def yltsim(
    nyearsinylt: int,
    elt: pd.DataFrame,
    columns2copy: list[str] | None = None,
    verbose: bool = False,
    secuncb: bool = False,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Simulate a long-format YLT from an ELT, using Poisson simulation.

    For each of `nyearsinylt` years, the number of events is drawn from
    a Poisson distribution with mean equal to the ELT's total annual
    rate (the sum of `mrate`). Each event is then assigned to a
    randomly selected ELT event, weighted by `mrate`.

    `elt` must contain `evid`, `mrate`, and `mloss` columns.
    `columns2copy` lists any extra ELT columns to copy through to the
    output for each simulated event.
    """
    columns2copy = columns2copy or []
    input_checks(elt, ["evid", "mrate", "mloss", *columns2copy])

    if rng is None:
        rng = np.random.default_rng()

    evidflag = "evid" in elt.columns
    slossflag = "sloss" in elt.columns
    expoflag = "expo" in elt.columns

    if secuncb and not slossflag:
        raise ValueError("secuncb=True requires a 'sloss' column in elt.")
    if secuncb and not expoflag:
        raise ValueError("secuncb=True requires an 'expo' column in elt.")

    if secuncb:
        betaparams = calc_beta_params(
            elt["mloss"].to_numpy(), elt["sloss"].to_numpy(), elt["expo"].to_numpy()
        )
        eventalpha = betaparams["eventalpha"]
        eventbeta = betaparams["eventbeta"]
        expo_arr = elt["expo"].to_numpy()

    total_rate = elt["mrate"].sum()
    nevents_in_year = rng.poisson(total_rate, size=nyearsinylt)
    nsimevents = int(nevents_in_year.sum())

    if verbose:
        print(f"total annual rate={total_rate}")
        print(f"total number of simulated events={nsimevents}")

    # which year each simulated event belongs to (years numbered from 1)
    year = np.repeat(np.arange(1, nyearsinylt + 1), nevents_in_year)

    # which ELT row was selected for each simulated event, weighted by mrate
    probs = elt["mrate"].to_numpy() / total_rate
    eltrow = rng.choice(len(elt), size=nsimevents, replace=True, p=probs)

    mloss = elt["mloss"].to_numpy()[eltrow]
    if secuncb:
        loss = expo_arr[eltrow] * rng.beta(eventalpha[eltrow], eventbeta[eltrow])
    else:
        loss = mloss  # no secondary uncertainty: simulated loss == mean loss

    longylt = pd.DataFrame({
        "year": year,
        "yltrow": np.arange(nsimevents),
        "eltrow": eltrow,
    })

    if evidflag:
        longylt["evid"] = elt["evid"].to_numpy()[eltrow]
    if expoflag:
        longylt["expo"] = elt["expo"].to_numpy()[eltrow]

    longylt["mloss"] = mloss
    longylt["loss"] = loss

    if slossflag:
        longylt["sloss"] = elt["sloss"].to_numpy()[eltrow]

    for col in columns2copy:
        longylt[col] = elt[col].to_numpy()[eltrow]

    return longylt


def yltsim_inc(
    elt: pd.DataFrame,
    longylt1: pd.DataFrame,
    rate_adjustments_by_event: np.ndarray,
    verbose: bool = False,
    secuncb: bool = False,
    randomday: bool = True,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Simulate an adjusted long-format YLT from an existing one, using incremental simulation.

    `longylt1` should be a longylt in the format produced by `yltsim`
    (it needs `year`, `eltrow`, and `mloss` columns), simulated from
    `elt`. `rate_adjustments_by_event` is an (n_events, 2) array, one
    row per ELT event, giving the mean and standard deviation of a
    multiplicative rate adjustment for that event.

    Each year draws one shared random shock, so rate adjustments are
    perfectly correlated across events within a year but independent
    across years. Events already in `longylt1` are kept or dropped
    based on their adjusted rate (always kept if the rate rose or
    stayed the same, kept with a probability equal to the adjustment
    if it fell); events with rates that rose also get a chance of
    being newly added, based on just the increase above the original
    rate. This keeps the new YLT close to the original one, rather
    than introducing a whole new batch of independent simulation noise.
    """
    input_checks(elt, ["mrate", "mloss"], "yltsim_inc")
    input_checks(longylt1, ["year", "eltrow", "mloss"], "yltsim_inc")

    if rng is None:
        rng = np.random.default_rng()

    # the number of years, derived from the short YLT (one row per year)
    # rather than from len(longylt1) (one row per *event*, which is a
    # different, usually smaller, number whenever the ELT's total rate
    # is below roughly 1/year)
    shortylt1 = ylt_long2short(longylt1)
    nyears = len(shortylt1)

    if verbose:
        print(f"nyears={nyears}")

    # convert the mean/sd rate adjustments to log-normal parameters
    ee = rate_adjustments_by_event[:, 0]
    vv = rate_adjustments_by_event[:, 1]
    ff = 1 + vv / (ee * ee)
    mu = np.log(ee / np.sqrt(ff))
    sg = np.sqrt(np.log(ff))

    nevents_in_elt = len(elt)

    evidflag = "evid" in elt.columns
    dayflag = "day" in elt.columns
    wspdflag = "wspd" in elt.columns
    lflatflag = "lflat" in elt.columns
    lflonflag = "lflon" in elt.columns
    lfregflag = "lfreg" in elt.columns
    catflag = "cat" in elt.columns

    slossflag = "sloss" in elt.columns
    expoflag = "expo" in elt.columns
    if secuncb and not slossflag:
        raise ValueError("secuncb=True requires a 'sloss' column in elt.")
    if secuncb and not expoflag:
        raise ValueError("secuncb=True requires an 'expo' column in elt.")

    if secuncb:
        betaparams = calc_beta_params(
            elt["mloss"].to_numpy(), elt["sloss"].to_numpy(), elt["expo"].to_numpy()
        )
        eventalpha = betaparams["eventalpha"]
        eventbeta = betaparams["eventbeta"]
        expo_arr = elt["expo"].to_numpy()

    if dayflag and randomday:
        alldays = elt["day"].to_numpy()

    # one shared random shock per year, then every event's actual rate
    # adjustment for that year (nyears x nevents_in_elt, one z per row)
    z = rng.normal(size=nyears)
    adjustment_matrix = np.exp(mu[None, :] + z[:, None] * sg[None, :])

    # --- part 1: copy or drop each existing event in longylt1 -----------

    years_idx = longylt1["year"].to_numpy() - 1  # 1-indexed year -> 0-indexed row
    eltrows1 = longylt1["eltrow"].to_numpy()
    adjustment_per_row = adjustment_matrix[years_idx, eltrows1]

    is_increase = adjustment_per_row >= 1
    coin_flips = rng.random(len(longylt1))
    copy_mask = is_increase | (coin_flips < adjustment_per_row)

    copied = longylt1.loc[copy_mask]

    copied_df = pd.DataFrame({
        "year": copied["year"].to_numpy(),
        "origin": "copied",
        "oldyltrow": copied.index.to_numpy(),
        "eltrow": copied["eltrow"].to_numpy(),
        "mloss": copied["mloss"].to_numpy(),
    })
    if evidflag:
        copied_df["evid"] = copied["evid"].to_numpy()
    if dayflag:
        copied_df["day"] = copied["day"].to_numpy()
    if wspdflag:
        copied_df["wspd"] = copied["wspd"].to_numpy()
    if lflatflag:
        copied_df["lflat"] = copied["lflat"].to_numpy()
    if lflonflag:
        copied_df["lflon"] = copied["lflon"].to_numpy()
    if lfregflag:
        copied_df["lfreg"] = copied["lfreg"].to_numpy()
    if catflag:
        copied_df["cat"] = copied["cat"].to_numpy()

    # --- part 2: add new events for the rate increase above 1x ----------

    extra_rate_matrix = elt["mrate"].to_numpy()[None, :] * np.maximum(adjustment_matrix - 1, 0)
    total_extra_rate_per_year = extra_rate_matrix.sum(axis=1)
    n_extra_per_year = rng.poisson(total_extra_rate_per_year)

    added_years = []
    added_eltrows = []
    for j in range(nyears):
        n_extra = int(n_extra_per_year[j])
        if n_extra == 0:
            continue
        weights = extra_rate_matrix[j, :]
        weights = weights / weights.sum()
        selected = rng.choice(nevents_in_elt, size=n_extra, replace=True, p=weights)
        added_years.append(np.full(n_extra, j + 1))
        added_eltrows.append(selected)

    if added_years:
        added_year = np.concatenate(added_years)
        added_eltrow = np.concatenate(added_eltrows)
    else:
        added_year = np.array([], dtype=int)
        added_eltrow = np.array([], dtype=int)

    if secuncb:
        mloss_added = expo_arr[added_eltrow] * rng.beta(eventalpha[added_eltrow], eventbeta[added_eltrow])
    else:
        mloss_added = elt["mloss"].to_numpy()[added_eltrow]

    added_df = pd.DataFrame({
        "year": added_year,
        "origin": "added",
        "oldyltrow": pd.array([pd.NA] * len(added_eltrow), dtype="Int64"),
        "eltrow": added_eltrow,
        "mloss": mloss_added,
    })
    if evidflag:
        added_df["evid"] = elt["evid"].to_numpy()[added_eltrow]
    if dayflag:
        if randomday:
            added_df["day"] = rng.choice(alldays, size=len(added_eltrow), replace=True)
        else:
            added_df["day"] = elt["day"].to_numpy()[added_eltrow]
    if wspdflag:
        added_df["wspd"] = elt["wspd"].to_numpy()[added_eltrow]
    if lflatflag:
        added_df["lflat"] = elt["lflat"].to_numpy()[added_eltrow]
    if lflonflag:
        added_df["lflon"] = elt["lflon"].to_numpy()[added_eltrow]
    if lfregflag:
        added_df["lfreg"] = elt["lfreg"].to_numpy()[added_eltrow]
    if catflag:
        added_df["cat"] = elt["cat"].to_numpy()[added_eltrow]

    # --- combine, and re-sort by year (copied/added were built as two
    # separate blocks, not interleaved year by year, so this is needed
    # to restore the ascending-year order that ylt_long2short requires ---

    copied_df["oldyltrow"] = copied_df["oldyltrow"].astype("Int64")
    longylt2 = pd.concat([copied_df, added_df], ignore_index=True)
    longylt2 = longylt2.sort_values("year", kind="stable").reset_index(drop=True)
    longylt2.insert(3, "yltrow", np.arange(len(longylt2)))

    return longylt2


def yltsurgery(
    longylt1: pd.DataFrame,
    rate_adjustments_by_event: np.ndarray,
    columns2copy: list[str] | None = None,
    verbose: bool = False,
    randomday: bool = True,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Simulate an adjusted long-format YLT from an existing one, using the surgery algorithm.

    Unlike `yltsim_inc`, this works directly from `longylt1` alone, with
    no need for the original ELT, useful if it's unavailable. Rate
    adjustments are specified per row of `longylt1` (one mean/sd pair
    per event occurrence), rather than per underlying ELT event, so the
    same physical event occurring more than once in `longylt1` can be
    given different adjustments for each occurrence.

    Note: unlike `yltsurgery_groups`, the faster, block-based
    successor to this algorithm, this needs a full (n_years x
    n_events) matrix of simulated rate adjustments, so it can be slow
    and memory-heavy for very large YLTs.
    """
    columns2copy = columns2copy or []
    input_checks(longylt1, ["year", "evid", "loss", *columns2copy], "yltsurgery")

    if rng is None:
        rng = np.random.default_rng()

    shortylt1 = ylt_long2short(longylt1)
    nyears = len(shortylt1)

    ee = rate_adjustments_by_event[:, 0]
    vv = rate_adjustments_by_event[:, 1]
    ff = 1 + vv / (ee * ee)
    mu = np.log(ee / np.sqrt(ff))
    sg = np.sqrt(np.log(ff))

    nevents_in_ylt1 = len(longylt1)
    dayflag = "day" in longylt1.columns
    if dayflag and randomday:
        alldays = longylt1["day"].to_numpy()

    if verbose:
        print(f"nevents_in_ylt1={nevents_in_ylt1}")
        print(f"nyears={nyears}")

    # one shared random shock per year, then every longylt1 row's actual
    # rate adjustment under that year's shock (nyears x nevents_in_ylt1)
    z = rng.normal(size=nyears)
    adjustment_matrix = np.exp(mu[None, :] + z[:, None] * sg[None, :])

    # --- part 1: copy or drop each existing row, using its own year's shock ---

    years_idx = longylt1["year"].to_numpy() - 1
    row_idx = np.arange(nevents_in_ylt1)
    adjustment_per_row = adjustment_matrix[years_idx, row_idx]

    is_increase = adjustment_per_row >= 1
    coin_flips = rng.random(nevents_in_ylt1)
    copy_mask = is_increase | (coin_flips < adjustment_per_row)

    copied = longylt1.loc[copy_mask]

    copied_dict = {
        "year": copied["year"].to_numpy(),
        "origin": "copied",
        "oldyear": copied["year"].to_numpy(),
        "oldyltrow": copied.index.to_numpy(),
        "evid": copied["evid"].to_numpy(),
    }
    if dayflag:
        copied_dict["day"] = copied["day"].to_numpy()
    copied_dict["loss"] = copied["loss"].to_numpy()
    for col in columns2copy:
        copied_dict[col] = copied[col].to_numpy()
    copied_df = pd.DataFrame(copied_dict)

    # --- part 2: add extra events, drawn from any row of longylt1 --------
    # (each year's candidate weights use that year's own shock applied to
    #  *every* row, not just rows that occurred in that year)

    extra_rate_matrix = np.maximum(adjustment_matrix - 1, 0) / nyears
    total_extra_rate_per_year = extra_rate_matrix.sum(axis=1)
    n_extra_per_year = rng.poisson(total_extra_rate_per_year)

    added_years = []
    added_selected = []
    for j in range(nyears):
        n_extra = int(n_extra_per_year[j])
        if n_extra == 0:
            continue
        weights = extra_rate_matrix[j, :]
        weights = weights / weights.sum()
        selected = rng.choice(nevents_in_ylt1, size=n_extra, replace=True, p=weights)
        added_years.append(np.full(n_extra, j + 1))
        added_selected.append(selected)

    if added_years:
        added_year = np.concatenate(added_years)
        added_selected = np.concatenate(added_selected)
    else:
        added_year = np.array([], dtype=int)
        added_selected = np.array([], dtype=int)

    added_dict = {
        "year": added_year,
        "origin": "added",
        "oldyear": longylt1["year"].to_numpy()[added_selected],
        "oldyltrow": added_selected,
        "evid": longylt1["evid"].to_numpy()[added_selected],
    }
    if dayflag:
        if randomday:
            added_dict["day"] = rng.choice(alldays, size=len(added_selected), replace=True)
        else:
            added_dict["day"] = longylt1["day"].to_numpy()[added_selected]
    added_dict["loss"] = longylt1["loss"].to_numpy()[added_selected]
    for col in columns2copy:
        added_dict[col] = longylt1[col].to_numpy()[added_selected]
    added_df = pd.DataFrame(added_dict)

    longylt2 = pd.concat([copied_df, added_df], ignore_index=True)
    longylt2 = longylt2.sort_values("year", kind="stable").reset_index(drop=True)
    longylt2.insert(5, "newyltrow", np.arange(len(longylt2)))

    return longylt2


def yltsurgery_groups(
    longylt1: pd.DataFrame,
    rate_adjustments_by_event: np.ndarray,
    groups: np.ndarray,
    columns2copy: list[str] | None = None,
    secunc: bool = False,
    verbose: bool = False,
    randomday: bool = True,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Simulate an adjusted long-format YLT from an existing one, using the grouped surgery algorithm.

    Like `yltsurgery`, this works directly from `longylt1` with no need
    for the original ELT. Rate adjustments and `groups` are specified
    per row of `longylt1`; each row belongs to exactly one group.

    Only the mean rate adjustment is used, adjustment uncertainty (a
    per-event standard deviation) isn't simulated by this algorithm.
    Within each group, the number of events to remove or add is chosen
    deterministically to hit the group's target rate change as closely
    as possible; which specific events are removed/added, and which
    years newly added events land in, is still random. This front-loads
    all the randomness into one pass over groups rather than
    resimulating year by year, which is both faster and lower-variance
    than `yltsurgery`.
    """
    columns2copy = columns2copy or []
    input_checks(longylt1, ["year", "evid", "loss", *columns2copy], "yltsurgery_groups")

    if rng is None:
        rng = np.random.default_rng()

    shortylt1 = ylt_long2short(longylt1)
    nyears = len(shortylt1)
    nevents_in_ylt1 = len(longylt1)

    dayflag = "day" in longylt1.columns
    if dayflag and randomday:
        alldays = longylt1["day"].to_numpy()

    mlossflag = "mloss" in longylt1.columns
    slossflag = "sloss" in longylt1.columns
    expoflag = "expo" in longylt1.columns
    if secunc and not mlossflag:
        raise ValueError("secunc=True requires an 'mloss' column in longylt1.")
    if secunc and not slossflag:
        raise ValueError("secunc=True requires a 'sloss' column in longylt1.")
    if secunc and not expoflag:
        raise ValueError("secunc=True requires an 'expo' column in longylt1.")

    if secunc:
        betaparams = calc_beta_params(
            longylt1["mloss"].to_numpy(), longylt1["sloss"].to_numpy(), longylt1["expo"].to_numpy()
        )
        eventalpha = betaparams["eventalpha"]
        eventbeta = betaparams["eventbeta"]
        expo_arr = longylt1["expo"].to_numpy()

    if verbose:
        print(f"nevents_in_ylt1={nevents_in_ylt1}")
        print(f"nyears={nyears}")

    mean_adjustment = rate_adjustments_by_event[:, 0]

    # --- stage 1: decide, per group, who to remove and who/where to add ---

    remove_mask = np.zeros(nevents_in_ylt1, dtype=bool)
    added_template_chunks = []
    added_year_chunks = []

    for group_id in np.unique(groups):
        group_rows = np.flatnonzero(groups == group_id)
        group_length = len(group_rows)
        if group_length == 0:
            continue

        group_rate_change = mean_adjustment[group_rows].mean()

        if group_rate_change < 1:
            num = round(group_length * (1 - group_rate_change))
            if num > 0:
                to_remove = rng.choice(group_rows, size=num, replace=False)
                remove_mask[to_remove] = True
        else:
            num = round(group_length * (group_rate_change - 1))
            if num > 0:
                if num <= group_length:
                    to_add = rng.choice(group_rows, size=num, replace=False)
                else:
                    ratio = math.ceil(num / group_length)
                    expanded = np.tile(group_rows, ratio)
                    to_add = rng.choice(expanded, size=num, replace=False)
                added_template_chunks.append(to_add)
                added_year_chunks.append(rng.integers(1, nyears + 1, size=num))

    if added_template_chunks:
        added_template_rows = np.concatenate(added_template_chunks)
        added_years = np.concatenate(added_year_chunks)
    else:
        added_template_rows = np.array([], dtype=int)
        added_years = np.array([], dtype=int)

    # --- stage 2: assemble the new longylt; no further randomness needed ---

    copied = longylt1.loc[~remove_mask]
    copied_dict = {"year": copied["year"].to_numpy()}
    if dayflag:
        copied_dict["day"] = copied["day"].to_numpy()
    copied_dict["origin"] = "copied"
    copied_dict["oldyear"] = copied["year"].to_numpy()
    copied_dict["oldyltrow"] = copied.index.to_numpy()
    copied_dict["evid"] = copied["evid"].to_numpy()
    copied_dict["loss"] = copied["loss"].to_numpy()
    for col in columns2copy:
        copied_dict[col] = copied[col].to_numpy()
    copied_df = pd.DataFrame(copied_dict)

    added_dict = {"year": added_years}
    if dayflag:
        if randomday:
            added_dict["day"] = rng.choice(alldays, size=len(added_template_rows), replace=True)
        else:
            added_dict["day"] = longylt1["day"].to_numpy()[added_template_rows]
    added_dict["origin"] = "added"
    added_dict["oldyear"] = longylt1["year"].to_numpy()[added_template_rows]
    added_dict["oldyltrow"] = added_template_rows
    added_dict["evid"] = longylt1["evid"].to_numpy()[added_template_rows]
    if secunc:
        added_dict["loss"] = expo_arr[added_template_rows] * rng.beta(
            eventalpha[added_template_rows], eventbeta[added_template_rows]
        )
    else:
        added_dict["loss"] = longylt1["loss"].to_numpy()[added_template_rows]
    for col in columns2copy:
        added_dict[col] = longylt1[col].to_numpy()[added_template_rows]
    added_df = pd.DataFrame(added_dict)

    longylt2 = pd.concat([copied_df, added_df], ignore_index=True)
    longylt2 = longylt2.sort_values("year", kind="stable").reset_index(drop=True)
    longylt2.insert(longylt2.columns.get_loc("loss"), "newyltrow", np.arange(len(longylt2)))

    return longylt2
