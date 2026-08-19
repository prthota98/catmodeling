import sys

import numpy as np
import pandas as pd

from catmodeling.checks import input_checks
from catmodeling.ylt import ylt_long2short


def elt_diagnostics_aaeaal(elt: pd.DataFrame) -> dict:
    """Calculate AAE and AAL directly from an ELT (analytically, not by simulation).

    `elt` must contain `mrate` and `mloss` columns.
    """
    input_checks(elt, ["mrate", "mloss"], "elt_diagnostics")

    return {
        "AAE": elt["mrate"].sum(),
        "AAL": (elt["mloss"] * elt["mrate"]).sum(),
    }


def elt_diagnostics_aaeaal_by_cat(elt: pd.DataFrame) -> dict:
    """Calculate AAE and AAL from an ELT, broken down by category.

    `elt` must contain `mrate`, `mloss`, and `cat` columns. Categories
    are labeled with positive integers 1..max(cat); this isn't
    specific to hurricanes, `cat` can represent any peril's severity
    classification.
    """
    input_checks(elt, ["mrate", "mloss", "cat"], "elt_diagnostics_by_cat")

    ncat = int(elt["cat"].max())
    cats = np.arange(1, ncat + 1)

    mlossrate = elt["mloss"] * elt["mrate"]
    per_cat = pd.DataFrame({"mrate": elt["mrate"], "mlossrate": mlossrate, "cat": elt["cat"]})
    grouped = per_cat.groupby("cat")[["mrate", "mlossrate"]].sum().reindex(cats, fill_value=0)

    AAEbycat = grouped["mrate"].to_numpy()
    AALbycat = grouped["mlossrate"].to_numpy()
    AALbycatpc = 100 * AALbycat / mlossrate.sum()

    return {"AAEbycat": AAEbycat, "AALbycat": AALbycat, "AALbycatpc": AALbycatpc}


def elt_diagnostics_aaeaal_with_adj(elt: pd.DataFrame, adjustmentsbycatevent: np.ndarray) -> dict:
    """Calculate AAE and AAL from an ELT, adjusted by simulated stochastic-parameter rate adjustments.

    Doesn't produce an adjusted ELT, just the resulting AAE/AAL, useful
    e.g. for testing code that produces adjusted YLTs against an
    analytical expectation.

    `adjustmentsbycatevent` is a (n_cat, n_samples) array of simulated
    rate-adjustment draws, one row per category (an adjustment of 1
    means no change). Despite the name, the number of columns is
    independent of the number of events in `elt`, it's simulated
    samples, not one column per ELT event.
    """
    input_checks(elt, ["mrate", "mloss", "cat"], "adj_elt_diagnostics")

    adjustmentsbycatevent = np.asarray(adjustmentsbycatevent)
    if adjustmentsbycatevent.ndim != 2:
        raise ValueError("adjustmentsbycatevent must be 2-dimensional.")

    ncat = adjustmentsbycatevent.shape[0]
    cats = np.arange(1, ncat + 1)
    meansim = adjustmentsbycatevent.mean(axis=1)

    mlossrate = elt["mloss"] * elt["mrate"]
    per_cat = pd.DataFrame({"mrate": elt["mrate"], "mlossrate": mlossrate, "cat": elt["cat"]})
    grouped = per_cat.groupby("cat")[["mrate", "mlossrate"]].sum().reindex(cats, fill_value=0)
    ser = grouped["mrate"].to_numpy()
    serl = grouped["mlossrate"].to_numpy()

    return {"AAE": float((meansim * ser).sum()), "AAL": float((meansim * serl).sum())}


def elt_diagnostics_epcurves(elt: pd.DataFrame) -> dict:
    """Convert ELT rates into plotting positions for CEP, EEF, and OEP.

    `elt` needs an `mrate` column only, and its rows are assumed to
    already be in the order you want the curve plotted (e.g. sorted by
    loss). Uses the Hazen plotting position.

    Returns a dict with `cep` (conditional exceedance probability),
    `eef` (expected exceedance frequency), and `oep` (occurrence
    exceedance probability).
    """
    er = elt["mrate"].to_numpy()
    annualrate = er.sum()
    ner = er / annualrate  # normalized event rates, sum to 1

    cep = 1 - np.cumsum(ner) + ner / 2
    eef = annualrate * cep
    oep = 1 - np.exp(-eef)

    return {"cep": cep, "eef": eef, "oep": oep}


def elt_diagnostics_epcurves_with_adj(elt: pd.DataFrame, adjustmentsbycatyear: np.ndarray) -> dict:
    """Convert ELT rates into plotting positions for CEP, EEF, and OEP, with rate adjustments by category and year.

    Generalizes `elt_diagnostics_epcurves` to rate adjustments that
    vary by category and by year (e.g. drawn from a stochastic
    parameter simulation), working out the resulting curves
    analytically rather than by actually simulating years.

    `elt` needs `mrate` and `cat` columns, with rows already in the
    order you want the curve plotted (e.g. sorted by loss). Categories
    are labeled with positive integers 1..ncat, as in
    `elt_diagnostics_aaeaal_by_cat`. `adjustmentsbycatyear` is an
    `(ncat, nyears)` array of rate adjustments (a value of 1 means no
    change).

    Uses the Hazen plotting position, averaged across years. Returns a
    dict with `cep`, `eef`, and `oep`.
    """
    input_checks(elt, ["mrate", "cat"], "elt_diagnostics_epcurves_with_adj")

    adjustmentsbycatyear = np.asarray(adjustmentsbycatyear)
    mrate = elt["mrate"].to_numpy()
    cat = elt["cat"].to_numpy().astype(int)

    adj_by_event = adjustmentsbycatyear[cat - 1, :]  # (nevents, nyears)
    rate = adj_by_event * mrate[:, None]

    sumrate1 = rate.sum(axis=0)  # total rate per year, (nyears,)
    nrate = rate / sumrate1  # normalized event rates per year, each year's column sums to 1

    cep1 = 1 - np.cumsum(nrate, axis=0) + nrate / 2
    cep = cep1.mean(axis=1)

    eef1 = sumrate1 * cep1
    eef = eef1.mean(axis=1)

    oep = (1 - np.exp(-eef1)).mean(axis=1)

    return {"cep": cep, "eef": eef, "oep": oep}


def elt_rate_adjustments_cat_2_event(elt: pd.DataFrame, rate_adjustments_by_cat: dict) -> np.ndarray:
    """Map rate adjustments by category to rate adjustments by event, for an ELT.

    Lets you specify rate adjustments by category (easy to do) and
    then assign those adjustments to every event in an ELT.

    `elt` needs a `cat` column of positive integers. `rate_adjustments_by_cat`
    must have `"mn"` and `"sd"` keys, each an array of mean/sd
    adjustments indexed by category, starting at category 1.

    Returns an (n_events, 2) array, column 0 the mean adjustment and
    column 1 the sd adjustment.
    """
    input_checks(elt, ["cat"], "elt_rate_adjustments_cat_2_event")

    cat = elt["cat"].to_numpy()
    mn = np.asarray(rate_adjustments_by_cat["mn"])
    sd = np.asarray(rate_adjustments_by_cat["sd"])

    maxcat = len(mn)
    if (cat > maxcat).any() or (cat < 1).any():
        bad = cat[(cat > maxcat) | (cat < 1)]
        raise ValueError(
            f"Some events have a cat value out of range for the given "
            f"rate_adjustments_by_cat arrays (length {maxcat}): {bad}"
        )

    idx = cat - 1
    return np.column_stack([mn[idx], sd[idx]])


def elt_rate_adjustments_regcat_2_event(elt: pd.DataFrame, rate_adjustments_by_regcat: dict) -> np.ndarray:
    """Map rate adjustments by region and category to rate adjustments by event, for an ELT.

    Lets you specify rate adjustments by region and category (easy to
    do) and then assign those adjustments to every event in an ELT.

    `elt` needs `cat` and `region` columns of positive integers.
    `rate_adjustments_by_regcat` must have `"mn"` and `"sd"` keys, each
    an `(n_regions, n_cats)` array, indexed by region and category
    (both starting at 1).

    Returns an (n_events, 2) array, column 0 the mean adjustment and
    column 1 the sd adjustment.
    """
    input_checks(elt, ["cat", "region"], "elt_rate_adjustments_regcat_2_event")

    cat = elt["cat"].to_numpy()
    region = elt["region"].to_numpy()
    mn = np.asarray(rate_adjustments_by_regcat["mn"])
    sd = np.asarray(rate_adjustments_by_regcat["sd"])

    maxreg, maxcat = mn.shape
    if (cat > maxcat).any() or (cat < 1).any():
        bad = cat[(cat > maxcat) | (cat < 1)]
        raise ValueError(
            f"Some events have a cat value out of range for the given "
            f"rate_adjustments_by_regcat arrays ({maxcat} categories): {bad}"
        )
    if (region > maxreg).any() or (region < 1).any():
        bad = region[(region > maxreg) | (region < 1)]
        raise ValueError(
            f"Some events have a region value out of range for the given "
            f"rate_adjustments_by_regcat arrays ({maxreg} regions): {bad}"
        )

    reg_idx = region - 1
    cat_idx = cat - 1
    return np.column_stack([mn[reg_idx, cat_idx], sd[reg_idx, cat_idx]])


def ylt_diagnostics_aaeaal(longylt: pd.DataFrame, nyearsinylt: int = 0) -> dict:
    """Calculate average and standard deviation of annual event count and loss for a longylt.

    Builds a short YLT via `ylt_long2short` internally.

    Returns a dict with `AAE` (average annual events), `AAL` (average
    annual loss), `SAE` (standard deviation of annual events), and
    `SAL` (standard deviation of annual loss).
    """
    shortylt = ylt_long2short(longylt, nyearsinylt)

    nevents_in_year = shortylt["nevents_in_year"]
    loss_in_year = shortylt["loss_in_year"]

    return {
        "AAE": nevents_in_year.mean(),
        "AAL": loss_in_year.mean(),
        "SAE": nevents_in_year.std(),
        "SAL": loss_in_year.std(),
    }


def ylt_diagnostics_aaeaal_printf(longylt: pd.DataFrame, nyearsinylt: int = 0) -> None:
    """Print AAE and AAL for a longylt to the screen."""
    diag1 = ylt_diagnostics_aaeaal(longylt, nyearsinylt)
    print(f"   nevents={len(longylt)}")
    print(f"   ylt aae,aal={round(diag1['AAE'], 4)},{diag1['AAL']}")


def ylt_diagnostics_aaeaal_change_printf(
    longylt1: pd.DataFrame, longylt2: pd.DataFrame, nyearsinylt: int = 0
) -> None:
    """Print percentage changes in AAE and AAL between two longylts to the screen."""
    diag1 = ylt_diagnostics_aaeaal(longylt1, nyearsinylt)
    diag2 = ylt_diagnostics_aaeaal(longylt2, nyearsinylt)

    aaepc = 100 * (diag2["AAE"] - diag1["AAE"]) / diag1["AAE"]
    aalpc = 100 * (diag2["AAL"] - diag1["AAL"]) / diag1["AAL"]

    print("*: % changes in aae and aal")
    print(f"   pc changes aae,aal={round(aaepc, 2)},{aalpc}")


def ylt_diagnostics_aaeaal_by_catf(
    longylt: pd.DataFrame,
    nyearsinylt: int = 0,
    mincat: int | None = None,
    maxcat: int | None = None,
) -> dict:
    """Calculate AAE and AAL by category for a longylt.

    Returns per-category counts (`Nbycat`), AAE (`AAEbycat`), and AAL
    (`AALbycat`), each with an extra final entry summed across all
    categories. `mincat`/`maxcat` default to the range found in the
    data, but it's best to specify them explicitly so the output shape
    doesn't depend on what happens to be present in a given longylt.
    """
    input_checks(longylt, ["year", "loss", "cat"], "ylt_diagnostics_aaeaal_by_cat")

    shortylt = ylt_long2short(longylt, nyearsinylt)
    nyears = len(shortylt)

    if mincat is None:
        mincat = int(longylt["cat"].min())
    if maxcat is None:
        maxcat = int(longylt["cat"].max())

    cats = np.arange(mincat, maxcat + 1)
    per_cat = longylt.groupby("cat")["loss"].agg(["count", "sum"]).reindex(cats, fill_value=0)

    Nbycat = per_cat["count"].to_numpy()
    AALbycat = per_cat["sum"].to_numpy() / nyears
    AAEbycat = Nbycat / nyears

    return {
        "Nbycat": np.append(Nbycat, Nbycat.sum()),
        "AAEbycat": np.append(AAEbycat, AAEbycat.sum()),
        "AALbycat": np.append(AALbycat, AALbycat.sum()),
    }


def _cat_columns(ncat: int) -> list[str]:
    if ncat == 5:
        return ["  cat 1", "  cat 2", "  cat 3", "  cat 4", "  cat 5", "all cat"]
    if ncat == 6:
        return ["  cat 0", "  cat 1", "  cat 2", "  cat 3", "  cat 4", "  cat 5", "all cat"]
    return ["  cat-1", "  cat 0", "  cat 1", "  cat 2", "  cat 3", "  cat 4", "  cat 5", "all cat"]


def ylt_diagnostics_aaeaal_by_cat_printf(
    longylt: pd.DataFrame,
    nyearsinylt: int = 0,
    mincat: int | None = None,
    maxcat: int | None = None,
    verbose: bool = False,
) -> None:
    """Print AAE and AAL by category for a longylt, in a labeled table.

    `mincat`/`maxcat` must span exactly 5, 6, or 7 categories (cat 1-5,
    cat 0-5, or cat -1-5, the standard hurricane category schemes).
    """
    print("*: AAE by cat")
    ncat = 1 + maxcat - mincat
    if ncat < 5 or ncat > 7:
        raise ValueError(
            "For ylt_diagnostics_aaeaal_by_cat_printf, ncat must be 5, 6, or 7."
        )

    y1 = ylt_diagnostics_aaeaal_by_catf(longylt, nyearsinylt, mincat=mincat, maxcat=maxcat)
    columns = _cat_columns(ncat)

    df = pd.DataFrame([np.round(y1["AAEbycat"], 2)], columns=columns, index=["   ylt"])
    print(df)
    print()

    print("*: AAL by cat")
    df = pd.DataFrame([np.round(y1["AALbycat"], 0)], columns=columns, index=["   ylt"])
    print(df)
    print()


def ylt_diagnostics_aaeaal_by_cat_change_printf(
    longylt1: pd.DataFrame,
    longylt2: pd.DataFrame,
    mincat: int,
    maxcat: int,
    nyearsinylt: int = 0,
    verbose: bool = False,
) -> None:
    """Print AAE and AAL by category for two longylts, with percentage changes.

    `mincat`/`maxcat` must span exactly 5, 6, or 7 categories (cat 1-5,
    cat 0-5, or cat -1-5, the standard hurricane category schemes).
    """
    print("*: Event numbers by cat, and % changes")
    ncat = 1 + maxcat - mincat
    if ncat < 5 or ncat > 7:
        raise ValueError(
            "For ylt_diagnostics_aaeaal_by_cat_change_printf, ncat must be 5, 6, or 7."
        )

    y1 = ylt_diagnostics_aaeaal_by_catf(longylt1, nyearsinylt, mincat=mincat, maxcat=maxcat)
    y2 = ylt_diagnostics_aaeaal_by_catf(longylt2, nyearsinylt, mincat=mincat, maxcat=maxcat)
    columns = _cat_columns(ncat)

    y1e, y2e = y1["AAEbycat"], y2["AAEbycat"]
    df = pd.DataFrame(
        [np.round(y1e, 2), np.round(y2e, 2), np.round(100 * (y2e - y1e) / y1e, 2)],
        columns=columns,
        index=["   ylt1", "   ylt2", "   % change"],
    )
    print(df)
    print()

    print("*: Loss by cat, and % changes")
    y1a, y2a = y1["AALbycat"], y2["AALbycat"]
    df = pd.DataFrame(
        [np.round(y1a, 0), np.round(y2a, 0), np.round(100 * (y2a - y1a) / y1a, 2)],
        columns=columns,
        index=["   ylt1", "   ylt2", "   % change"],
    )
    print(df)
    print()


def ylt_rate_adjustments_cat_2_row(longylt: pd.DataFrame, ratesbycat: dict) -> np.ndarray:
    """Map rate adjustments by category to rate adjustments by row (event), for a longylt.

    `ratesbycat` must have `"mn"` and `"sd"` keys, each an array of
    mean/sd adjustments indexed by category, starting at category -1.

    Returns an (n_events, 2) array, column 0 the mean adjustment and
    column 1 the sd adjustment, ready for `yltsurgery`.
    """
    input_checks(longylt, ["year", "cat"], "ylt_rate_adjustments_cat_2_row")

    cat = longylt["cat"].to_numpy()
    mn = np.asarray(ratesbycat["mn"])
    sd = np.asarray(ratesbycat["sd"])

    idx = cat + 1  # categories run from -1 upward, offset to a 0-based index
    if (idx < 0).any() or (idx >= len(mn)).any():
        bad = cat[(idx < 0) | (idx >= len(mn))]
        raise ValueError(
            f"Some events have a cat value out of range for the given ratesbycat "
            f"arrays (length {len(mn)}): {bad}"
        )

    return np.column_stack([mn[idx], sd[idx]])


def ylt_rate_adjustments_catreg_2_row(longylt: pd.DataFrame, ratesbycatreg: dict) -> np.ndarray:
    """Map rate adjustments by category and region to rate adjustments by row (event).

    `ratesbycatreg` must have `"mn"` and `"sd"` keys, each an
    (n_regions, n_cats) array, indexed by region and category
    (categories starting at -1, regions starting at 1).

    Returns an (n_events, 2) array, column 0 the mean adjustment and
    column 1 the sd adjustment, ready for `yltsurgery`.
    """
    input_checks(longylt, ["year", "cat", "region"], "ylt_rate_adjustments_catreg_2_row")

    cat = longylt["cat"].to_numpy()
    region = longylt["region"].to_numpy()
    mn = np.asarray(ratesbycatreg["mn"])
    sd = np.asarray(ratesbycatreg["sd"])

    cat_idx = cat + 1  # categories run from -1 upward, offset to a 0-based index
    reg_idx = region - 1  # regions are 1-indexed

    if (cat_idx < 0).any() or (cat_idx >= mn.shape[1]).any():
        bad = cat[(cat_idx < 0) | (cat_idx >= mn.shape[1])]
        raise ValueError(
            f"Some events have a cat value out of range for the given "
            f"ratesbycatreg arrays ({mn.shape[1]} categories): {bad}"
        )
    if (reg_idx < 0).any() or (reg_idx >= mn.shape[0]).any():
        bad = region[(reg_idx < 0) | (reg_idx >= mn.shape[0])]
        raise ValueError(
            f"Some events have a region value out of range for the given "
            f"ratesbycatreg arrays ({mn.shape[0]} regions): {bad}"
        )

    return np.column_stack([mn[reg_idx, cat_idx], sd[reg_idx, cat_idx]])


def make_ep_by_sorting(losses, rps) -> np.ndarray:
    """Estimate an EP (exceedance probability) curve by sorting losses.

    Assumes `losses` is one loss per year. For each return period in
    `rps`, picks out the loss at the empirical rank nearest that
    return period (`round(n_years / rp)`, minimum rank 1). A return
    period asking for more years of data than are available gives
    `NaN`, matching R's out-of-bounds vector indexing returning `NA`
    rather than raising.
    """
    losses = np.asarray(losses, dtype=float)
    rps = np.asarray(rps, dtype=float)
    nyears = len(losses)

    rpi = np.maximum(np.round(nyears / rps), 1).astype(int)

    slosses = np.sort(losses)[::-1]  # descending

    ep = np.full(len(rps), np.nan)
    in_range = rpi <= nyears
    ep[in_range] = np.round(slosses[rpi[in_range] - 1], 0)  # rpi is 1-indexed

    return ep


def make_2_ep_by_sorting(losses1, losses2, rps) -> np.ndarray:
    """Estimate EP curves for two sets of losses (e.g. before/after adjustment).

    Just calls `make_ep_by_sorting` twice and stacks the results.

    Returns a (2, len(rps)) array, row 0 for `losses1`, row 1 for `losses2`.
    """
    return np.vstack([make_ep_by_sorting(losses1, rps), make_ep_by_sorting(losses2, rps)])


def bootstrap_ep_uncertainty(
    losses, nbs: int, rps, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Estimate the uncertainty (as a %) of EP-curve losses via bootstrap resampling.

    Resamples `losses` with replacement `nbs` times, and for each
    return period in `rps`, returns the standard deviation across
    those resamples' losses at that return level, as a percentage of
    the base (non-resampled) EP curve's loss at that level.
    """
    losses = np.asarray(losses, dtype=float)
    rps = np.asarray(rps, dtype=float)
    nyears = len(losses)
    nrp = len(rps)

    if rng is None:
        rng = np.random.default_rng()

    rpi = np.maximum(np.round(nyears / rps), 1).astype(int)
    in_range = rpi <= nyears

    base_sorted = np.sort(losses)[::-1]
    baseaep = np.full(nrp, np.nan)
    baseaep[in_range] = base_sorted[rpi[in_range] - 1]

    # resample all nbs bootstrap samples at once, then sort each row descending
    resampled = rng.choice(losses, size=(nbs, nyears), replace=True)
    resampled_sorted = np.sort(resampled, axis=1)[:, ::-1]

    bsaep = np.full((nbs, nrp), np.nan)
    bsaep[:, in_range] = resampled_sorted[:, rpi[in_range] - 1]

    return np.round(100 * bsaep.std(axis=0, ddof=1) / baseaep, 1)


def ylt_diagnostics_loss_thresholds(
    longylt: pd.DataFrame,
    lossthresholds,
    maxnumber: int = 12,
    countequalto: bool = True,
) -> np.ndarray:
    """Count years by number of events exceeding each loss threshold.

    For each threshold, and for n=0..maxnumber, counts the number of
    years with (if `countequalto`) exactly n events at or above that
    threshold, or (if not) at least n such events. Event counts above
    `maxnumber` are capped at `maxnumber`. Years with no events at all
    aren't counted at all, not even in the n=0 bucket.

    Returns a (len(lossthresholds), maxnumber+1) array.
    """
    shortylt = ylt_long2short(longylt)
    input_checks(longylt, ["loss"], "ylt_loss_thresholds")

    lossthresholds = np.asarray(lossthresholds)
    nlossthresholds = len(lossthresholds)

    shortylt_years = shortylt["year"].to_numpy()
    has_events = shortylt["nevents_in_year"].to_numpy() > 0
    year_of_event = longylt["year"].to_numpy()
    loss = longylt["loss"].to_numpy()

    results = np.zeros((nlossthresholds, maxnumber + 1), dtype=int)

    for it, threshold in enumerate(lossthresholds):
        is_big = (loss >= threshold).astype(int)
        big_counts = pd.Series(is_big, index=year_of_event).groupby(level=0).sum()
        big_counts = big_counts.reindex(shortylt_years, fill_value=0)
        nbigevents = np.minimum(big_counts.to_numpy(), maxnumber)
        nbigevents = nbigevents[has_events]  # skip years with no events at all

        counts = np.bincount(nbigevents, minlength=maxnumber + 1)
        if not countequalto:
            counts = np.cumsum(counts[::-1])[::-1]

        results[it, :] = counts

    return results


def _pct_change(dmean: float, base: float) -> float:
    """`100 * dmean / base`, matching R's silent Inf/NaN on division by zero (Python floats raise instead)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return round(float(np.divide(100 * dmean, base)), 1)


def ylt_check_for_2_events_on_same_day(longylt: pd.DataFrame) -> None:
    """Check a longylt for two events landing on the same day within the same year.

    Raises a ValueError identifying the year and days if found.
    """
    input_checks(longylt, ["day"], "ylt_check_for_2_events_on_same_day")

    counts = longylt.groupby(["year", "day"]).size()
    dupes = counts[counts > 1]
    if not dupes.empty:
        bad_year, _ = dupes.index[0]
        days_that_year = longylt.loc[longylt["year"] == bad_year, "day"].to_numpy()
        raise ValueError(
            f"There are 2 events on the same day in year {bad_year}: "
            f"days in this year={days_that_year}"
        )

    print("...check complete")


def ylt_check_for_same_events_in_one_year(longylt: pd.DataFrame) -> None:
    """Check a longylt for the same event (evid) occurring twice in one year.

    Raises a ValueError identifying the year and event ids if found.
    """
    input_checks(longylt, ["evid"], "ylt_check_for_same_events_in_one_year")

    counts = longylt.groupby(["year", "evid"]).size()
    dupes = counts[counts > 1]
    if not dupes.empty:
        bad_year, _ = dupes.index[0]
        evids_that_year = longylt.loc[longylt["year"] == bad_year, "evid"].to_numpy()
        raise ValueError(
            f"There are 2 events the same in year {bad_year}: ylt={evids_that_year}"
        )

    print("...check complete")


def ylt_diagnostics_nchanges(
    longylt1: pd.DataFrame,
    longylt2: pd.DataFrame,
    nyearsinylt: int = 0,
    maxchange: int = 5,
) -> None:
    """Compare two longylts and print how many years changed between them.

    `longylt2` must have an `origin` column (e.g. produced by
    `yltsurgery`/`yltsurgery_groups`), used to detect years whose
    event *composition* changed even when the event *count* per year
    didn't.
    """
    shortylt1 = ylt_long2short(longylt1, nyearsinylt)
    shortylt2 = ylt_long2short(longylt2, nyearsinylt)

    nyears1 = len(shortylt1)
    nyears2 = len(shortylt2)
    if nyears1 != nyears2:
        raise ValueError(
            "ylt_diagnostics_nchanges: the two longylts have different lengths."
        )

    print(f"ylt length = {nyears1}")

    n1 = shortylt1["nevents_in_year"].to_numpy()
    n2 = shortylt2["nevents_in_year"].to_numpy()
    diff = n2 - n1

    count_same = int((diff == 0).sum())
    count_fewer = int((diff < 0).sum())
    count_more = int((diff > 0).sum())

    js = np.arange(1, maxchange + 1)
    count_fewerj = (diff[:, None] == -js[None, :]).sum(axis=0)
    count_morej = (diff[:, None] == js[None, :]).sum(axis=0)

    fewermorej = pd.DataFrame({
        "n": js,
        "nyears with n fewer": count_fewerj,
        "nyears with n more": count_morej,
    })

    print(f"test 1: number of years with the same number of events = {count_same}")
    print(f"test 2: number of years with fewer events = {count_fewer}")
    print(f"test 3: number of years with more events = {count_more}")

    # years with exactly the same events, not just the same count: any
    # "added" event in a year means the composition changed even if
    # something else was also removed to keep the count net-equal
    added_by_year = (longylt2["origin"] == "added").groupby(longylt2["year"]).any()
    added_by_year = added_by_year.reindex(shortylt2["year"], fill_value=False).to_numpy()
    count_same_events = int(((n1 == n2) & ~added_by_year).sum())

    print(f"test 4: number of years with exactly the same events = {count_same_events}")
    print("test 5: number of years with n fewer or more events...")
    print(fewermorej.to_string(index=False))


def writeNresults2csv(
    nyearsinylt,
    mincat,
    maxcat,
    nrp,
    nylt,
    maxnumberevents,
    bsaepsd,
    bsoepsd,
    aal,
    pcaal,
    aalbc,
    pcaalbc,
    aae,
    pcaae,
    aaebc,
    pcaaebc,
    nbc,
    probs,
    rps,
    aep,
    daep,
    oep,
    doep,
    lossthresholds,
    thresholdcounts,
    justone: bool = False,
    iylt: int = 0,
    file=None,
) -> None:
    """Write summary statistics from N adjusted YLTs to a CSV-formatted report.

    Covers AAE/AAL by category, AEP/OEP curves, and loss-threshold
    event counts, either for a single run (`justone=True`, using the
    0-indexed run `iylt`) or averaged across all `nylt` runs with
    per-run breakdowns and standard deviations. Array parameters
    (`aalbc`, `aaebc`, `nbc`, `aep`, `oep`, `thresholdcounts`) have
    their first axis indexing the original (0) vs. adjusted (1) YLT.

    `aal`, `pcaal`, `aae`, `pcaae` are accepted for signature parity
    with the R original but unused there too. Note: R's original has
    both branches of its AEP/OEP loop set `bsepsd=bsaepsd`, a
    copy-paste bug confirmed by Steve, so the OEP report's "SE" column
    shows AEP's bootstrap uncertainty rather than OEP's; fixed here to
    use `bsoepsd` for the OEP branch.
    """
    if file is None:
        file = sys.stdout

    ncat = 1 + maxcat - mincat
    ncatp1 = ncat + 1
    rownames = [f"cat{mincat + i}" for i in range(ncat)] + ["All cat"]
    run_cols = [f"#{iy + 1} (%)" for iy in range(nylt)]

    def emit(*fields) -> None:
        print(",".join(str(f) for f in fields), file=file)

    # --- 1: AAE by cat ---
    print(file=file)
    print("AAE by cat", file=file)
    header = [",ylt1#,ylt2#,ylt1,ylt2,change,change %"] if justone else [",mean1#,mean2#,mean1,mean2,dmean,dmean %,sd %"]
    emit(*header, *(run_cols if not justone else []))

    for i in range(ncatp1):
        if justone:
            dmeanaae = round(float(aaebc[1, iylt, i] - aaebc[0, iylt, i]), 2)
            emit(
                rownames[i], nbc[0, iylt, i], nbc[1, iylt, i],
                round(float(aaebc[0, iylt, i]), 2), round(float(aaebc[1, iylt, i]), 2),
                dmeanaae, round(float(pcaaebc[iylt, i]), 1),
            )
        else:
            emit(
                rownames[i], np.mean(nbc[0, :, i]), np.mean(nbc[1, :, i]),
                round(float(np.mean(aaebc[0, :, i])), 2), round(float(np.mean(aaebc[1, :, i])), 2),
                round(float(np.mean(aaebc[1, :, i]) - np.mean(aaebc[0, :, i])), 2),
                round(float(np.mean(pcaaebc[:, i])), 1), round(float(np.std(pcaaebc[:, i], ddof=1)), 1),
                *pcaaebc[:, i],
            )

    # --- 2: AAL by cat ---
    print(file=file)
    print("AAL by cat", file=file)
    header = [",ylt1,ylt2,change,change %"] if justone else [",mean1,mean2,dmean,dmean %,sd %"]
    emit(*header, *(run_cols if not justone else []))

    for i in range(ncatp1):
        if justone:
            dmeanaal = round(float(aalbc[1, iylt, i] - aalbc[0, iylt, i]), 2)
            emit(
                rownames[i], round(float(aalbc[0, iylt, i]), 2), round(float(aalbc[1, iylt, i]), 2),
                dmeanaal, round(float(pcaalbc[iylt, i]), 1),
            )
        else:
            emit(
                rownames[i],
                round(float(np.mean(aalbc[0, :, i])), 2), round(float(np.mean(aalbc[1, :, i])), 2),
                round(float(np.mean(aalbc[1, :, i]) - np.mean(aalbc[0, :, i])), 2),
                round(float(np.mean(pcaalbc[:, i])), 1), round(float(np.std(pcaalbc[:, i], ddof=1)), 1),
                *pcaalbc[:, i],
            )

    # --- 3: AEPs and OEPs ---
    for kk in range(2):
        print(file=file)
        if kk == 0:
            print("AEPs", file=file)
            ep, dep = aep, daep
        else:
            print("OEPs", file=file)
            ep, dep = oep, doep
        bsepsd = bsaepsd if kk == 0 else bsoepsd

        header = ["P,RP,ylt1,ylt2,change,change %"] if justone else ["P,RP,mean1,mean2,dmean,dmean %,sd %,SE"]
        emit(*header, *(run_cols if not justone else []))

        for i in range(nrp):
            if justone:
                dmeanep = round(float(ep[1, iylt, i] - ep[0, iylt, i]), 2)
                emit(
                    probs[i], rps[i], round(float(ep[0, iylt, i]), 2), round(float(ep[1, iylt, i]), 2),
                    dmeanep, round(float(dep[iylt, i]), 1),
                )
            else:
                emit(
                    probs[i], rps[i],
                    round(float(np.mean(ep[0, :, i])), 2), round(float(np.mean(ep[1, :, i])), 2),
                    round(float(np.mean(ep[1, :, i]) - np.mean(ep[0, :, i])), 2),
                    round(float(np.mean(dep[:, i])), 1), round(float(np.std(dep[:, i], ddof=1)), 1),
                    bsepsd[i], *dep[:, i],
                )

    # --- 4: loss threshold results ---
    for it, threshold in enumerate(lossthresholds):
        print(file=file)
        print(f"Loss threshold,{threshold}", file=file)

        # absolute event counts
        emit("events per year,mean1,mean2,dmean,dmean %", *(run_cols if not justone else []))
        for ie in range(maxnumberevents + 1):
            if justone:
                mean1 = round(float(thresholdcounts[0, iylt, it, ie]), 1)
                mean2 = round(float(thresholdcounts[1, iylt, it, ie]), 1)
            else:
                mean1 = round(float(np.mean(thresholdcounts[0, :, it, ie])), 1)
                mean2 = round(float(np.mean(thresholdcounts[1, :, it, ie])), 1)
            dmean = round(mean2 - mean1, 1)
            emit(ie, mean1, mean2, dmean, _pct_change(dmean, mean1),
                 *(thresholdcounts[1, :, it, ie] if not justone else []))

        # per-year (relative) event counts
        emit("events per year,mean1,mean2,dmean,dmean %", *(run_cols if not justone else []))
        thresholdcountspy = thresholdcounts / nyearsinylt
        for ie in range(maxnumberevents + 1):
            if justone:
                mean1 = float(thresholdcountspy[0, iylt, it, ie])
                mean2 = float(thresholdcountspy[1, iylt, it, ie])
            else:
                mean1 = float(np.mean(thresholdcountspy[0, :, it, ie]))
                mean2 = float(np.mean(thresholdcountspy[1, :, it, ie]))
            dmean = mean2 - mean1
            emit(
                ie, round(mean1, 2), round(mean2, 2), round(dmean, 2), _pct_change(dmean, mean1),
                *(np.round(thresholdcountspy[1, :, it, ie], 2) if not justone else []),
            )
