import numpy as np
import pandas as pd

from catmodeling.checks import input_checks
from catmodeling.diagnostics import ylt_diagnostics_aaeaal_change_printf, ylt_diagnostics_aaeaal_printf
from catmodeling.ylt import ylt_long2short

_EARTH_RADIUS_KM = 6378.137  # WGS84 equatorial radius, matches geosphere::distHaversine's default


def _haversine_km(lon1, lat1, lon2, lat2):
    """Great-circle distance in km between two lon/lat points (or arrays of points)."""
    lon1, lat1, lon2, lat2 = (np.radians(np.asarray(x, dtype=float)) for x in (lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return _EARTH_RADIUS_KM * 2 * np.arcsin(np.sqrt(a))


def hours_clause_apply_part2(
    hcdays: float,
    hckm: float,
    byregion: bool,
    temploss: np.ndarray,
    thisyearday: np.ndarray,
    thisyearlon: np.ndarray,
    thisyearlat: np.ndarray,
    thisyearregion,
    k: int,
) -> dict:
    """Merge every later event within the hours-clause window onto event `k`.

    `temploss` and the `thisyear*` arrays all describe one year's
    events, in original order. `k` is 0-indexed, the "anchor" event;
    only events *after* k are considered, matching how `hours_clause`
    calls this (it tries every possible anchor, then reapplies with
    whichever gave the largest merged loss).

    An event is captured if it's within `hcdays` days of the anchor
    AND either in the same `region` (if `byregion=True`) or within
    `hckm` km (Haversine distance) of it.

    Returns a dict with `temploss` (losses after the merge — captured
    events become 0, the anchor's loss grows by their sum) and
    `hccounter` (0 for events not involved, the number of events
    merged into the anchor for the anchor itself, -1 for a captured
    event).
    """
    temploss = np.asarray(temploss, dtype=float).copy()
    n = len(temploss)
    hccounter = np.zeros(n)

    idx = np.arange(k + 1, n)
    if len(idx) == 0:
        return {"temploss": temploss, "hccounter": hccounter}

    thisyearday = np.asarray(thisyearday)
    daydiff = np.abs(thisyearday[idx] - thisyearday[k])

    if byregion:
        thisyearregion = np.asarray(thisyearregion)
        close = thisyearregion[idx] == thisyearregion[k]
    else:
        thisyearlon = np.asarray(thisyearlon, dtype=float)
        thisyearlat = np.asarray(thisyearlat, dtype=float)
        kmdiff = _haversine_km(thisyearlon[idx], thisyearlat[idx], thisyearlon[k], thisyearlat[k])
        close = kmdiff <= hckm

    captured = idx[(daydiff <= hcdays) & close]

    temploss[k] += temploss[captured].sum()
    hccounter[k] += len(captured)
    temploss[captured] = 0
    hccounter[captured] = -1

    return {"temploss": temploss, "hccounter": hccounter}


def hours_clause(
    longylt1: pd.DataFrame,
    hcdays: float,
    hckm: float,
    byregion: bool = False,
    rust: bool = False,
    rrrr: bool = True,
    verbose: bool = False,
) -> pd.DataFrame:
    """Merge event losses that are close in both time and space (an hours clause).

    Since we don't have footprints, only one day and one lat/lon per
    event, "close" means within `hcdays` days AND (within `hckm`
    kilometers, or in the same `region` if `byregion=True`). At most
    one merge is applied per year, chosen by trying every possible
    anchor event and keeping whichever gives the largest resulting
    event loss (the biggest possible claim for the cedant).

    `rust`/`rrrr` are kept for parity with the R version but aren't
    meaningful choices: catmodeling's Rust implementation was already
    removed before CRAN 0.0.2, so `rust=True` and `rrrr=False` both
    raise rather than silently doing nothing, same as they'd fail in
    current R.

    Returns a longylt with `year`, `day`, `evid`, `lon`, `lat`, `loss`,
    and `hccounter` columns. `hccounter` is 1 for an event untouched by
    any merge, 1+n for an anchor that absorbed n other events, and 0
    for an event whose loss was moved onto another (its own `loss` is
    then 0).
    """
    if rust:
        raise NotImplementedError(
            "Rust support was already removed from catmodeling before CRAN 0.0.2; "
            "call with rust=False."
        )
    if not rrrr:
        raise NotImplementedError(
            "rrrr=False has no working implementation in R either (the alternative was the "
            "now-removed Rust code); call with rrrr=True."
        )

    if verbose:
        print(" inside hours clause")

    input_checks(longylt1, ["year", "day", "evid", "lat", "lon", "loss"], "hours_clause")
    if byregion:
        input_checks(longylt1, ["region"], "hours_clause")
    regionflag = "region" in longylt1.columns

    shortylt1 = ylt_long2short(longylt1)
    nevents_in_ylt1 = len(longylt1)
    nyears_in_ylt1 = len(shortylt1)
    if verbose:
        print(f"nevents_in_ylt1={nevents_in_ylt1}")
        print(f"nyears_in_ylt1={nyears_in_ylt1}")

    year = longylt1["year"].to_numpy()
    day = longylt1["day"].to_numpy()
    evid = longylt1["evid"].to_numpy()
    lat = longylt1["lat"].to_numpy()
    lon = longylt1["lon"].to_numpy()
    loss = longylt1["loss"].to_numpy(dtype=float)
    region = longylt1["region"].to_numpy() if regionflag else None

    loss2 = loss.copy()
    hccounter2 = np.ones(nevents_in_ylt1)

    start_row = shortylt1["longylt_start_row"].to_numpy()
    nevents_in_year = shortylt1["nevents_in_year"].to_numpy()

    if verbose:
        print(" -simulating...")
    for j in range(nyears_in_ylt1):
        n = int(nevents_in_year[j])
        if n <= 1:  # no hours clause possible with 0 or 1 events
            continue

        s = int(start_row[j])
        e = s + n

        thisyearloss = loss[s:e]
        thisyearday = day[s:e]
        thisyearlon = lon[s:e]
        thisyearlat = lat[s:e]
        thisyearregion = region[s:e] if regionflag else None

        # try every possible anchor, keep whichever produces the largest merged loss
        maxloss = np.empty(n - 1)
        for k in range(n - 1):
            out = hours_clause_apply_part2(
                hcdays, hckm, byregion, thisyearloss, thisyearday, thisyearlon, thisyearlat, thisyearregion, k
            )
            maxloss[k] = out["temploss"].max()
        maxk = int(np.argmax(maxloss))

        out = hours_clause_apply_part2(
            hcdays, hckm, byregion, thisyearloss, thisyearday, thisyearlon, thisyearlat, thisyearregion, maxk
        )
        loss2[s:e] = out["temploss"]
        hccounter2[s:e] += out["hccounter"]

    return pd.DataFrame({
        "year": year,
        "day": day,
        "evid": evid,
        "lon": lon,
        "lat": lat,
        "loss": loss2,
        "hccounter": hccounter2,
    })


def hours_clause_write_settings(
    ipfilename: str, settingsfilename: str, opfilename: str, time: float, distance: float
) -> None:
    """Write hours-clause analysis settings to a csv file, for record keeping."""
    rows = [
        "Your selections:",
        f"IPfilename=, {ipfilename}",
        f"OPfilename=, {opfilename}",
        f"Time=, {time}",
        f"Distance=, {distance}",
    ]
    with open(settingsfilename, "w") as f:
        for row in rows:
            f.write(row + "\n")


def hours_clause_wrapper_ylt(
    ipfilename: str,
    settingsfilename: str,
    opfilename: str,
    nyearsinylt: int,
    hcdays: float,
    hckm: float,
    byregion: bool,
    rust: bool = False,
    rrrr: bool = True,
    test: bool = False,
    verbose: bool = False,
) -> dict:
    """Read a longylt csv, apply an hours clause, write and return the adjusted longylt.

    A thin wrapper around `hours_clause`: writes a settings file, reads
    `ipfilename` into a longylt, applies the hours clause, optionally
    prints AAE/AAL diagnostics before/after, writes the result to
    `opfilename`, and returns both longylts.

    `test` is kept for parity with the R source but does nothing there
    either. `rust`/`rrrr` are passed straight through to `hours_clause`,
    see its docstring.
    """
    if verbose:
        print("1: write out the settings to a csv file")
    hours_clause_write_settings(ipfilename, settingsfilename, opfilename, hcdays, hckm)

    if verbose:
        print("2: read the input longylt")
    longylt1 = pd.read_csv(ipfilename)

    if verbose:
        print("3: input checks and initialisations")
    input_checks(longylt1, ["year", "day", "evid", "lat", "lon", "loss"], "hours_clause_wrapper_ylt")

    if verbose:
        print("4: aae and aal for the input ylt:")
        ylt_diagnostics_aaeaal_printf(longylt1, nyearsinylt)

    if verbose:
        print("5: make the adjusted ylt")
    longylt2 = hours_clause(longylt1, hcdays, hckm, byregion, rust=rust, rrrr=rrrr, verbose=False)

    if verbose:
        print("6: aae and aal for the adjusted ylt:")
        ylt_diagnostics_aaeaal_printf(longylt2, nyearsinylt)

    if verbose:
        print("7: aae and aal changes:")
        ylt_diagnostics_aaeaal_change_printf(longylt1, longylt2, nyearsinylt)

    if verbose:
        print("8: write out the new longylt")
    longylt2.to_csv(opfilename, index=False)

    if verbose:
        print("9: and return")
    return {"longylt1": longylt1, "longylt2": longylt2}


def compare_distance_routines(longylt: pd.DataFrame) -> None:
    """Check every event's distance from the first event against a reference value of 0.

    A leftover from when catmodeling had a Rust implementation of the
    hours-clause distance calculation alongside the R one: this
    compared the two implementations' results directly. Rust support
    was already removed before CRAN 0.0.2, so the "Rust" side is now
    just a hardcoded 0 — this will report a difference for essentially
    every event, since it's really just printing each distance from
    the first event, not comparing two implementations against each
    other. Kept only for parity with the R version; not useful for
    anything.
    """
    print("comparing the distance routines...")
    input_checks(longylt, ["year", "lon", "lat"], "compare_distance_routines")

    lon1 = longylt["lon"].iloc[0]
    lat1 = longylt["lat"].iloc[0]
    n = 0
    print(f"len={len(longylt)}")
    for i, row in longylt.iterrows():
        rdiff = _haversine_km(lon1, lat1, row["lon"], row["lat"])
        rustdiff = 0
        diff = abs(rdiff - rustdiff)
        if diff > 0:
            print(f"i,diff={i},{diff}")
            n += 1
    print("comparison complete")
    print(f"number of differences={n}")
