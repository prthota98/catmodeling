import pandas as pd

from catmodeling.checks import input_checks


def ylt_long2short(
    longylt: pd.DataFrame,
    nyearsinylt: int = 0,
    zeroeventyearsincluded: bool = True,
    verbose: bool = False,
) -> pd.DataFrame:
    """Roll up a long-format YLT into a short-format, per-year YLT.

    `longylt` must have one row per event, with `year` (ascending) and
    `loss` columns.

    If `zeroeventyearsincluded` is True (the default), every year from 1
    to the last year is included in the output, even years with no
    events (zero counts/losses, missing `longylt_start_row`). This is
    the recommended mode.

    If False, only years with at least one event are returned, and
    `year` holds the actual year values (which can skip numbers).
    `nyearsinylt` padding does not apply in this mode.

    `nyearsinylt`, if given, pads the `zeroeventyearsincluded=True`
    output up to that many years even if the last years have no events
    in `longylt` at all.
    """
    input_checks(longylt, ["year", "loss"], "ylt_long2short")

    nevents = len(longylt)
    nyearsdata = int(longylt["year"].iloc[-1])

    if nyearsinylt > 0:
        if nyearsinylt < nyearsdata:
            raise ValueError(
                f"nyearsinylt ({nyearsinylt}) is less than the max year "
                f"in longylt ({nyearsdata})."
            )
        nyears = nyearsinylt
    else:
        nyears = nyearsdata

    if verbose:
        print(f"nevents={nevents}")
        print(f"nyearsdata={nyearsdata}")
        print(f"nyearsinylt={nyearsinylt}")
        print(f"nyears={nyears}")

    if not longylt["year"].is_monotonic_increasing:
        raise ValueError("The years in longylt are not in order.")

    # per-year totals, for the years that actually have at least one event
    per_year = longylt.groupby("year")["loss"].agg(
        nevents_in_year="count",
        loss_in_year="sum",
        max_loss_in_year="max",
    )

    if zeroeventyearsincluded:
        # bring in every year from 1..nyears, filling years with no events as 0
        all_years = pd.RangeIndex(1, nyears + 1, name="year")
        per_year = per_year.reindex(all_years, fill_value=0)

        # 0-indexed row in longylt where each year's events start;
        # missing (pd.NA) for years with no events
        start_row = (per_year["nevents_in_year"].cumsum() - per_year["nevents_in_year"]).astype("Int64")
        start_row[per_year["nevents_in_year"] == 0] = pd.NA
        year_col = all_years

    else:
        # only years that actually have events; no NAs possible, since
        # every remaining row has nevents_in_year >= 1 by construction
        start_row = per_year["nevents_in_year"].cumsum() - per_year["nevents_in_year"]
        year_col = per_year.index

    return pd.DataFrame({
        "year": year_col,
        "longylt_start_row": start_row.values,
        "nevents_in_year": per_year["nevents_in_year"].values,
        "loss_in_year": per_year["loss_in_year"].values,
        "max_loss_in_year": per_year["max_loss_in_year"].values,
    })
