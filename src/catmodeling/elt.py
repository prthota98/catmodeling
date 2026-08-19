import numpy as np
import pandas as pd

from catmodeling.checks import input_checks


def elt_collapse_regions(
    elt1: pd.DataFrame,
    columns2copy: list[str] | None = None,
    combine: bool = True,
    verbose: bool = True,
) -> pd.DataFrame:
    """Collapse an ELT with multiple occurrences of each event (e.g. one per region) into one row per event.

    Assumes `elt1` has an `evid` column identifying the same physical
    event across its multiple occurrences. Combines recognized columns
    intelligently if `combine=True`: `mloss`/`expo` are summed,
    `sloss` is combined assuming independence (sqrt of sum of
    squares), `mrate` is copied from the first occurrence, and if an
    `lfreg` column is present, the output gets an `nregions` column
    counting how many occurrences were combined. `columns2copy` lists
    any other columns to copy from the first occurrence.

    If `combine=False`, recognized/copied columns are all just taken
    from the first occurrence (no summing), but `nregions` still
    reflects the true occurrence count.
    """
    input_checks(elt1, ["evid"], "elt_collapse_regions")
    columns2copy = columns2copy or []

    mrateflag = "mrate" in elt1.columns
    expoflag = "expo" in elt1.columns
    mlossflag = "mloss" in elt1.columns
    slossflag = "sloss" in elt1.columns
    lfregflag = "lfreg" in elt1.columns

    nevents1 = len(elt1)
    nevents2 = elt1["evid"].nunique()
    if verbose:
        print(f"nevents1={nevents1}")
        print(f"nevents2={nevents2}")

    grouped = elt1.groupby("evid", sort=False)
    nregions = grouped.size()

    out = pd.DataFrame({"evid": nregions.index})

    if mrateflag:
        out["mrate"] = grouped["mrate"].first().to_numpy()
    if mlossflag:
        out["mloss"] = (grouped["mloss"].sum() if combine else grouped["mloss"].first()).to_numpy()
    if expoflag:
        out["expo"] = (grouped["expo"].sum() if combine else grouped["expo"].first()).to_numpy()
    if slossflag:
        if combine:
            sumsq = (elt1["sloss"] ** 2).groupby(elt1["evid"], sort=False).sum()
            out["sloss"] = np.sqrt(sumsq.reindex(nregions.index)).to_numpy()
        else:
            out["sloss"] = grouped["sloss"].first().to_numpy()
    if lfregflag:
        out["nregions"] = nregions.to_numpy()

    for col in columns2copy:
        out[col] = grouped[col].first().to_numpy()

    return out
