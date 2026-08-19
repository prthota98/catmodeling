import numpy as np
import pandas as pd

from catmodeling.checks import input_checks

_BREAKPOINTS = {
    "knots": [33.5, 63.5, 82.5, 95.5, 112.5, 136.5],
    "mph": [38.5, 73.5, 95.5, 110.5, 129.5, 156.5],
}


def ws2catf(ws, units: str):
    """Convert windspeed into a generalized Saffir-Simpson category.

    Returns a category from -1 to 5 (-1 is tropical depression, 0 is
    tropical storm), based on breakpoints from the Saffir-Simpson scale
    (Wikipedia), with the gaps between adjacent categories closed by
    splitting the difference.

    `ws` can be a scalar or array-like (e.g. a DataFrame column).
    `units` must be `"knots"` or `"mph"`.
    """
    if units not in _BREAKPOINTS:
        raise ValueError(f"Units not recognized: {units!r}. Must be 'knots' or 'mph'.")

    b00, b01, b12, b23, b34, b45 = _BREAKPOINTS[units]
    bins = [-np.inf, b00, b01, b12, b23, b34, b45, np.inf]
    labels = [-1, 0, 1, 2, 3, 4, 5]

    cats = pd.cut(np.atleast_1d(ws), bins=bins, labels=labels).to_numpy().astype(int)

    if np.isscalar(ws):
        return int(cats[0])
    return cats


def ylt_add_cat_2_longylt(longylt: pd.DataFrame, units: str) -> pd.DataFrame:
    """Add a `cat` column to a longylt, derived from windspeed.

    Requires a `wspd` column. `cat` runs from -1 to 5, see `ws2catf`
    for the exact boundaries used.
    """
    input_checks(longylt, ["year", "wspd"], "ylt_add_cat_2_longylt")

    longylt2 = longylt.copy()
    longylt2["cat"] = ws2catf(longylt["wspd"].to_numpy(), units)
    return longylt2


def elt_add_nahu_cat(elt: pd.DataFrame, units: str) -> pd.DataFrame:
    """Add a `cat` column to an ELT, derived from windspeed.

    Requires a `wspd` column. `cat` runs from -1 to 5, see `ws2catf`
    for the exact boundaries used.
    """
    input_checks(elt, ["wspd"], "elt_add_nahu_cat")

    elt2 = elt.copy()
    elt2["cat"] = ws2catf(elt["wspd"].to_numpy(), units)
    return elt2
