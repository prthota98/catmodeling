import numpy as np
import pandas as pd
from shapely import vectorized
from shapely.geometry import Polygon

from catmodeling.checks import input_checks

# lon/lat polygon boundaries for 19 global regions, from Jewson (2023)
_REGION_COORDS = {
    1: ([-85, -99, -99, -83, -83, -82, -82, -81, -81, -81, -86, -86, -81, -81, -82, -85, -85],
        [13, 19, 32, 32, 30.5, 30.5, 27, 27, 24.3, 24.3, 24.3, 16, 16, 8.5, 8.5, 11, 13]),
    2: ([-86, -86, -63.5, -63.5, -75, -75, -77.6, -77.6, -79.1, -81, -81, -86],
        [16, 24.3, 24.3, 0, 0, 7.5, 7.5, 8.5, 9.4, 8.5, 16, 16]),
    3: ([-63.5, -63.5, 0, 0, -63.5],
        [0, 24.3, 24.3, 0, 0]),
    4: ([-81, -81, -82, -82, -83, -83, -83, 0, 0, -81],
        [24.3, 27, 27, 30.5, 30.5, 50, 50, 50, 24.3, 24.3]),
    5: ([108, 108, 113.7, 113.7, 108],
        [18, 24, 24, 18, 18]),
    6: ([113.7, 113.7, 123, 123, 117, 117, 113.7, 113.7],
        [22, 50, 50, 27, 22, 21, 21, 22]),
    7: ([123, 123, 126, 133, 133, 180, 180, 123],
        [21, 32, 32, 37, 50, 50, 21, 21]),
    8: ([113.7, 113.7, 180, 180, 113.7],
        [0, 21, 21, 0, 0]),
    9: ([123, 123, 133, 133, 126, 123],
        [32, 50, 50, 37, 32, 32]),
    10: ([117, 117, 123, 123, 117],
         [21, 22, 27, 21, 21]),
    11: ([103.5, 103.5, 99, 99, 108, 108, 113.7, 113.7, 103.5],
         [0, 2, 9, 22, 22, 18, 18, 0, 0]),
    12: ([-180, -180, -104, -104, -108.1, -108.1, -180],
         [0, 50, 50, 22, 22, 0, 0]),
    13: ([-108, -108, -103, -99, -85, -85, -82, -81, -79.1, -77.6, -77.6, -75, -75, -108],
         [0, 22, 22, 19, 13, 11, 8.5, 8.5, 9.4, 8.5, 7.5, 7.5, 0, 0]),
    14: ([40, 40, 77.5, 77.5, 40],
         [0, 28, 28, 0, 0]),
    15: ([77.5, 77.5, 99, 99, 103.5, 103.5, 77.5],
         [0, 28, 28, 9, 2, 0, 0]),
    16: ([20, 20, 77.5, 77.5, 20],
         [-50, 0, 0, -50, -50]),
    17: ([77.5, 77.5, 135, 135, 77.5],
         [-50, 0, 0, -50, -50]),
    18: ([135, 135, 300, 300, 135],
         [-50, 0, 0, -50, -50]),
    19: ([-98, -98, -67, -67, -79, -79, -90, -90, -97],
         [26, 45, 45, 30, 30, 24.3, 24.3, 26, 26]),
    20: ([77.5, 77.5, 99, 99, 103.5, 103.5, 77.5],  # same boundary as region 15
         [0, 28, 28, 9, 2, 0, 0]),
}

_REGION_POLYGONS = {
    iregion: Polygon(zip(regx, regy)) for iregion, (regx, regy) in _REGION_COORDS.items()
}


def defineregion(iregion: int) -> dict:
    """Return the lon/lat polygon boundary for one of the global regions.

    Regions are from Jewson (2023), used to classify cat model events
    by geographic location.
    """
    if iregion not in _REGION_COORDS:
        raise ValueError(f"Unknown region: {iregion}")
    regx, regy = _REGION_COORDS[iregion]
    return {"regx": regx, "regy": regy}


def ylt_add_region_2_longylt(longylt: pd.DataFrame) -> pd.DataFrame:
    """Add a `region` column to a longylt, derived from landfall lon/lat.

    Requires `lflon` and `lflat` columns. Regions 1-18 are checked in
    order (first match wins, boundary points count as inside); any
    event landing in none of them raises an error.
    """
    input_checks(longylt, ["year", "lflon", "lflat"], "ylt_add_region_2_longylt")

    lon = longylt["lflon"].to_numpy()
    lat = longylt["lflat"].to_numpy()
    region = np.zeros(len(longylt), dtype=int)

    for iregion in range(1, 19):
        polygon = _REGION_POLYGONS[iregion]
        inside = vectorized.contains(polygon, lon, lat) | vectorized.touches(polygon, lon, lat)
        unassigned = region == 0
        region[unassigned & inside] = iregion

    if (region == 0).any():
        bad = np.flatnonzero(region == 0)
        raise ValueError(
            f"{len(bad)} event(s) did not fall into any region, e.g. row {bad[0]} "
            f"at lon={lon[bad[0]]}, lat={lat[bad[0]]}."
        )

    longylt2 = longylt.copy()
    longylt2["region"] = region
    return longylt2
