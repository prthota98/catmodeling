import numpy as np
import pandas as pd

from catmodeling.checks import input_checks
from catmodeling.ylt import ylt_long2short


def catxl(
    longylt: pd.DataFrame,
    limit: np.ndarray,
    deductible: np.ndarray,
    nrst: np.ndarray,
    premium: float,
    rst_premium_pc: np.ndarray,
) -> dict:
    """Apply CatXL (catastrophe excess-of-loss reinsurance) layers to a YLT.

    Follows the reinstatement-premium mechanics described at
    https://www.linkedin.com/pulse/reinstatement-premiums-excess-loss-reinsurance-iranya-joseph/.

    `longylt` must be in `yltsim` format (one row per event, `year`
    running 1..nyears with no gaps). `limit`, `deductible`, `nrst`, and
    `rst_premium_pc` are one value per layer. `premium` is the overall
    premium (can be 0).

    Within each year, each layer's remaining limit and remaining
    reinstatement cover evolve event by event as claims consume and
    reinstatements replenish them, then reset at the start of the next
    year. `premium` and `rst_premium_pc` don't affect the loss
    numbers, only `rst_premium`/`AA_rst_premium`/`AA_total_premium`.

    Returns a dict with `summary` (average annual loss and premium per
    layer), `shortrecord` (per year per layer), and `longrecord` (per
    event/claim per layer).
    """
    input_checks(longylt, ["year", "mloss", "evid"], "catxl")

    limit = np.asarray(limit, dtype=float)
    deductible = np.asarray(deductible, dtype=float)
    nrst = np.asarray(nrst, dtype=float)
    rst_premium_pc = np.asarray(rst_premium_pc, dtype=float)

    nlayers = len(limit)
    if nlayers < 1:
        raise ValueError("no layers defined.")
    if len(deductible) != nlayers:
        raise ValueError("number of limits and deductibles doesn't match.")
    if len(rst_premium_pc) != nlayers:
        raise ValueError("number of limits and reinstatement premiums doesn't match.")

    shortylt = ylt_long2short(longylt)
    nyears = len(shortylt)
    rst_cover0 = nrst * limit  # summed over all reinstatements, per layer

    mloss = longylt["mloss"].to_numpy()
    evid = longylt["evid"].to_numpy()
    start_row = shortylt["longylt_start_row"].to_numpy()
    nevents_in_year = shortylt["nevents_in_year"].to_numpy()
    years = shortylt["year"].to_numpy()

    layerid_col = np.arange(1, nlayers + 1)

    longrows = []
    for iy in range(nyears):
        n = nevents_in_year[iy]
        if n == 0:
            continue
        s = int(start_row[iy])
        claims = mloss[s : s + n]
        eids = evid[s : s + n]

        for il in range(nlayers):
            limit1 = limit[il]
            rst_cover1 = rst_cover0[il]

            for claim, ev in zip(claims, eids):
                limit_b4 = limit1
                rst_cover_b4 = rst_cover1

                loss2layer = min(max(claim - deductible[il], 0.0), limit1)
                rst = min(loss2layer, rst_cover1)
                rst_premium = (rst / limit[il]) * (rst_premium_pc[il] / 100) * premium

                limit1 = limit1 - loss2layer + rst
                rst_cover1 = rst_cover1 - rst

                longrows.append((
                    years[iy], il + 1, limit[il], deductible[il], rst_cover0[il],
                    ev, limit_b4, rst_cover_b4, claim, loss2layer,
                    rst, rst_premium, limit1, rst_cover1,
                ))

    longrecord = pd.DataFrame(longrows, columns=[
        "yrid", "layerid", "limit", "deductible", "rst_cover",
        "eid", "limit_b4", "rst_cover_b4", "claim", "loss2layer",
        "rst", "rst_premium", "limit_after", "rst_cover_after",
    ])

    # one row per (year, layer), including years/layers with no events
    shortrecord = pd.DataFrame({
        "yrid": np.repeat(years, nlayers),
        "layerid": np.tile(layerid_col, nyears),
        "limit": np.tile(limit, nyears),
        "deductible": np.tile(deductible, nyears),
        "rst_cover": np.tile(rst_cover0, nyears),
    })
    annual = longrecord.groupby(["yrid", "layerid"], as_index=False)[["loss2layer", "rst_premium"]].sum()
    annual = annual.rename(columns={"loss2layer": "ann_loss2layer", "rst_premium": "ann_rst_premium"})
    shortrecord = shortrecord.merge(annual, on=["yrid", "layerid"], how="left")
    shortrecord[["ann_loss2layer", "ann_rst_premium"]] = shortrecord[["ann_loss2layer", "ann_rst_premium"]].fillna(0.0)

    AAL2layer = shortrecord.groupby("layerid")["ann_loss2layer"].sum().to_numpy() / nyears
    AA_rst_premium = shortrecord.groupby("layerid")["ann_rst_premium"].sum().to_numpy() / nyears
    AA_total_premium = premium + AA_rst_premium

    summary = pd.DataFrame({
        "layerid": layerid_col,
        "AAL2layer": AAL2layer,
        "premium": premium,
        "AA_rst_premium": AA_rst_premium,
        "AA_total_premium": AA_total_premium,
    })

    return {"summary": summary, "shortrecord": shortrecord, "longrecord": longrecord}
