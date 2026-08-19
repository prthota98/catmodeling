import numpy as np
import pandas as pd
import pytest

from catmodeling.simulate import yltsim, yltsim_inc, yltsurgery_groups


def _elt_with_secunc() -> pd.DataFrame:
    return pd.DataFrame({
        "evid": [1000, 1001, 1002],
        "mrate": [0.1, 0.2, 0.3],
        "mloss": [100.0, 200.0, 300.0],
        "sloss": [20.0, 40.0, 60.0],
        "expo": [1000.0, 1000.0, 1000.0],
    })


def test_yltsim_secuncb_requires_sloss_and_expo():
    elt = pd.DataFrame({"evid": [1], "mrate": [0.1], "mloss": [100.0]})
    with pytest.raises(ValueError, match="sloss"):
        yltsim(10, elt, secuncb=True)


def test_yltsim_secuncb_varies_loss_around_mean():
    elt = _elt_with_secunc()
    rng = np.random.default_rng(0)
    longylt = yltsim(2000, elt, secuncb=True, rng=rng)

    assert len(longylt) > 0
    # loss should not just equal mloss when secondary uncertainty is on
    assert not np.allclose(longylt["loss"], longylt["mloss"])
    # but should still be centered close to mloss, per event, on average
    for eltrow, group in longylt.groupby("eltrow"):
        assert group["loss"].mean() == pytest.approx(group["mloss"].iloc[0], rel=0.2)


def test_yltsim_inc_secuncb_copied_events_keep_original_loss():
    elt = _elt_with_secunc()
    rng = np.random.default_rng(1)
    longylt1 = yltsim(50, elt, secuncb=True, rng=rng)

    # a rate adjustment of exactly 1.0 (no change) copies every event and
    # adds nothing, isolating the "copied" path
    rate_adjustments = np.zeros((len(elt), 2))
    rate_adjustments[:, 0] = 1.0
    longylt2 = yltsim_inc(elt, longylt1, rate_adjustments, secuncb=True, rng=rng)

    assert (longylt2["origin"] == "copied").all()
    # copied events must keep their already-realized loss, not get re-sampled
    assert sorted(longylt2["mloss"]) == pytest.approx(sorted(longylt1["mloss"]))


def test_yltsim_inc_secuncb_added_events_vary():
    elt = _elt_with_secunc()
    rng = np.random.default_rng(2)
    longylt1 = yltsim(50, elt, secuncb=True, rng=rng)

    # tripling the rates guarantees some "added" events to check
    rate_adjustments = np.zeros((len(elt), 2))
    rate_adjustments[:, 0] = 3.0
    longylt2 = yltsim_inc(elt, longylt1, rate_adjustments, secuncb=True, rng=rng)

    added = longylt2[longylt2["origin"] == "added"]
    assert len(added) > 0
    # added events get a fresh beta-sampled loss, not just the mean loss
    assert not np.allclose(added["mloss"], elt["mloss"].to_numpy()[added["eltrow"]])


def test_yltsurgery_groups_secunc_requires_columns():
    longylt1 = pd.DataFrame({
        "year": [1, 2],
        "evid": [1000, 1001],
        "loss": [100.0, 200.0],
    })
    rate_adjustments = np.array([[2.0, 0.0], [2.0, 0.0]])
    groups = np.array([1, 1])
    with pytest.raises(ValueError, match="mloss"):
        yltsurgery_groups(longylt1, rate_adjustments, groups, secunc=True)


def test_yltsurgery_groups_secunc_added_events_vary():
    elt = _elt_with_secunc()
    rng = np.random.default_rng(3)
    longylt1 = yltsim(50, elt, secuncb=True, rng=rng)
    longylt1["sloss"] = elt["sloss"].to_numpy()[longylt1["eltrow"]]
    longylt1["expo"] = elt["expo"].to_numpy()[longylt1["eltrow"]]

    rate_adjustments = np.zeros((len(longylt1), 2))
    rate_adjustments[:, 0] = 2.0
    groups = np.ones(len(longylt1), dtype=int)

    longylt2 = yltsurgery_groups(longylt1, rate_adjustments, groups, secunc=True, rng=rng)

    added = longylt2[longylt2["origin"] == "added"]
    assert len(added) > 0
    assert not np.allclose(added["loss"], longylt1["loss"].to_numpy()[added["oldyltrow"]])
