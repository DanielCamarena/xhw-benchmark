# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""OISST Peru compares two minimum patch areas; the counts are checked against a plain labelling."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from scipy import ndimage

import xhw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import oisst_peru  # noqa: E402
from synthetic_data import synthetic_inputs, synthetic_peru_inputs  # noqa: E402

FIVE_PERCENT = "5% of the ocean area (data-v1, default of xHW 0.0.1)"
FOUR_CELLS = "4 cells (default of xHW 0.1.1)"


def detect(ds, grid, baseline, definition):
    fitted = xhw.fit_baseline(
        ds, variable="sst", grid=grid, baseline=baseline, definition=definition
    )
    return xhw.detect(ds, variable="sst", grid=grid, definition=definition, baseline_result=fitted)


def expected(mask, keep, *, valid_only=True):
    """Face-connected daily patches of event membership kept by `keep(cells, area)`."""
    ds = mask.dataset
    member = ds["event_membership"]
    if valid_only:
        member = member & ds["valid"]
    member = member.transpose("time", "lat", "lon").values
    area = ds["cell_area"].transpose("lat", "lon").values
    patches = cell_days = 0
    for day in member:
        labels, n = ndimage.label(day)  # 4-neighbour faces: connected(1) on a 2-D grid
        for k in range(1, n + 1):
            inside = labels == k
            if keep(int(inside.sum()), float(area[inside].sum())):
                patches += 1
                cell_days += int(inside.sum())
    return patches, cell_days


def counted(result):
    return result["daily_patches"], result["patch_cell_days"]


@pytest.fixture(scope="module")
def peru_mask():
    """Three years of the synthetic Peru field, with its own fixed baseline."""
    ds, grid, baseline, definition = synthetic_peru_inputs()
    fitted = xhw.fit_baseline(
        ds, variable="sst", grid=grid, baseline=baseline, definition=definition
    )
    window = ds.sel(time=slice("2015-01-01", "2017-12-31"))
    return xhw.detect(
        window, variable="sst", grid=grid, definition=definition, baseline_result=fitted
    )


def test_both_filters_count_the_patches_a_plain_labelling_finds(peru_mask):
    ds = peru_mask.dataset
    ocean_area = float(ds["cell_area"].where(ds["domain_mask"]).sum())
    result = oisst_peru.min_area_comparison(peru_mask)
    assert list(result) == [FIVE_PERCENT, FOUR_CELLS]
    five = expected(peru_mask, lambda cells, area: area >= 0.05 * ocean_area)
    four = expected(peru_mask, lambda cells, area: cells >= 4)
    assert counted(result[FIVE_PERCENT]) == five
    assert counted(result[FOUR_CELLS]) == four
    assert four[0] > five[0] > 0  # on this field the 4-cell filter keeps more, smaller patches


def test_the_five_percent_filter_is_the_recipe_of_the_products(peru_mask):
    result = oisst_peru.min_area_comparison(peru_mask)
    assert result[FIVE_PERCENT]["full_recipe_id"] == oisst_peru.RECIPE.spec_id
    assert result[FOUR_CELLS]["full_recipe_id"] != oisst_peru.RECIPE.spec_id
    segment_only = xhw.SpatialRecipe(
        input_layer=oisst_peru.RECIPE.input_layer, steps=(oisst_peru.RECIPE.steps[0],)
    )
    assert result[FIVE_PERCENT]["segmentation_recipe_id"] == segment_only.spec_id


def test_a_missing_day_joined_into_an_event_is_not_a_patch_cell():
    """Cell (0, 8) of the split/merge case misses one day inside its event, without filling.

    The missing day belongs to the event (a joined gap) but is not valid, so it is no patch cell.
    """
    raw, grid, baseline, definition = synthetic_inputs()
    mask = detect(raw, grid, baseline, definition)
    day = np.datetime64("2003-01-07")
    cell = mask.dataset.sel(time=day).isel(lat=0, lon=8)
    assert bool(cell["event_membership"]) and not bool(cell["valid"])
    result = oisst_peru.count_patches(mask, xhw.MinArea.none())
    plain = expected(mask, lambda cells, area: True)
    assert counted(result) == plain
    assert expected(mask, lambda cells, area: True, valid_only=False) != plain


def test_the_five_percent_filter_is_inclusive_and_weighs_area_not_cells():
    """A 10 x 10 box, one cell outside the ocean; ocean area 100 (one cell weighs 2).

    Patch A, 4 cells of area 5 (exactly 5%): kept by the 5% filter, which a strict cut or a
    count of 5% of the 99 ocean cells (4.95) would drop. Patch B, 4 cells of area 4: dropped by
    the 5% filter, kept by the 4-cell one. Both last 6 days.
    """
    raw, grid, baseline, definition = synthetic_inputs()
    time = raw["time"].values
    temperature = np.full((time.size, 10, 10), 20.0)
    first = int(np.flatnonzero(time == np.datetime64("2003-01-01"))[0])
    temperature[first : first + 6, 1, 1:5] = 26.0  # patch A
    temperature[first : first + 6, 5, 1:5] = 26.0  # patch B
    area = np.ones((10, 10))
    area[1, 1] = 2.0
    ocean = np.ones((10, 10), bool)
    ocean[9, 9] = False
    ds = xr.Dataset(
        {
            "sst": (("time", "lat", "lon"), temperature, {"units": "degC"}),
            "domain_mask": (("lat", "lon"), ocean),
            "cell_area": (("lat", "lon"), area, {"units": "m2"}),
        },
        coords={"time": time, "lat": np.arange(-14.0, -4.0), "lon": np.arange(-84.0, -74.0)},
    )
    source = replace(baseline.source, dataset_id="synthetic:min-area-edges")
    mask = detect(ds, grid, replace(baseline, source=source), definition)
    assert float(ds["cell_area"].where(ds["domain_mask"]).sum()) == 100.0
    five = oisst_peru.count_patches(mask, xhw.MinArea(kind="domain_fraction", value=5.0))
    four = oisst_peru.count_patches(mask, xhw.MinArea(kind="cells", value=4.0))
    assert counted(five) == (6, 24)  # patch A on its 6 days
    assert counted(four) == (12, 48)  # patches A and B
