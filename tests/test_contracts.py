# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""The contracts written in each case give the ids stored in its products.

The ids below are those stored in the NetCDF products of ``data-v1``. A change of a value in a
case, in ``profiles.py`` or of a default of xHW that a case relies on changes an id and fails here.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import xhw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
import era5_peru  # noqa: E402
import glorys_volume  # noqa: E402
import oisst_equatorial  # noqa: E402
import oisst_npacific  # noqa: E402
import oisst_peru  # noqa: E402
import ostia_peru  # noqa: E402
from synthetic_data import synthetic_peru_inputs  # noqa: E402

MHW = "sha256:4afd5d9d912606ce3f1938cce7d3e2f8175d86b9979edf1b523d334a15eecd38"
MCS = "sha256:29c28db7d30741f0a8e88f8718db955eeac2bf275826dbd2515fea521fae1219"
FIVE_PERCENT = "sha256:5c48c67398dc23fdb670cacff6446038c0a390cb285da786d3cd091d1a8decc9"

OISST_CASES = {
    "oisst_peru": (
        oisst_peru,
        "sha256:a5d1b05745e019ca0bfd86f140b16034d65f34708ef3d4fe277ec8a9237f8de6",
        "sha256:f7e467ea50cddd2e97de2490ae985b626b0fdb8c82b6ce99db27c9c1b0d3e0d1",
    ),
    "oisst_equatorial": (
        oisst_equatorial,
        "sha256:ac08069e503441be1a80afcb2689095f6220df4521f36a76b996de037a1375dc",
        "sha256:28aeb52cc232ff8cb31a24500433050a06756175b72ef571c0b048a0604bffb3",
    ),
}


@pytest.mark.parametrize("case", sorted(OISST_CASES))
def test_oisst_cases_keep_the_ids_of_data_v1(case):
    module, baseline, detrended = OISST_CASES[case]
    assert module.MHW.spec_id == MHW
    assert module.MCS.spec_id == MCS
    assert module.BASELINE.spec_id == baseline
    assert replace(module.BASELINE, method="detrended").spec_id == detrended
    assert module.RECIPE.spec_id == FIVE_PERCENT


def test_ostia_glorys_and_era5_keep_the_ids_of_data_v1():
    assert ostia_peru.SPATIAL.spec_id == FIVE_PERCENT
    assert glorys_volume.MHW.spec_id == (
        "sha256:a77caa579bf37baa6d3fb304850bc7676a0f3ba37241ee3c9f1cdf8629b30eca"
    )
    assert glorys_volume.BASELINE.spec_id == (
        "sha256:fd46889472fe31d06dfcbbb411c7acde6a09ec550a97a111e8092c186c76395a"
    )
    assert glorys_volume.RECIPE.spec_id == (
        "sha256:25eba851ab56400587ee07c74b1f048ae4d4f717dd09a6ef73e5306cbb1e3f6e"
    )
    assert era5_peru.BASELINE.spec_id == (
        "sha256:0ba16491379cacd696dcfe0b1147fbdff5ade4d1a58f08bd7c279f6c897634be"
    )
    assert {name: spec.spec_id for name, (spec, _) in era5_peru.PROFILES.items()} == {
        "TX90": "sha256:67583a7e3388b690fd9b2637d9e9232bdf2c3b6ec9287d6995651e2ba3e9b0e2",
        "TN90": "sha256:b82d0e01a1bc9a4503f14c5104285331d82df8917460765b8c897354323b8eb4",
        "TX+TN lag 0": "sha256:3ee8380cf578bc3e97a53747b708f22b95bbbd81032adfa06ad7bc39874d7286",
        "TX+TN lag 1": "sha256:2d208c4636648b6896a5d8dc292afea42b79b71e78a99a8dbb11667b722eb29f",
    }


def test_north_pacific_keeps_the_ids_of_its_products():
    assert oisst_npacific.MHW.spec_id == MHW
    assert oisst_npacific.BASELINE.spec_id == (
        "sha256:762364f1e4453c81baf45bf52eaad4af3b8c0cab2f81ada4a48081a42cc5a311"
    )
    assert oisst_npacific.SPATIAL.spec_id == (
        "sha256:5ba440abcb696be7bfd4b2e1da524f5b3c2e7e1bf4dec13868105bcae9131afa"
    )


def test_the_detrended_fit_still_uses_the_parameters_written_in_the_cases():
    """The OISST cases leave the detrended parameters to xHW, to keep the id of data-v1.

    Their comment says: degree-1 trend, 3 annual harmonics, at least 3 years. Fitting with those
    values written out must give the same baseline, cell by cell.
    """
    ds, grid, baseline, definition = synthetic_peru_inputs()
    ds = ds.isel(lat=slice(10, 14), lon=slice(4, 8))
    implicit = replace(baseline, method="detrended")
    explicit = replace(
        implicit,
        params=(
            ("trend_degree", 1),
            ("seasonal", "harmonic"),
            ("n_harmonics", 3),
            ("min_fit_years", 3),
        ),
    )
    assert implicit.spec_id != explicit.spec_id  # why the cases do not write them
    fits = [
        xhw.fit_baseline(ds, variable="sst", grid=grid, baseline=b, definition=definition)
        for b in (implicit, explicit)
    ]
    assert int(fits[0].dataset["threshold"].notnull().sum()) > 0
    for name in fits[0].dataset.data_vars:
        xr.testing.assert_equal(fits[0].dataset[name], fits[1].dataset[name])
    assert np.isfinite(fits[0].dataset["threshold"]).any()


def test_the_detrended_fit_still_needs_three_years():
    """3.5 years of valid data: fitted with a 3-year minimum, empty with a 4-year one.

    Thirty-year series pass any small minimum, so the minimum is checked on its own here.
    """
    ds, grid, baseline, definition = synthetic_peru_inputs()
    ds = ds.isel(lat=slice(10, 12), lon=slice(4, 6)).sel(time=slice("1991-01-01", "1994-06-30"))
    short = replace(
        baseline,
        method="detrended",
        reference_period=("1991-01-01", "1994-06-30"),
        min_samples=20,
    )
    counts = {}
    for years in (None, 3, 4):
        spec = short if years is None else replace(short, params=(("min_fit_years", years),))
        fitted = xhw.fit_baseline(
            ds, variable="sst", grid=grid, baseline=spec, definition=definition
        )
        counts[years] = int(fitted.dataset["threshold"].notnull().sum())
    assert counts[None] == counts[3] > 0
    assert counts[4] == 0


def test_only_the_averaged_ostia_arm_is_declared_regridded():
    """OSTIA averaged to 0.25 degree comes from OSTIA 0.05: its grid must not claim to be native."""
    grids = {
        name: ostia_peru.arm_grid(name, resolution, "0" * 64)
        for name, resolution in (
            ("oisst", "0.25 degree"),
            ("ostia_coarse", "0.25 degree, 5 x 5 mean of OSTIA 0.05 degree"),
            ("ostia_fine", "0.05 degree"),
        )
    }
    assert grids["oisst"].native.is_native and grids["oisst"].native.regridded_from is None
    assert grids["ostia_fine"].native.is_native
    coarse = grids["ostia_coarse"].native
    assert not coarse.is_native
    assert coarse.regridded_from == ostia_peru.arm_source("ostia_fine", "0" * 64)
