# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Validate synthetic xHW exports and reject deliberate product corruptions."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np
import pytest
import xarray as xr
from test_compare_products import ROOT, _export_synthetic

sys.path.insert(0, str(ROOT / "tools"))
import compare_products as cp  # noqa: E402
from check_products import check_products  # noqa: E402


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    directory = tmp_path_factory.mktemp("synthetic-exports")
    _export_synthetic(directory, min_duration=6)
    return directory


@pytest.fixture
def case(exports, tmp_path):
    return shutil.copytree(exports, tmp_path / "case")


def _rewrite(directory, name, mutate):
    path = directory / name
    ds = xr.load_dataset(path, engine="h5netcdf", decode_timedelta=False)
    mutate(ds)
    ds.to_netcdf(path, engine="h5netcdf")
    manifest_path = directory / "products_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = manifest["files"][name]
    entry.update(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    manifest["total_bytes"] = sum(entry["bytes"] for entry in manifest["files"].values())
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _run(directory, *extra):
    return subprocess.run(
        [sys.executable, "-B", str(ROOT / "tools/check_products.py"),
         "--products-dir", str(directory), *extra],
        capture_output=True, text=True,
    )


def test_cli_accepts_untouched_exports_and_counts_excluded_components(case):
    result = _run(case)
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["passed"]
    assert len(report["manifest_checks"]) == 12
    for group in report["products"].values():
        assert all("skipped" in check or check["passed"] for check in group.values())
    for name in ("mhw_baseline.nc", "mhw_objects.nc"):
        assert "skipped" in report["products"][name]["scientific_checks"]
    assert "skipped" in report["products"]["mhw_mask.nc"]["mask_invariants"]
    lineage = report["products"]["mhw_lineage.nc"]
    assert lineage["lineage_invariants"]["schema_version"] == "0.2"
    assert lineage["lineage_against_objects"]["passed"]
    assert lineage["event_qualification"] == {
        "passed": True, "min_duration_days": 6, "excluded_components": 2,
    }


def test_cli_reports_inventory_size_and_hash_errors(case, tmp_path):
    (case / "mhw_baseline.nc").rename(case / "extra.nc")
    manifest_path = case / "products_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["mhw_mask.nc"]["bytes"] += 1
    manifest["files"]["mhw_mask.nc"]["sha256"] = manifest["files"]["mhw_mask.nc"]["sha256"].upper()
    manifest["files"]["mhw_catalog.nc"]["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    out = tmp_path / "checks.json"
    result = _run(case, "--out", str(out))
    assert result.returncode == 1, result.stderr
    report = json.loads(out.read_text(encoding="utf-8"))
    assert not report["passed"]
    checks = report["manifest_checks"]
    assert checks["manifest"] == {
        "passed": False, "missing": ["mhw_baseline.nc"], "extra": ["extra.nc"],
    }
    assert not checks["bytes:mhw_mask.nc"]["passed"]
    assert not checks["total_bytes"]["passed"]
    assert checks["sha256:mhw_mask.nc"]["passed"]
    assert not checks["sha256:mhw_catalog.nc"]["passed"]
    assert checks["bytes:mhw_catalog.nc"]["passed"]


def _set_value(name, value, index=0):
    def mutate(ds):
        ds[name].values[index] = value
        if isinstance(value, np.datetime64):
            ds[name].encoding.pop("units", None)
    return mutate


def _shift_mask(ds, index, delta):
    time = ds["time"].values.astype("datetime64[ns]").copy()
    time[index] += delta
    ds.coords["time"] = ("time", time)


def _move_fixed_branch_end(ds, side):
    link = "child" if side == "left" else "parent"
    number = ds[f"branch_link_{link}"].values[0]
    index = np.flatnonzero(ds["branch_number"].values == number)[0]
    ds[f"branch_open_days_{side}"].values[index] = 1


def _invent_open_day(ds):
    ds["event_open_days_left"].values[0] = 1
    ds["event_left_censored"].values[0] = True


def _add_category_overflow(ds):
    ds["category_max"] = xr.full_like(ds["duration_days"], 5)


def _add_category_sum_overflow(ds):
    ds["days_category_1"] = ds["duration_days"].copy()
    ds["days_category_2"] = xr.ones_like(ds["duration_days"])


@pytest.mark.parametrize(
    ("kind", "check", "mutate", "error"),
    [
        ("lineage", "event_qualification", _set_value("event_qualified", False), "track minimum"),
        ("lineage", "lineage_invariants", _set_value("event_open_days_left", -1), "negative"),
        ("lineage", "lineage_invariants", _set_value("event_open_days_right", 99), "window end"),
        ("lineage", "lineage_invariants", _set_value("branch_open_days_left", 50_000),
         "window start"),
        ("lineage", "lineage_invariants", lambda ds: _move_fixed_branch_end(ds, "left"),
         "branch start fixed by a split/merge"),
        ("lineage", "lineage_invariants", lambda ds: _move_fixed_branch_end(ds, "right"),
         "branch end fixed by a split/merge"),
        ("lineage", "lineage_against_objects", _invent_open_day, "event_open_days_left"),
        ("mask", "daily_time", lambda ds: _shift_mask(ds, 50, np.timedelta64(1, "D")), "daily"),
        ("mask", "daily_time", lambda ds: _shift_mask(ds, slice(None), np.timedelta64(1, "ms")),
         "whole-second"),
        ("mask", "no_infinities", _set_value("cell_area", np.inf, (0, 0)), "cell_area"),
        ("catalog", "daily_time", _set_value("start", np.datetime64("2003-01-01T12:00")),
         "daily axis"),
        ("catalog", "daily_time", _set_value("start", np.datetime64("NaT", "ns")), "NaT"),
        ("catalog", "positive_durations", _set_value("duration_days", 0), "positive integers"),
        ("catalog", "catalog_invariants", _set_value("event_id", 2), "not unique"),
        ("catalog", "no_infinities", _set_value("intensity_mean", -np.inf), "intensity_mean"),
        ("catalog", "finite_intensities", _set_value("intensity_mean", np.nan), "finite"),
        ("catalog", "category_ranges", _add_category_overflow, "category or duration bounds"),
        ("catalog", "category_ranges", _add_category_sum_overflow, "exceeds duration"),
    ],
)
def test_rejects_corrupted_product_with_matching_manifest(case, kind, check, mutate, error):
    name = f"mhw_{kind}.nc"
    _rewrite(case, name, mutate)
    report = check_products(case)
    assert not report["passed"]
    assert all(check["passed"] for check in report["manifest_checks"].values())
    result = report["products"][name][check]
    assert not result["passed"]
    assert error in result["error"]
    if check == "lineage_against_objects":
        assert report["products"][name]["lineage_invariants"]["passed"]


def test_catalog_allows_missing_intensity_without_peak(case):
    def mutate(ds):
        _set_value("intensity_mean", np.nan)(ds)
        _set_value("peak_date", np.datetime64("NaT", "ns"))(ds)
        ds["category_max"] = xr.zeros_like(ds["duration_days"])

    _rewrite(case, "mhw_catalog.nc", mutate)
    report = check_products(case)
    assert report["passed"], report


def test_reports_missing_objects_as_skipped(case):
    name = "mhw_objects.nc"
    (case / name).unlink()
    manifest_path = case / "products_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["total_bytes"] -= manifest["files"].pop(name)["bytes"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    report = check_products(case)
    assert report["passed"]
    assert report["products"]["mhw_lineage.nc"]["lineage_against_objects"] == {
        "skipped": "matching objects missing"
    }


def test_infinity_scan_counts_all_blocks(case, monkeypatch):
    monkeypatch.setattr(cp, "BLOCK_BYTES", 8)
    name = "mhw_mask.nc"
    _rewrite(case, name, _set_value("cell_area", np.inf, ([0, -1], [0, -1])))
    report = check_products(case)
    assert report["products"][name]["no_infinities"] == {
        "passed": False, "error": "infinite values by variable: {'cell_area': 2}",
    }
