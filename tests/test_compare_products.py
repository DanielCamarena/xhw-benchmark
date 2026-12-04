# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Exercise product comparison on synthetic NetCDF files and in-memory variables."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import h5netcdf
import numpy as np
import xarray as xr

import xhw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "examples"))
sys.path.insert(0, str(ROOT / "tools"))
import compare_products as cp  # noqa: E402


def _export_synthetic(directory: Path, *, min_duration: int = 5) -> None:
    from _report import export_products, write_products_manifest
    from synthetic_data import synthetic_inputs

    raw, grid, baseline, definition = synthetic_inputs()
    prepared = xhw.interpolate_gaps(
        raw, variable="sst", grid=grid, max_days=2, max_filled_fraction=0.05
    )
    fitted = xhw.fit_baseline(
        prepared, variable="sst", grid=grid, baseline=baseline, definition=definition
    )
    mask = xhw.detect(
        prepared, variable="sst", grid=grid, definition=definition, baseline_result=fitted
    )
    catalog = xhw.build_catalog(mask, analysis_mode="retrospective")
    recipe = xhw.SpatialRecipe(
        input_layer="event_membership",
        steps=(
            xhw.RecipeStep.segment(min_area=xhw.MinArea.none()),
            xhw.RecipeStep.track(min_overlap=0.1, max_gap_days=0, min_duration_days=min_duration),
        ),
    )
    objects = xhw.build_objects(mask, recipe=recipe)
    graph = xhw.build_lineage(objects, field=mask.intensity(), weighted=True)
    entries = export_products(
        directory, "mhw", baseline=fitted, mask=mask, catalog=catalog, objects=objects, graph=graph
    )
    write_products_manifest(directory, "synthetic", entries)


def _compare(reference: Path, candidate: Path, out: Path, *extra: str, status=0) -> dict:
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            str(ROOT / "tools" / "compare_products.py"),
            "--reference",
            str(reference),
            "--candidate",
            str(candidate),
            "--out",
            str(out),
            *extra,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == status, result.stderr
    return json.loads(out.read_text(encoding="utf-8"))


def test_exported_products_report_each_change_in_its_own_section(tmp_path):
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    out = tmp_path / "summary.json"
    _export_synthetic(reference)
    shutil.copytree(reference, candidate)

    identical = _compare(reference, candidate, out)
    assert identical["within_tolerance"]
    assert identical["files_only_in_reference"] == identical["files_only_in_candidate"] == []
    assert set(identical["products"]) == {"baseline", "mask", "catalog", "objects", "lineage"}
    empty_inventory = {"only_in_reference": [], "only_in_candidate": []}
    for kind, files in identical["products"].items():
        (report,) = files.values()
        assert report["structure"] == {
            "dimensions": {},
            "coordinates": {
                **empty_inventory,
                "changed": {},
                "changed_attributes": {},
                "numeric_comparison": report["structure"]["coordinates"]["numeric_comparison"],
            },
            "variables": {**empty_inventory, "changed_layout": {}, "changed_attributes": {}},
        }
        assert report["schema_and_provenance"] == {}
        assert all(
            value["equal"]
            for value in report["structure"]["coordinates"]["numeric_comparison"].values()
        )
        assert report["scientific_content"], kind
        assert all(value["equal"] for value in report["scientific_content"].values())
        for value in report["scientific_content"].values():
            if "finite_nan_transitions" in value:
                assert value["finite_nan_transitions"] == 0
                assert value["reference_infinities"] == value["candidate_infinities"] == 0
                assert value["max_absolute_difference"] in (0.0, None)
                assert value["max_relative_difference"] in (0.0, None)

    mask_path = candidate / "mhw_mask.nc"
    # Alter the stored fields directly so the CF units retain their original spelling.
    with h5netcdf.File(mask_path, "a") as mask:
        membership = mask["event_membership"]
        membership[0, 0, 0] ^= 1
        original_schema = mask.attrs["xhw_schema_version"]
        mask.attrs["xhw_schema_version"] = "changed"
        original_provenance = mask.attrs["xhw_provenance"]
        provenance = json.loads(original_provenance)
        changed_provenance = json.dumps({**provenance, "run_id": "test change"})
        mask.attrs["xhw_provenance"] = changed_provenance
        mask.create_variable("new_layer", membership.dimensions, dtype="int8")

    objects_path = candidate / "mhw_objects.nc"
    with h5netcdf.File(objects_path, "a") as objects:
        objects["label"][0, 0, 0] += 1

    # Build the entire expected report so any spillover into another section fails the test.
    expected = deepcopy(identical)
    expected["within_tolerance"] = False
    expected_mask = expected["products"]["mask"]["mhw_mask.nc"]
    expected_mask["within_tolerance"] = False
    expected_mask["scientific_content"]["event_membership"] = {
        "equal": False,
        "different_elements": 1,
    }
    expected_mask["structure"]["variables"]["only_in_candidate"] = ["new_layer"]
    expected_mask["schema_and_provenance"] = {
        "xhw_schema_version": {"reference": original_schema, "candidate": "changed"},
        "xhw_provenance": {"reference": original_provenance, "candidate": changed_provenance},
    }
    expected_objects = expected["products"]["objects"]["mhw_objects.nc"]
    expected_objects["within_tolerance"] = False
    expected_objects["scientific_content"]["label"] = {"equal": False, "different_elements": 1}
    assert _compare(reference, candidate, out) == expected


def test_exact_values_and_structural_changes(tmp_path):
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    reference.mkdir()
    candidate.mkdir()
    lat = np.array([-8.0, -7.0, -6.0, -5.0])
    before = xr.Dataset(
        {
            "intensity": ("lat", [np.nan, 1.0, np.nan, -2.0]),
            "nan_only": ("lat", [np.nan, 1.0, 2.0, 3.0]),
            "positions": ("lat", [0, 1, 2, 3]),
            "start": (
                "lat",
                np.array(["2003-01-01", "2003-01-02", "NaT", "2003-01-04"], dtype="datetime64[ns]"),
            ),
            "track_id": ("track", [3, 4]),
        },
        coords={"lat": lat, "track": [0, 1]},
    )
    after = before.isel(track=slice(1)).copy(deep=True)
    after = after.assign_coords(lat=[np.nextafter(lat[0], 0), *lat[1:]])
    after["intensity"].values[1:3] = [np.nextafter(1.0, 2.0), 5.0]
    after["nan_only"].values[0] = 1.0
    after["start"].values[0] += np.timedelta64(1, "D")
    after["start"].values[3] = np.datetime64("NaT", "ns")
    for directory, ds in ((reference, before), (candidate, after)):
        ds.to_netcdf(directory / "detrended_mhw_catalog.nc", engine="h5netcdf")
    shutil.copyfile(reference / "detrended_mhw_catalog.nc", reference / "mcs_catalog.nc")
    shutil.copyfile(candidate / "detrended_mhw_catalog.nc", candidate / "mhw_baseline.nc")

    report = _compare(reference, candidate, tmp_path / "summary.json")
    assert report["files_only_in_reference"] == ["mcs_catalog.nc"]
    assert report["files_only_in_candidate"] == ["mhw_baseline.nc"]
    product = report["products"]["catalog"]["detrended_mhw_catalog.nc"]
    assert product["structure"]["dimensions"] == {"track": {"reference": 2, "candidate": 1}}
    assert product["structure"]["coordinates"]["changed"]["lat"] == {
        "equal": False,
        "different_elements": 1,
    }
    assert product["structure"]["coordinates"]["numeric_comparison"]["lat"] == {
        "equal": False,
        "different_elements": 1,
        "finite_nan_transitions": 0,
        "reference_infinities": 0,
        "candidate_infinities": 0,
        "max_absolute_difference": abs(np.nextafter(lat[0], 0) - lat[0]),
        "max_relative_difference": abs((np.nextafter(lat[0], 0) - lat[0]) / lat[0]),
    }
    assert product["structure"]["variables"]["changed_layout"] == {
        "track_id": {
            "reference": {"dimensions": ["track"], "shape": [2], "dtype": "int64"},
            "candidate": {"dimensions": ["track"], "shape": [1], "dtype": "int64"},
        }
    }
    assert product["scientific_content"] == {
        "intensity": {
            "equal": False,
            "different_elements": 2,
            "max_absolute_difference": np.finfo(float).eps,
            "max_relative_difference": np.finfo(float).eps,
            "finite_nan_transitions": 1,
            "reference_infinities": 0,
            "candidate_infinities": 0,
        },
        "nan_only": {
            "equal": False,
            "different_elements": 1,
            "max_absolute_difference": None,
            "max_relative_difference": 0.0,
            "finite_nan_transitions": 1,
            "reference_infinities": 0,
            "candidate_infinities": 0,
        },
        "positions": {"equal": True},
        "start": {
            "equal": False,
            "different_elements": 2,
            "max_absolute_difference": 86400.0,
            "difference_unit": "seconds",
            "nat_transitions": 1,
        },
    }
    assert product["schema_and_provenance"] == {}


def test_compares_cf_attributes_as_written(tmp_path):
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    reference.mkdir()
    candidate.mkdir()
    before = xr.Dataset(
        {
            "temperature": ("time", [20.0, 21.0], {"units": "degC"}),
            "flag": ("time", [1, 0], {"flag_values": np.array([0, 1], dtype="int8")}),
            "time_bnds": (("time", "bnds"), [[0, 1], [1, 2]]),
            "duration_days": ("time", [1, 1], {"units": "days"}),
        },
        coords={"time": ("time", [0, 1], {
            "units": "days since 2003-01-01", "calendar": "standard", "bounds": "time_bnds",
        })},
    )
    after = before.copy(deep=True)
    after.time.attrs["calendar"] = "proleptic_gregorian"
    del after.time.attrs["bounds"]
    after.temperature.attrs["units"] = "K"
    after.flag.attrs["flag_values"] = np.array([0, 2], dtype="int8")
    before.flag.attrs["typed"] = np.int8(1)
    after.flag.attrs["typed"] = np.int16(1)
    for directory, ds in ((reference, before), (candidate, after)):
        ds.to_netcdf(directory / "mhw_mask.nc", engine="h5netcdf")
    checked = _compare(reference, candidate, tmp_path / "summary.json")
    assert checked == {
        "files_only_in_reference": [],
        "files_only_in_candidate": [],
        "unused_tolerances": [],
        "within_tolerance": False,
        "products": {"mask": {"mhw_mask.nc": {
            "structure": {
                "dimensions": {},
                "coordinates": {
                    "only_in_reference": [],
                    "only_in_candidate": [],
                    "changed": {},
                    "numeric_comparison": {"time": {"equal": True, "nat_transitions": 0}},
                    "changed_attributes": {"time": {
                        "bounds": {"reference": "time_bnds"},
                        "calendar": {"reference": "standard", "candidate": "proleptic_gregorian"},
                    }},
                },
                "variables": {
                    "only_in_reference": [],
                    "only_in_candidate": [],
                    "changed_layout": {"time_bnds": {
                        "reference": {
                            "dimensions": ["time", "bnds"], "shape": [2, 2],
                            "dtype": "datetime64[ns]",
                        },
                        "candidate": {
                            "dimensions": ["time", "bnds"], "shape": [2, 2], "dtype": "int64",
                        },
                        "kind_mismatch": True,
                    }},
                    "changed_attributes": {
                        "temperature": {"units": {"reference": "degC", "candidate": "K"}},
                        "flag": {
                            "flag_values": {"reference": [0, 1], "candidate": [0, 2]},
                            "typed": {
                                "reference": 1, "candidate": 1,
                                "reference_dtype": "int8", "candidate_dtype": "int16",
                            },
                        },
                    },
                },
            },
            "schema_and_provenance": {},
            "scientific_content": {
                "duration_days": {"equal": True},
                "flag": {"equal": True},
                "temperature": {
                    "equal": True, "max_absolute_difference": 0.0, "max_relative_difference": 0.0,
                    "finite_nan_transitions": 0, "reference_infinities": 0,
                    "candidate_infinities": 0,
                },
            },
            "tolerance_not_applied": {},
            "within_tolerance": False,
        }}},
    }


def test_per_variable_tolerances_keep_exact_comparison_and_detect_nonfinite_values(tmp_path):
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    for directory, values in (
        (reference, [100.0, 0.0, np.nan, 4.0, np.inf, -np.inf]),
        (candidate, [102.0, 0.125, 4.0, np.nan, np.inf, np.inf]),
    ):
        directory.mkdir()
        xr.Dataset({
            "passes": ("event", [*values[:2], values[0] + values[1], np.nan]),
            "fails": ("event", [*values[:2], 1.0, 1.0]),
            "missing": ("event", [*values[2:4], 2.0, 2.0]),
            "infinite": ("event", [*values[4:], 2.0, 2.0]),
            "same_infinity": ("event", [values[4], 1.0, 2.0, 2.0]),
        }).to_netcdf(directory / "mhw_catalog.nc", engine="h5netcdf")
    tolerances = tmp_path / "tolerances.json"
    tolerances.write_text(json.dumps({
        "passes": {"abs": 0.125, "rel": 0.02},
        "fails": {"abs": 0.1, "rel": 0.02},
        **{name: {"abs": 100.0, "rel": 1.0} for name in ("missing", "infinite", "same_infinity")},
    }), encoding="utf-8")
    out = tmp_path / "summary.json"
    exact = _compare(reference, candidate, out)
    checked = _compare(reference, candidate, out, "--tolerances", str(tolerances))
    content = checked["products"]["catalog"]["mhw_catalog.nc"]["scientific_content"]
    assert not content["passes"]["equal"]
    assert content["passes"]["max_relative_difference"] == "Infinity"
    assert content["missing"]["finite_nan_transitions"] == 2
    assert content["infinite"]["reference_infinities"] == 2
    assert content["infinite"]["candidate_infinities"] == 2
    assert content["same_infinity"]["equal"]
    assert {name: fields.pop("within_tolerance") for name, fields in content.items()} == {
        "passes": True, "fails": False, "missing": False, "infinite": False, "same_infinity": False,
    }
    assert checked == exact


def test_comparison_accumulates_across_multidimensional_blocks(tmp_path, monkeypatch):
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    for directory, values, wide, flag, narrow in (
        (reference, [1.0, 1e308, 1.0, 9.0], np.int64(2**53 + 1), np.int8(1), np.int32(1)),
        (candidate, [4.0, -1e308, 2.0, 9.0], np.float64(2**53), np.bool_(True), np.int64(1)),
    ):
        directory.mkdir()
        xr.Dataset({
            "delta": (("layer", "event"), [values]),
            "wide": wide,
            "flag": flag,
            "narrow": narrow,
        }).to_netcdf(directory / "mhw_catalog.nc", engine="h5netcdf")
    monkeypatch.setattr(cp, "BLOCK_BYTES", 8)
    assert list(cp.block_slices((1, 4), 8)) == [
        (slice(0, 1), slice(i, i + 1)) for i in range(4)
    ]
    bounds = {"delta": {"abs": 0.0, "rel": 2.5}}
    result = cp.compare_products(reference, candidate, bounds)
    product = result["products"]["catalog"]["mhw_catalog.nc"]
    assert product["scientific_content"] == {
        "delta": {
            "equal": False, "different_elements": 3, "max_absolute_difference": "Infinity",
            "max_relative_difference": 3.0, "finite_nan_transitions": 0,
            "reference_infinities": 0, "candidate_infinities": 0, "within_tolerance": False,
        },
        "wide": {"equal": False, "different_elements": 1},
        "flag": {"equal": True},
        "narrow": {"equal": True},
    }
    layouts = product["structure"]["variables"]["changed_layout"]
    assert layouts["narrow"] == {
        "reference": {"dimensions": [], "shape": [], "dtype": "int32"},
        "candidate": {"dimensions": [], "shape": [], "dtype": "int64"},
    }
    for name, before, after in (("flag", "int8", "bool"), ("wide", "int64", "float64")):
        assert layouts[name] == {
            "reference": {"dimensions": [], "shape": [], "dtype": before},
            "candidate": {"dimensions": [], "shape": [], "dtype": after},
            "kind_mismatch": True,
        }
    bounds["delta"]["rel"] = 3.0
    relaxed = cp.compare_products(reference, candidate, bounds)
    assert relaxed["products"]["catalog"]["mhw_catalog.nc"]["scientific_content"]["delta"][
        "within_tolerance"
    ]
    assert not relaxed["within_tolerance"]
    bounds["delta"] = {"abs": 1.7e308, "rel": 0.2}
    overflow = cp.compare_products(reference, candidate, bounds)
    assert not overflow["products"]["catalog"]["mhw_catalog.nc"]["scientific_content"]["delta"][
        "within_tolerance"
    ]


def test_temporal_units_and_matched_nat(monkeypatch):
    monkeypatch.setattr(cp, "BLOCK_BYTES", 8)
    left = xr.Variable("event", np.array(["2003-01-01", "NaT", "2003-01-03"], dtype="M8[s]"))
    right = xr.Variable("event", np.array(["2003-01-01", "NaT", "2003-01-04"], dtype="M8[ns]"))
    assert left.dtype != right.dtype
    assert cp._compare_values(left, right) == {
        "equal": False, "different_elements": 1, "nat_transitions": 0,
        "max_absolute_difference": 86400.0, "difference_unit": "seconds",
    }


def test_tolerance_audit_and_cli_exit_status(tmp_path):
    reference, candidate = tmp_path / "reference", tmp_path / "candidate"
    for directory, value in ((reference, 1.0), (candidate, 2.0)):
        directory.mkdir()
        xr.Dataset({"value": value}).to_netcdf(directory / "mhw_catalog.nc", engine="h5netcdf")
        xr.Dataset({"value": 1.0}).to_netcdf(directory / "mhw_mask.nc", engine="h5netcdf")
        xr.Dataset({"layout": ("x", [1] if value == 1.0 else [1, 2])}).to_netcdf(
            directory / "mhw_objects.nc", engine="h5netcdf"
        )
    strict = {"abs": 0.0, "rel": 0.0}
    bounds = {"value": strict, "catalog/value": {"abs": 1.0, "rel": 0.0}}
    tolerances = tmp_path / "bounds.json"
    out = tmp_path / "summary.json"
    tolerances.write_text(
        json.dumps({**bounds, "layout": strict, "typo": strict}), encoding="utf-8"
    )
    args = ("--tolerances", str(tolerances))
    checked = _compare(reference, candidate, out, *args)
    assert checked == _compare(reference, candidate, out, *args, "--fail-on-tolerance", status=1)
    assert not checked["within_tolerance"]
    assert checked["unused_tolerances"] == ["layout", "typo"]
    assert checked["products"]["objects"]["mhw_objects.nc"]["tolerance_not_applied"] == {
        "layout": {"key": "layout", "reason": "dimensions or shape differ"},
    }
    for kind in ("catalog", "mask"):
        assert checked["products"][kind][f"mhw_{kind}.nc"]["scientific_content"]["value"][
            "within_tolerance"
        ]
    for directory in (reference, candidate):
        (directory / "mhw_objects.nc").unlink()
    tolerances.write_text(json.dumps(bounds), encoding="utf-8")
    assert _compare(reference, candidate, out, *args, "--fail-on-tolerance")["within_tolerance"]
