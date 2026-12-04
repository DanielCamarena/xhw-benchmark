# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Check a case's exported NetCDF products against their manifest and xHW contracts.

    python tools/check_products.py --products-dir DIR [--out checks.json]

Without --out the report goes to stdout. Any failed check gives exit status 1.
Baseline and objects exports have manifest checks. In schema 0.2, lineage checks
include event qualification and, when matching objects are available, recomputation
of open days from their validity and label layers. Reduced masks lack the threshold
required for XMask invariants. Checks with unmet prerequisites report a skip reason.
Catalog checks permit a missing intensity when its source observation is unavailable.
The infinity scan reads bounded blocks. Full XMask and lineage/object invariants
delegate to xHW, which can load entire layers and allocate working arrays.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import xarray as xr

import xhw

if __package__:
    from .compare_products import block_slices
else:
    from compare_products import block_slices

DAY_SECONDS = 86_400
CHECK_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, RuntimeError)


def _record(checks: dict, name: str, check, *args) -> None:
    """Capture validation failures while allowing independent checks to run."""
    try:
        checks[name] = {"passed": True, **(check(*args) or {})}
    except CHECK_ERRORS as exc:
        checks[name] = {"passed": False, "error": str(exc)}


def _read_manifest(directory: Path) -> tuple[dict, object]:
    path = directory / "products_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"), parse_constant=_invalid_constant)
    entries = manifest["files"]
    if not isinstance(entries, dict) or not entries:
        raise ValueError("manifest files must be a nonempty mapping")
    for name, entry in entries.items():
        if "/" in name or "\\" in name or not name.endswith(".nc") or not isinstance(entry, dict):
            raise ValueError(f"invalid NetCDF manifest entry: {name!r}")
    return entries, manifest.get("total_bytes")


def _invalid_constant(value: str) -> None:
    raise ValueError(f"invalid JSON constant {value}")


def _manifest_checks(directory: Path, files: dict[str, Path], checks: dict) -> None:
    try:
        entries, expected_total = _read_manifest(directory)
    except CHECK_ERRORS as exc:
        checks["manifest"] = {"passed": False, "error": str(exc)}
        return

    missing, extra = sorted(entries.keys() - files.keys()), sorted(files.keys() - entries.keys())
    checks["manifest"] = {"passed": not (missing or extra), "missing": missing, "extra": extra}
    sizes = [entry.get("bytes") for entry in entries.values()]
    declared_sum = sum(sizes) if all(type(size) is int and size >= 0 for size in sizes) else None
    checks["total_bytes"] = {
        "passed": type(expected_total) is int and expected_total == declared_sum,
        "expected": expected_total,
        "sum_of_file_bytes": declared_sum,
    }
    for name in sorted(entries.keys() & files.keys()):
        path, entry = files[name], entries[name]
        checks[f"bytes:{name}"] = _file_bytes(path, entry.get("bytes"))
        checks[f"sha256:{name}"] = _file_hash(path, entry.get("sha256"))


def _file_bytes(path: Path, expected) -> dict:
    try:
        actual = path.stat().st_size
    except OSError as exc:
        return {"passed": False, "error": str(exc)}
    return {"passed": type(expected) is int and actual == expected, "expected": expected,
            "actual": actual}


def _file_hash(path: Path, expected) -> dict:
    try:
        with path.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
    except OSError as exc:
        return {"passed": False, "error": str(exc)}
    return {"passed": isinstance(expected, str) and actual == expected.lower(),
            "expected": expected, "actual": actual}


def _seconds(values, *, allow_missing: bool = False) -> np.ndarray:
    """Require Gregorian datetime64 values on whole seconds and return epoch seconds."""
    times = np.asarray(values)
    if times.dtype.kind != "M":
        raise ValueError("expected decoded datetime64 values")
    missing = np.isnat(times)
    seconds = times.astype("datetime64[s]")
    if missing.any() and not allow_missing:
        raise ValueError("unexpected missing timestamp (NaT)")
    if np.any(~missing & (times != seconds)):
        raise ValueError("expected whole-second timestamps")
    return seconds[~missing].astype("int64")


def _window(ds: xr.Dataset) -> tuple[int, int]:
    bounds = _seconds([np.datetime64(ds.attrs[name]) for name in ("window_start", "window_end")])
    start, end = map(int, bounds)
    if end < start or (end - start) % DAY_SECONDS:
        raise ValueError("window endpoints must be ordered on the same daily axis")
    return start, end


def _mask_time(ds: xr.Dataset) -> dict:
    grid = xhw.GridSpec.from_json(ds.attrs["xhw_grid"])
    time = ds.coords[grid.time_dim]
    stamps = _seconds(time)
    if time.dims != (grid.time_dim,) or not stamps.size or not np.all(
        np.diff(stamps) == DAY_SECONDS
    ):
        raise ValueError("expected a nonempty one-dimensional daily mask axis")
    return {"days": int(stamps.size)}


def _catalog_time(ds: xr.Dataset) -> None:
    start, end = _window(ds)
    for name in ("start", "end", "peak_date"):
        if name == "peak_date" and name not in ds:
            continue
        stamps = _seconds(ds[name], allow_missing=name == "peak_date")
        if np.any((stamps < start) | (stamps > end) | ((stamps - start) % DAY_SECONDS != 0)):
            raise ValueError(f"{name} falls outside the window's daily axis")


def _no_infinities(ds: xr.Dataset) -> dict:
    counts = {
        name: sum(
            int(np.count_nonzero(np.isinf(var[index].values)))
            for index in block_slices(var.shape, var.dtype.itemsize)
        )
        for name, var in ds.variables.items() if var.dtype.kind == "f"
    }
    failures = {name: count for name, count in counts.items() if count}
    if failures:
        raise ValueError(f"infinite values by variable: {failures}")
    return {"float_variables": len(counts)}


def _durations(ds: xr.Dataset) -> dict:
    days = ds["duration_days"].values
    if days.dtype.kind not in "iu" or np.any(days < 1):
        raise ValueError("duration_days must contain positive integers")
    return {"rows": int(days.size)}


def _intensities(ds: xr.Dataset) -> dict:
    """Validate numeric metrics and require reference intensities when a peak exists."""
    names = sorted(name for name in ds.data_vars if name.startswith("intensity_"))
    observed_metrics = {"intensity_max", "intensity_mean", "intensity_std", "intensity_cumulative"}
    for name in names:
        var = ds[name]
        if var.dtype.kind not in "fiu":
            raise ValueError(f"{name} must contain numeric values")
        if (ds.attrs.get("granularity") == "point_temporal" and name in observed_metrics
                and "peak_date" in ds and bool((var.isnull() & ds["peak_date"].notnull()).any())):
            raise ValueError(f"{name} must be finite where peak_date is present")
    return {"variables": names}


def _categories(ds: xr.Dataset) -> dict:
    names = sorted(
        name for name in ds.data_vars if name == "category_max" or name.startswith("days_category_")
    )
    for name in names:
        var = ds[name]
        upper = 4 if name == "category_max" else ds["duration_days"]
        if var.dtype.kind not in "iu" or not bool(((var >= 0) & (var <= upper)).all()):
            raise ValueError(f"{name} exceeds its category or duration bounds")
    if any(name.startswith("days_category_") for name in names):
        remaining = ds["duration_days"].astype("int64")
        for name in (f"days_category_{category}" for category in range(1, 5)):
            if name in ds:
                remaining = remaining - ds[name].astype("int64")
                if bool((remaining < 0).any()):
                    raise ValueError("sum of days_category_1 through 4 exceeds duration")
    return {"variables": names}


def _catalog_invariants(ds: xr.Dataset) -> None:
    # Construction itself runs EventCatalog.check_invariants().
    xhw.EventCatalog.from_dataset(ds)


def _qualification(ds: xr.Dataset) -> dict:
    qualified = ds["event_qualified"]
    minimum = qualified.attrs["min_duration_days"]
    duration = ds["event_duration_days"]
    if (
        isinstance(minimum, (bool, np.bool_))
        or not isinstance(minimum, (int, np.integer))
        or minimum < 1
        or qualified.dtype.kind != "b"
        or qualified.dims != duration.dims
        or not np.array_equal(qualified.values, duration.values >= minimum)
    ):
        raise ValueError("event_qualified must reflect event_duration_days and the track minimum")
    return {"min_duration_days": int(minimum),
            "excluded_components": int(np.count_nonzero(~qualified.values))}


def _lineage_invariants(ds: xr.Dataset) -> dict:
    if ds.attrs.get("xhw_schema_version") == "0.2":
        _window(ds)
    graph = xhw.LineageGraph.from_dataset(ds)
    graph.check_invariants()
    return {"schema_version": graph.schema_version,
            "window_start": graph.window_start, "window_end": graph.window_end}


def _lineage_against_objects(ds: xr.Dataset, path: Path) -> None:
    with _open(path) as stored:
        if _window(ds) != _window(stored):
            raise ValueError("lineage and object window endpoints differ")
        graph = xhw.LineageGraph.from_dataset(ds)
        graph.check_against(xhw.ObjectField.from_dataset(stored))


def _open(path: Path) -> xr.Dataset:
    return xr.open_dataset(path, engine="h5netcdf", decode_timedelta=False, cache=False)


def _product_checks(path: Path, files: dict[str, Path], checks: dict) -> None:
    label, _, kind = path.stem.rpartition("_")
    if kind not in {"mask", "catalog", "lineage"}:
        checks["scientific_checks"] = {"skipped": "standalone validation covers the manifest only"}
        return
    try:
        with _open(path) as ds:
            if kind == "lineage":
                _record(checks, "lineage_invariants", _lineage_invariants, ds)
                if ds.attrs.get("xhw_schema_version") == "0.2":
                    _record(checks, "event_qualification", _qualification, ds)
                    objects = files.get(f"{label}_objects.nc")
                    if objects is not None:
                        _record(checks, "lineage_against_objects", _lineage_against_objects,
                                ds, objects)
                    else:
                        checks["lineage_against_objects"] = {"skipped": "matching objects missing"}
                else:
                    for name in ("event_qualification", "lineage_against_objects"):
                        checks[name] = {"skipped": "requires lineage schema 0.2"}
                return
            _record(checks, "daily_time", _mask_time if kind == "mask" else _catalog_time, ds)
            _record(checks, "no_infinities", _no_infinities, ds)
            if kind == "catalog":
                _record(checks, "catalog_invariants", _catalog_invariants, ds)
                _record(checks, "positive_durations", _durations, ds)
                _record(checks, "finite_intensities", _intensities, ds)
                _record(checks, "category_ranges", _categories, ds)
            elif "threshold" in ds:
                _record(checks, "mask_invariants",
                        lambda ds: xhw.XMask.from_dataset(ds).check_invariants(), ds)
            else:
                checks["mask_invariants"] = {"skipped": "mask export omits threshold"}
    except CHECK_ERRORS as exc:
        checks["read_netcdf"] = {"passed": False, "error": str(exc)}


def check_products(directory: Path) -> dict:
    """Check the manifest and the scientific contracts available in one case directory."""
    files = {p.name: p for p in directory.glob("*.nc") if p.is_file()}
    checks, products = {}, {}
    _manifest_checks(directory, files, checks)
    for name, path in sorted(files.items()):
        file_checks = {}
        _product_checks(path, files, file_checks)
        if file_checks:
            products[name] = file_checks
    passed = all(r["passed"] for r in checks.values()) and all(
        r["passed"] for group in products.values() for r in group.values() if "passed" in r
    )
    return {"passed": passed, "manifest_checks": checks, "products": products}


def main() -> int:
    """Emit the report and return a nonzero status on failure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--products-dir", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = check_products(args.products_dir)
    rendered = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(rendered, encoding="utf-8")
    else:
        print(rendered, end="")
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
