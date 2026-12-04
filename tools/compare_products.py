# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Compare the decoded NetCDF products of two runs, grouped by product type.

    python tools/compare_products.py --reference DIR --candidate DIR --out summary.json
    python tools/compare_products.py ... --tolerances tolerances.json --fail-on-tolerance

Files are paired by name on disk. The manifest describes the exports, but its hashes
and other bookkeeping are independent of this comparison. Values are compared by
position within the same ordered dimensions and shape. Coordinate differences and
layout changes are reported under structure with decoded dtypes. Mixed numeric kinds
are compared exactly by count. Other kind mismatches prevent value comparison, for
example when removing a CF bounds link changes the decoded type of its target.
Floating-point absolute maxima include infinite differences and exclude NaN pairs.
Relative maxima use finite pairs only, with abs(reference) as the denominator and
infinity for zero to nonzero. Maxima without a magnitude are null. Temporal maxima
are in seconds and exclude NaT pairs, with NaT transitions counted separately.
Relative time units such as days are kept numeric. Metadata are read before CF
decoding so attributes such as calendar and bounds remain visible.

The JSON file maps variable names or product/variable keys to {"abs": number, "rel": number}.
Product-qualified keys override unqualified keys. For two floating-point variables,
acceptance requires identical NaN positions, no infinities,
and abs(candidate - reference) <= abs + rel * abs(reference) for every finite pair.
Other comparisons require exact equality. The global verdict covers inventory, compatible
layouts and values, and fails for unused or blocked tolerances. Attribute changes and
comparable dtype changes are reported separately from acceptance. The comparison is positional,
so verify row identities and coordinate order before interpreting acceptance.

The 16 MiB block target applies to each fixed-width input array. Decoding, temporary
arrays and variable-length values can increase peak memory.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import xarray as xr

PRODUCT_TYPES = ("baseline", "mask", "catalog", "objects", "lineage")
BLOCK_BYTES = 16 << 20
NUMERIC_KINDS = frozenset("biuf")


def _different(reference: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Compare values exactly, treating matching missing values as equal."""
    left, right = reference.dtype.kind, candidate.dtype.kind
    if left == right and left in "mM":
        return (reference != candidate) & ~(np.isnat(reference) & np.isnat(candidate))

    # NumPy can round wide integers when comparing them in a shared floating dtype.
    numeric = left in NUMERIC_KINDS and right in NUMERIC_KINDS
    if (
        numeric
        and np.result_type(reference.dtype, candidate.dtype).kind == "f"
        and any(a.dtype.kind in "iu" and a.dtype.itemsize >= 8 for a in (reference, candidate))
    ):
        return reference.astype(object) != candidate.astype(object)
    if left == right or numeric:
        different = reference != candidate
    else:
        different = reference.astype(object) != candidate.astype(object)
    if left == right == "f":
        different &= ~(np.isnan(reference) & np.isnan(candidate))
    return different


def block_slices(shape: tuple[int, ...], itemsize: int):
    """Yield slices bounded by BLOCK_BYTES for a fixed-width array."""
    if 0 in shape:
        return
    capacity = max(1, BLOCK_BYTES // max(1, itemsize))
    widths = []
    for size in reversed(shape):
        width = min(size, capacity)
        widths.append(width)
        capacity //= width
    widths.reverse()
    counts = tuple((size + width - 1) // width for size, width in zip(shape, widths))
    for offsets in np.ndindex(counts):
        yield tuple(slice(offset * width, (offset + 1) * width)
                    for offset, width in zip(offsets, widths))


def _compare_values(reference: xr.Variable, candidate: xr.Variable, *, tolerance=None) -> dict:
    """Summarize differences for variables with matching layouts."""
    kinds = {reference.dtype.kind, candidate.dtype.kind}
    temporal = kinds in ({"M"}, {"m"})
    floating = kinds == {"f"}
    count = 0
    maximum = None
    relative_maximum = None
    transitions = left_inf = right_inf = 0
    within = True
    itemsize = max(reference.dtype.itemsize, candidate.dtype.itemsize)
    for index in block_slices(reference.shape, itemsize):
        left, right = reference[index].values, candidate[index].values
        different = _different(left, right)
        block_count = int(np.count_nonzero(different))
        count += block_count
        if temporal:
            transitions += int(np.count_nonzero(np.isnat(left) ^ np.isnat(right)))
        if floating:
            left_finite, right_finite = np.isfinite(left), np.isfinite(right)
            transitions += int(np.count_nonzero(
                (left_finite & np.isnan(right)) | (right_finite & np.isnan(left))
            ))
            left_inf += int(np.count_nonzero(np.isinf(left)))
            right_inf += int(np.count_nonzero(np.isinf(right)))
            finite = left_finite & right_finite
            before = left[finite].astype("float64")
            after = right[finite].astype("float64")
            scale = np.abs(before)
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                error = np.abs(after - before)
                relative = np.divide(error, scale, out=np.zeros_like(error), where=error != 0)
                overflow = np.isinf(error)
                relative[overflow] = np.abs(
                    after[overflow] / scale[overflow] - np.sign(before[overflow])
                )
                if tolerance is not None and within:
                    absolute, fraction = tolerance["abs"], tolerance["rel"]
                    # Rearrange the test for overflowed deltas or bounds.
                    allowed = absolute + fraction * scale
                    acceptable = error <= allowed
                    acceptable[overflow] = (
                        relative[overflow] <= absolute / scale[overflow] + fraction
                    )
                    within = bool(np.all(acceptable))
            if relative.size:
                block_max = float(relative.max())
                relative_maximum = (
                    block_max if relative_maximum is None else max(relative_maximum, block_max)
                )
        if (floating or temporal) and block_count:
            with np.errstate(over="ignore", invalid="ignore"):
                before, after = left[different], right[different]
                if temporal:
                    delta = np.abs((before - after) / np.timedelta64(1, "s"))
                else:
                    delta = np.abs(before.astype("float64") - after)
            delta = delta[~np.isnan(delta)]
            if delta.size:
                block_max = float(delta.max())
                maximum = block_max if maximum is None else max(maximum, block_max)

    result = {"equal": count == 0}
    if count:
        result["different_elements"] = count
        if floating or temporal:
            # Keep the report valid JSON even for infinite differences.
            result["max_absolute_difference"] = _json_attribute(maximum)
            if temporal:
                result["difference_unit"] = "seconds"
    if floating:
        result.update(
            finite_nan_transitions=transitions,
            reference_infinities=left_inf,
            candidate_infinities=right_inf,
            max_relative_difference=_json_attribute(relative_maximum),
        )
        if not count:
            result["max_absolute_difference"] = None if relative_maximum is None else 0.0
    if temporal:
        result["nat_transitions"] = transitions
    if tolerance is not None:
        result["within_tolerance"] = (
            within and not (transitions or left_inf or right_inf) if floating else count == 0
        )
    return result


def _layout(variable: xr.Variable) -> dict:
    return {"dimensions": list(variable.dims), "shape": list(variable.shape),
            "dtype": str(variable.dtype)}


def _json_attribute(value):
    """Convert NetCDF attribute values to strict JSON."""
    if isinstance(value, np.ndarray):
        return _json_attribute(value.tolist())
    if isinstance(value, np.generic):
        return _json_attribute(value.item())
    if isinstance(value, list):
        return [_json_attribute(item) for item in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="backslashreplace")
    if isinstance(value, float) and not math.isfinite(value):
        return {math.inf: "Infinity", -math.inf: "-Infinity"}.get(value, "NaN")
    return value


def _compare_attributes(reference: dict, candidate: dict) -> dict:
    differences = {}
    for name in sorted(reference.keys() | candidate.keys()):
        dtypes = {}
        if name in reference and name in candidate:
            left, right = np.asarray(reference[name]), np.asarray(candidate[name])
            # NumPy infers the string width from the value returned by the backend.
            same_text_kind = left.dtype.kind == right.dtype.kind and left.dtype.kind in "SU"
            if left.dtype != right.dtype and not same_text_kind:
                dtypes = {"reference_dtype": str(left.dtype), "candidate_dtype": str(right.dtype)}
            elif left.shape == right.shape and not np.any(_different(left, right)):
                continue
        differences[name] = {
            side: _json_attribute(attrs[name])
            for side, attrs in (("reference", reference), ("candidate", candidate))
            if name in attrs
        }
        differences[name].update(dtypes)
    return differences


def _stored_attributes(path: Path) -> dict:
    """Read attributes as written, including those xarray moves during CF decoding."""
    with xr.open_dataset(path, engine="h5netcdf", decode_cf=False) as stored:
        return {name: var.attrs for name, var in stored.variables.items()}


def _compare_file(
    reference_path: Path, candidate_path: Path, kind: str, tolerances: dict, used: set[str]
) -> dict:
    ref_attrs, cand_attrs = map(_stored_attributes, (reference_path, candidate_path))
    options = {
        "engine": "h5netcdf", "decode_times": True, "decode_timedelta": False, "cache": False,
    }
    with (
        xr.open_dataset(reference_path, **options) as reference,
        xr.open_dataset(candidate_path, **options) as candidate,
    ):
        dimensions = {
            name: {"reference": reference.sizes.get(name), "candidate": candidate.sizes.get(name)}
            for name in sorted(reference.sizes.keys() | candidate.sizes.keys())
            if reference.sizes.get(name) != candidate.sizes.get(name)
        }
        ref_coords, cand_coords = set(reference.coords), set(candidate.coords)
        ref_vars, cand_vars = set(reference.data_vars), set(candidate.data_vars)
        common_coords = ref_coords & cand_coords
        common_vars = ref_vars & cand_vars
        coordinates = {}
        coordinate_values = {}
        layouts = {}
        content = {}
        not_applied = {}
        within = not dimensions and ref_coords == cand_coords and ref_vars == cand_vars
        for name in sorted(reference.variables.keys() | candidate.variables.keys()):
            scoped = f"{kind}/{name}"
            key = scoped if scoped in tolerances else name
            tolerance = tolerances.get(key)
            if name not in common_coords and name not in common_vars:
                if tolerance is not None:
                    not_applied[name] = {"key": key, "reason": "missing or changed coordinate role"}
                continue
            left, right = reference.variables[name], candidate.variables[name]
            before, after = _layout(left), _layout(right)
            kinds = {left.dtype.kind, right.dtype.kind}
            is_coordinate = name in common_coords
            changes = coordinates if is_coordinate else layouts
            if before != after:
                changes[name] = {"reference": before, "candidate": after}
                if len(kinds) > 1:
                    changes[name]["kind_mismatch"] = True
            reason = None
            if left.dims != right.dims or left.shape != right.shape:
                reason = "dimensions or shape differ"
            elif len(kinds) > 1 and not kinds <= NUMERIC_KINDS:
                reason = "incompatible dtype kinds"
            if reason is not None:
                within = False
                if tolerance is not None:
                    not_applied[name] = {"key": key, "reason": reason}
                continue

            comparison = _compare_values(left, right, tolerance=tolerance)
            if tolerance is not None:
                used.add(key)
            within &= comparison.get("within_tolerance", comparison["equal"])
            if is_coordinate:
                if not comparison["equal"]:
                    coordinates.setdefault(name, {}).update(
                        equal=False, different_elements=comparison["different_elements"]
                    )
                if kinds in ({"f"}, {"m"}, {"M"}) or tolerance is not None:
                    coordinate_values[name] = comparison
            else:
                content[name] = comparison

        attributes = {
            name: diff
            for name in sorted(reference.variables.keys() & candidate.variables.keys())
            if (diff := _compare_attributes(ref_attrs[name], cand_attrs[name]))
        }

        return {
            "structure": {
                "dimensions": dimensions,
                "coordinates": {
                    "only_in_reference": sorted(ref_coords - cand_coords),
                    "only_in_candidate": sorted(cand_coords - ref_coords),
                    "changed": coordinates,
                    "numeric_comparison": coordinate_values,
                    "changed_attributes": {
                        name: attributes[name] for name in sorted(common_coords & attributes.keys())
                    },
                },
                "variables": {
                    "only_in_reference": sorted(ref_vars - cand_vars),
                    "only_in_candidate": sorted(cand_vars - ref_vars),
                    "changed_layout": layouts,
                    "changed_attributes": {
                        name: attributes[name] for name in sorted(attributes.keys() - common_coords)
                    },
                },
            },
            "scientific_content": content,
            "schema_and_provenance": _compare_attributes(reference.attrs, candidate.attrs),
            "tolerance_not_applied": not_applied,
            "within_tolerance": within,
        }


def compare_products(reference: Path, candidate: Path, tolerances: dict | None = None) -> dict:
    """Compare two directories, opening one NetCDF pair at a time."""
    ref_files = {
        path.name for path in reference.iterdir() if path.suffix == ".nc" and path.is_file()
    }
    cand_files = {
        path.name for path in candidate.iterdir() if path.suffix == ".nc" and path.is_file()
    }
    products = {}
    used = set()
    tolerances = tolerances or {}
    for name in sorted(ref_files & cand_files):
        suffix = Path(name).stem.rsplit("_", 1)[-1]
        kind = suffix if suffix in PRODUCT_TYPES else "other"
        products.setdefault(kind, {})[name] = _compare_file(
            reference / name, candidate / name, kind, tolerances, used
        )

    unused = sorted(tolerances.keys() - used)
    return {
        "files_only_in_reference": sorted(ref_files - cand_files),
        "files_only_in_candidate": sorted(cand_files - ref_files),
        "products": products,
        "unused_tolerances": unused,
        "within_tolerance": not unused and ref_files == cand_files and all(
            report["within_tolerance"] for files in products.values() for report in files.values()
        ),
    }


def _read_tolerances(path: Path) -> dict:
    """Read finite nonnegative absolute and relative bounds by variable or product."""
    tolerances = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(tolerances, dict):
        raise ValueError("tolerances must be a JSON object")
    for name, bounds in tolerances.items():
        if not isinstance(bounds, dict) or bounds.keys() != {"abs", "rel"} or not all(
            type(value) in (int, float) and math.isfinite(value) and value >= 0
            for value in bounds.values()
        ):
            raise ValueError(f"{name}: expected finite nonnegative abs and rel tolerances")
    return tolerances


def main() -> int:
    """Write the comparison to the requested JSON file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tolerances", type=Path, help="JSON bounds by variable or product/name")
    parser.add_argument("--fail-on-tolerance", action="store_true",
                        help="return status 1 if the report is outside tolerance")
    args = parser.parse_args()
    for directory in (args.reference, args.candidate):
        if not directory.is_dir():
            parser.error(f"not a directory: {directory}")
    try:
        tolerances = _read_tolerances(args.tolerances) if args.tolerances else None
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    report = compare_products(args.reference, args.candidate, tolerances)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return int(args.fail_on_tolerance and not report["within_tolerance"])


if __name__ == "__main__":
    raise SystemExit(main())
