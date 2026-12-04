# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Registered real inputs: open them, check them against their manifests, say where they came from.

Each loader returns the data and its `xhw.SourceRef`, nothing else: the grid, the definition,
the baseline and the recipe are declared in the case script, so that every scientific choice is
written where it is used. The exception is `load_resolution_study`, which returns the three arms
of the OSTIA study and the paths of its two files; `ostia_peru.analyse` builds each arm's source.

A file is accepted only if its bytes or its stored content match the manifest in ``sources/``;
nothing is downloaded, and all arrays are loaded eagerly.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import xarray as xr
from content_hash import content_sha256
from synthetic_data import add_area

import xhw

MANIFESTS = Path(__file__).parent / "sources"
# Every registered file accepted in this process, in order: what a run actually read.
_READ: list[dict] = []


def inputs_read() -> list[dict]:
    """The registered files accepted so far in this process: name, SHA-256 and how they matched.

    The run report records this list, so it names the files actually read (for example the
    compressed test dataset) and not only the original download a manifest describes.
    """
    return [dict(entry) for entry in _READ]


def _accepted(path: Path, digest: str, matched: str, registered_as: str) -> Path:
    entry = {
        "file": path.name,
        "sha256": digest,
        "matched": matched,
        "registered_as": registered_as,
    }
    if entry not in _READ:
        _READ.append(entry)
    return path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def record(name: str) -> dict:
    return json.loads((MANIFESTS / f"{name}.json").read_text(encoding="utf-8"))


def checked_file(data_dir: Path, name: str, expected: str, content: str | None = None) -> Path:
    """A registered input: identical bytes, or the same stored content (e.g. recompressed)."""
    path = data_dir / name
    if not path.is_file():
        raise FileNotFoundError(
            f"Required input {name!r} is absent. Supply --data-dir or XHW_DATA_DIR; "
            "see the README. Analysis never downloads data automatically."
        )
    digest = sha256(path)
    if digest == expected:
        return _accepted(path, digest, "identical bytes", name)
    if content is None or content_sha256(path) != content:
        raise ValueError(
            f"SHA-256 mismatch for {name!r}; use the registered input or register "
            "a new source explicitly. Do not relabel it as this reproduced case."
        )
    return _accepted(path, digest, "same content", name)


def checked_test_dataset(data_dir: Path, key: str) -> Path:
    """A compressed test dataset, accepted if its bytes or its stored content match the manifest."""
    entry = record("test_datasets")["datasets"][key]
    path = data_dir / entry["file"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Test dataset {entry['file']!r} is absent. Supply --data-dir with the compressed "
            "test datasets (see the README). Analysis never downloads data automatically."
        )
    digest = sha256(path)
    if digest == entry["sha256"]:
        return _accepted(path, digest, "identical bytes", f"test_datasets:{key}")
    if content_sha256(path) != entry["content_sha256"]:
        raise ValueError(
            f"{entry['file']!r} matches neither the registered bytes nor the registered content; "
            "do not relabel it as this test dataset."
        )
    return _accepted(path, digest, "same content", f"test_datasets:{key}")


def open_loaded(path: Path) -> xr.Dataset:
    try:
        import h5netcdf  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "NetCDF tutorials need examples/requirements.txt (h5netcdf[h5py])."
        ) from exc
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        return opened.load()


# ---------------------------------------------------------------- OISST


def oisst_source(key: str) -> xhw.SourceRef:
    """Where a registered OISST box (`sources/<key>.json`) came from."""
    rec = record(key)
    return xhw.SourceRef(
        dataset_id=rec["dataset_id"],
        variable="sst",
        accessed=rec["accessed"],
        product_status="final",
        version=rec["version"],
        checksum="sha256:" + rec["sha256"],
    )


def _load_oisst_box(data_dir: Path, key: str):
    rec = record(key)
    if (data_dir / rec["file"]).is_file():
        path = checked_file(data_dir, rec["file"], rec["sha256"], rec.get("content_sha256"))
    else:  # the compressed copy has the same stored content under another name
        path = checked_test_dataset(data_dir, key)
    ds = open_loaded(path)
    ds = add_area(ds, "lat", "lon", 0.25)
    ds["domain_mask"] = ds["sst"].notnull().any("time")
    return ds, oisst_source(key)


def load_oisst(data_dir: Path):
    """OISST off Peru, 12S-4S and 82W-77W, 0.25 degree: (dataset, source)."""
    return _load_oisst_box(data_dir, "oisst")


def load_oisst_equatorial(data_dir: Path):
    """OISST over the equatorial Pacific (Nino 3.4 box), 5S-5N and 170W-120W: (dataset, source)."""
    return _load_oisst_box(data_dir, "oisst_equatorial")


# ---------------------------------------------------------------- ERA5


def era5_source() -> xhw.SourceRef:
    rec = record("era5")
    return xhw.SourceRef(
        dataset_id=rec["dataset_id"],
        variable="mx2t,mn2t",
        accessed=rec["accessed"],
        product_status="final",
        checksum="sha256:" + rec["sha256"],
    )


def load_era5(data_dir: Path):
    """Daily local-day TX/TN off and over Peru, with land and ocean masks: (dataset, source)."""
    rec = record("era5")
    ds = open_loaded(checked_file(data_dir, rec["file"], rec["sha256"], rec.get("content_sha256")))
    ds = add_area(ds, "latitude", "longitude", 0.25)
    land = ds["lsm"] >= 0.5
    ds["land_mask"] = land & ds["tx"].notnull().any("time")
    ds["ocean_mask"] = ~land & ds["tx"].notnull().any("time")
    return ds, era5_source()


def _hourly_era5_path(data_dir: Path) -> Path:
    """The registered 2023 hourly file if present, else the shipped four-day sample."""
    rec = record("era5")
    original = data_dir / "era5_peru_hourly" / "2023.nc"
    if original.is_file():
        return checked_file(
            data_dir / "era5_peru_hourly",
            "2023.nc",
            rec["hourly_files_sha256"]["2023.nc"],
        )
    return checked_test_dataset(data_dir, "era5_hourly_sample")


def hourly_era5_input(data_dir: Path) -> dict:
    """Which hourly file `hourly_era5` reads, its SHA-256, and the annual file it comes from."""
    path = _hourly_era5_path(data_dir)
    return {
        "file": path.name,
        "sha256": sha256(path),
        "annual_origin": "2023.nc",
        "annual_origin_sha256": record("era5")["hourly_files_sha256"]["2023.nc"],
    }


def hourly_era5(data_dir: Path) -> xr.Dataset:
    """Four hourly days (2023-03-01..04): from the registered file, else the shipped sample."""
    path = _hourly_era5_path(data_dir)
    # Only four days are materialized to explain the aggregation, with complete interior days.
    with xr.open_dataset(path, engine="h5netcdf") as opened:
        time_dim = "valid_time" if "valid_time" in opened.dims else "time"
        sub = (
            opened[["mx2t", "mn2t", "t2m"]]
            .sel({time_dim: slice("2023-03-01", "2023-03-04")})
            .load()
        )
    return sub.rename({time_dim: "time"}) if time_dim != "time" else sub


# ---------------------------------------------------------------- GLORYS


def level_thickness(depth: np.ndarray) -> np.ndarray:
    interfaces = np.concatenate(([0.0], (depth[:-1] + depth[1:]) / 2))
    bottom = depth[-1] + (depth[-1] - interfaces[-1])
    return np.diff(np.append(interfaces, bottom))


def _glorys_thetao(data_dir: Path, rec: dict) -> xr.DataArray:
    """The retained voxels as float32: from the 31 registered files, else the decimated dataset."""
    folder = data_dir / "glorys12v1_peru"
    if all((folder / name).is_file() for name in rec["files"]):
        pieces = []
        for name, entry in rec["files"].items():
            path = checked_file(folder, name, entry["sha256"])
            with xr.open_dataset(path, engine="h5netcdf") as opened:
                pieces.append(
                    opened["thetao"]
                    .isel(
                        depth=rec["decimation"]["levels"],
                        latitude=slice(None, None, 8),
                        longitude=slice(None, None, 8),
                    )
                    .load()
                    .astype("float32")
                )
        return xr.concat(pieces, dim="time")
    return open_loaded(checked_test_dataset(data_dir, "glorys_decimated"))["thetao"].astype(
        "float32"
    )


def glorys_source() -> xhw.SourceRef:
    rec = record("glorys")
    digest = hashlib.sha256(json.dumps(rec["files"], sort_keys=True).encode()).hexdigest()
    return xhw.SourceRef(
        dataset_id=rec["dataset_id"],
        variable="thetao",
        accessed=rec["accessed"],
        product_status="final",
        version="GLORYS12V1 reanalysis",
        checksum="sha256:" + digest,
    )


def load_glorys(data_dir: Path):
    """GLORYS12V1 `thetao` off Peru, every 8th cell and 12 retained levels: (dataset, source).

    The dataset carries the cell area (`cell_area`, m2), the approximate thickness of each
    retained level (`dz`, m, from midpoints between retained depths) and the ocean voxels
    (`domain_mask`).
    """
    rec = record("glorys")
    thetao = _glorys_thetao(data_dir, rec)
    thetao.attrs = {"units": "degC", "standard_name": "sea_water_potential_temperature"}
    ds = add_area(thetao.to_dataset(), "latitude", "longitude", 8 / 12)
    ds["depth"].attrs = {"units": "m", "positive": "down"}
    ds["dz"] = ("depth", level_thickness(ds["depth"].values), {"units": "m"})
    ds["domain_mask"] = ds["thetao"].isel(time=0).notnull()
    assert bool((ds["thetao"].notnull().any("time") == ds["domain_mask"]).all())
    return ds, glorys_source()


# ---------------------------------------------------------------- OSTIA versus OISST


def _surface_arm(sst: xr.DataArray, step: float) -> xr.Dataset:
    ds = sst.rename("sst").to_dataset()
    ds["sst"].attrs = {"units": "degC"}
    ds = add_area(ds, "lat", "lon", step)
    ds["domain_mask"] = ds["sst"].notnull().any("time")
    return ds


def load_resolution_study(data_dir: Path, min_ocean_subcells: int = 13):
    """The three arms of the OISST/OSTIA resolution study on one 32 x 20 box (degC).

    ``oisst``: NOAA OISST at 0.25 degree. ``ostia_coarse``: OSTIA averaged over the 5 x 5
    sub-cells of every OISST cell, an ocean cell needing at least `min_ocean_subcells` of 25
    valid ones (13 = a majority). ``ostia_fine``: OSTIA at its native 0.05 degree. OSTIA is
    decoded from its stored integers as exact hundredths of a degree (scale 0.01, offset
    273.15 K), so no float32 rounding enters the comparison.
    """
    oisst_path = checked_test_dataset(data_dir, "oisst")
    ostia_path = checked_test_dataset(data_dir, "ostia")
    oisst = open_loaded(oisst_path)["sst"]
    # OISST stamps are at 12:00 and OSTIA's at 00:00: compare them by calendar day.
    oisst = oisst.assign_coords(time=oisst["time"].dt.floor("D").values)
    with xr.open_dataset(ostia_path, engine="h5netcdf") as decoded:
        coords = decoded[["latitude", "longitude", "time"]].load()
    with xr.open_dataset(
        ostia_path,
        engine="h5netcdf",
        decode_cf=False,
        mask_and_scale=False,
        decode_times=False,
    ) as raw:
        attrs = raw["analysed_sst"].attrs
        ints = raw["analysed_sst"].values
    assert abs(float(attrs["scale_factor"]) - 0.01) < 1e-6
    assert abs(float(attrs["add_offset"]) - 273.15) < 1e-4
    celsius = np.where(ints == attrs["_FillValue"], np.nan, ints.astype("float64") * 0.01)
    fine = xr.DataArray(
        celsius,
        dims=("time", "lat", "lon"),
        coords={
            "time": coords["time"].values,
            "lat": coords["latitude"].values.astype("float64"),
            "lon": coords["longitude"].values.astype("float64"),
        },
    )
    valid = fine.notnull().coarsen(lat=5, lon=5).sum()
    coarse = fine.coarsen(lat=5, lon=5).mean().where(valid >= min_ocean_subcells)
    for name in ("lat", "lon"):
        assert float(abs(coarse[name].values - oisst[name].values).max()) < 1e-4, name
    coarse = coarse.assign_coords(lat=oisst["lat"].values, lon=oisst["lon"].values)
    assert (coarse["time"].values == oisst["time"].values).all(), "calendar days differ"
    arms = {
        "oisst": _surface_arm(oisst, 0.25),
        "ostia_coarse": _surface_arm(coarse, 0.25),
        "ostia_fine": _surface_arm(fine, 0.05),
    }
    paths = {"oisst": oisst_path, "ostia": ostia_path}
    return arms, paths
