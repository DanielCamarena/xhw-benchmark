# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Input contracts of the real-data cases: missing files, wrong checksums, optional readers."""

from __future__ import annotations

import builtins
import sys
from pathlib import Path

import numpy as np
import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
sys.path.insert(0, str(EXAMPLES))


def test_missing_registered_input_has_reproduction_instructions(tmp_path):
    from real_data import load_oisst

    with pytest.raises(FileNotFoundError, match="--data-dir.*README"):
        load_oisst(tmp_path)


def test_missing_equatorial_input_has_reproduction_instructions(tmp_path):
    from real_data import load_oisst_equatorial

    with pytest.raises(FileNotFoundError, match="--data-dir.*README"):
        load_oisst_equatorial(tmp_path)


def test_equatorial_dataset_matches_its_registration():
    """Skipped when `data/` has no compressed equatorial file (it is a release asset)."""
    from real_data import load_oisst_equatorial, record

    data = EXAMPLES.parent / "data"
    entry = record("test_datasets")["datasets"]["oisst_equatorial"]
    if not (data / entry["file"]).is_file():
        pytest.skip("compressed equatorial dataset not downloaded")
    from oisst_equatorial import GRID, SOURCE

    ds, source = load_oisst_equatorial(data)
    GRID.check(ds)
    assert source == SOURCE
    assert dict(ds.sizes) == {"time": 12784, "lat": 40, "lon": 200}
    assert bool(ds["domain_mask"].all())  # a box of open ocean


def test_wrong_checksum_is_not_silently_registered(tmp_path):
    from real_data import checked_file

    (tmp_path / "input.nc").write_bytes(b"a different input")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        checked_file(tmp_path, "input.nc", "0" * 64)


def test_netcdf_reader_missing_has_an_actionable_error(monkeypatch):
    original = builtins.__import__

    def without_h5netcdf(name, *args, **kwargs):
        if name.split(".")[0] == "h5netcdf":
            raise ImportError("simulated absent optional requirement")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_h5netcdf)
    from real_data import open_loaded

    with pytest.raises(ImportError, match="examples/requirements.txt"):
        open_loaded(Path("unused.nc"))


def test_retained_level_thickness_has_explicit_interfaces():
    from real_data import level_thickness

    # Depths .5, 2, 7 imply interfaces 0, 1.25, 4.5, 9.5 (metres).
    np.testing.assert_allclose(level_thickness(np.array([0.5, 2.0, 7.0])), [1.25, 3.25, 5.0])


def test_hourly_era5_input_names_the_sample_when_the_annual_file_is_absent(tmp_path):
    """The report must cite the hourly file actually read, not the annual file it comes from."""
    from real_data import hourly_era5_input, record

    entry = record("test_datasets")["datasets"]["era5_hourly_sample"]
    source = EXAMPLES.parent / "data" / entry["file"]
    if not source.is_file():
        pytest.skip("hourly ERA5 sample not downloaded")
    (tmp_path / entry["file"]).write_bytes(source.read_bytes())
    used = hourly_era5_input(tmp_path)
    assert used["file"] == entry["file"] and used["sha256"] == entry["sha256"]
    assert used["annual_origin_sha256"] == record("era5")["hourly_files_sha256"]["2023.nc"]
    assert used["sha256"] != used["annual_origin_sha256"]


def test_accepted_inputs_are_listed_for_the_run_report(tmp_path, monkeypatch):
    """A file accepted by bytes is recorded once, with its SHA-256; a rejected one is not."""
    import hashlib

    import real_data
    from _report import _inputs_read

    good = tmp_path / "box.nc"
    good.write_bytes(b"registered bytes")
    digest = hashlib.sha256(b"registered bytes").hexdigest()
    bad = tmp_path / "other.nc"
    bad.write_bytes(b"something else")
    manifest = {
        "datasets": {
            "box": {"file": "box.nc", "sha256": digest, "content_sha256": "unused"},
            "other": {"file": "other.nc", "sha256": "0" * 64, "content_sha256": "unused"},
        }
    }
    monkeypatch.setattr(real_data, "_READ", [])
    monkeypatch.setattr(real_data, "record", lambda name: manifest)
    monkeypatch.setattr(real_data, "content_sha256", lambda path: "different")
    real_data.checked_test_dataset(tmp_path, "box")
    real_data.checked_test_dataset(tmp_path, "box")  # read twice, listed once
    with pytest.raises(ValueError, match="neither the registered bytes"):
        real_data.checked_test_dataset(tmp_path, "other")
    expected = [
        {
            "file": "box.nc",
            "sha256": digest,
            "matched": "identical bytes",
            "registered_as": "test_datasets:box",
        }
    ]
    assert real_data.inputs_read() == expected
    assert _inputs_read() == expected
