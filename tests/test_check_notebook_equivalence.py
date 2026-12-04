# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""tools/check_notebook_equivalence.py: a notebook must write the report of its script."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import check_notebook_equivalence as eq  # noqa: E402


def write(folder: Path, name: str, **changes) -> dict:
    report = {
        "case": name,
        "executed_utc": "2026-12-04T05:00:00+00:00",
        "code": {"example_base_revision": "abc", "example_worktree_dirty": False},
        "metrics": {"events": 3, "spatial": {"tracks": 2}},
    }
    for key, value in changes.items():
        report[key] = value
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "report.json").write_text(json.dumps(report), encoding="utf-8")
    return report


def test_time_and_dirty_checkout_are_ignored(tmp_path):
    write(tmp_path / "oisst", "oisst")
    write(
        tmp_path / "notebooks" / "oisst",
        "oisst",
        executed_utc="2026-12-04T06:00:00+00:00",
        code={"example_base_revision": "abc", "example_worktree_dirty": True},
    )
    result = eq.compare(tmp_path, tmp_path / "notebooks")
    assert result["passed"] and result["cases"]["oisst"]["differences"] == []


def test_a_different_metric_or_revision_fails(tmp_path):
    write(tmp_path / "s" / "oisst", "oisst")
    write(
        tmp_path / "n" / "oisst",
        "oisst",
        code={"example_base_revision": "def", "example_worktree_dirty": False},
        metrics={"events": 4, "spatial": {"tracks": 2}},
    )
    result = eq.compare(tmp_path / "s", tmp_path / "n")
    assert not result["passed"]
    assert result["cases"]["oisst"]["differences"] == [
        "code/example_base_revision: 'abc' != 'def'",
        "metrics/events: 3 != 4",
    ]


def test_a_case_on_one_side_only_fails(tmp_path):
    write(tmp_path / "s" / "oisst", "oisst")
    write(tmp_path / "s" / "era5", "era5")
    write(tmp_path / "n" / "oisst", "oisst")
    result = eq.compare(tmp_path / "s", tmp_path / "n")
    assert not result["passed"]
    assert result["cases"]["era5"] == {"equal": False, "missing": "notebook"}
