# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""_report.lineage_catalog_status: export the tracked catalog, count both populations."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

import xhw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from _report import lineage_catalog_status  # noqa: E402
from synthetic_data import synthetic_inputs  # noqa: E402


@pytest.fixture(scope="module")
def graph_and_mask():
    """Split/merge case tracked with a six-day minimum.

    Its five components last 13, 13, 15, 5 and 5 days, so three are qualified and the two
    five-day diagonal patches stay in the graph as excluded components.
    """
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
    recipe = xhw.SpatialRecipe(
        input_layer="event_membership",
        steps=(
            xhw.RecipeStep.segment(min_area=xhw.MinArea.none()),
            xhw.RecipeStep.track(min_overlap=0.1, max_gap_days=0, min_duration_days=6),
        ),
    )
    objects = xhw.build_objects(mask, recipe=recipe)
    return xhw.build_lineage(objects, field=mask.intensity(), weighted=True), mask


def test_qualified_and_excluded_components_are_counted_and_the_catalog_checked(
    graph_and_mask, capsys, monkeypatch
):
    graph, mask = graph_and_mask
    durations = graph.dataset["event_duration_days"].values.tolist()
    qualified = graph.dataset["event_qualified"].values
    assert sorted(durations) == [5, 5, 13, 13, 15]
    assert int(qualified.sum()) == 3 and int((~qualified).sum()) == 2

    checked = []
    check = xhw.LineageGraph.check_catalog

    def spy(self, catalog):
        checked.append(catalog)
        return check(self, catalog)

    monkeypatch.setattr(xhw.LineageGraph, "check_catalog", spy)
    status = lineage_catalog_status(graph, mask)

    assert status == {
        "status": "built and checked in memory",
        "catalogued_events": 3,
        "short_components": 2,
    }
    # the catalog the helper exported is the one it checked: the three qualified components
    assert len(checked) == 1
    assert checked[0].dataset["event_id"].values.tolist() == [1, 2, 3]
    assert graph.dataset["event_number"].values[qualified].tolist() == [1, 2, 3]
    assert "2 graph components are shorter than the 6-day track minimum" in capsys.readouterr().out


def test_the_real_export_rejection_is_never_swallowed(graph_and_mask):
    """The 0.0.1 helper turned this rejection into a status; it must now propagate.

    The mask and the graph are moved together to a definition with a 14-day minimum, so the
    qualified 13-day components fall below it and xHW's own exporter refuses them.
    """
    graph, mask = graph_and_mask
    longer = replace(mask.definition, min_duration_days=14)
    mask14 = replace(mask, definition=longer)
    graph14 = replace(graph, definition_id=longer.spec_id)
    with pytest.raises(xhw.InvariantError, match="shorter than min_duration_days"):
        lineage_catalog_status(graph14, mask14)


def test_a_failing_catalog_check_propagates(graph_and_mask, monkeypatch):
    graph, mask = graph_and_mask

    def reject(self, _catalog):
        raise xhw.InvariantError("catalog does not match the graph")

    monkeypatch.setattr(xhw.LineageGraph, "check_catalog", reject)
    with pytest.raises(xhw.InvariantError, match="does not match"):
        lineage_catalog_status(graph, mask)
