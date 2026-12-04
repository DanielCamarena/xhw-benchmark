# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Registered OISST Peru case: MHW/MCS, fixed versus detrended, objects and genealogy."""

from dataclasses import replace
from pathlib import Path

from _report import (
    arguments,
    export_products,
    lineage_catalog_status,
    spatial_summary,
    temporal_summary,
    write_products_manifest,
    write_report,
)
from plotting import (
    frequency_figure,
    genealogy_figure,
    largest_event,
    metrics_figure,
    sequence_figure,
    series_figure,
)
from profiles import fixed_baseline, marine_definition, surface_grid
from real_data import load_oisst, oisst_source

import xhw

# %% The contracts of this case, written in full (profiles.py builds them; nothing is a default)
SOURCE = oisst_source("oisst")  # registered file, its version and SHA-256 (sources/oisst.json)
GRID = surface_grid(product="NOAA OISST v2.1 AVHRR-only", resolution="0.25 degree")
MHW = marine_definition()  # Hobday et al. (2016): > P90 for >= 5 days, gaps <= 2 days joined
MCS = marine_definition(cold=True)  # Schlegel et al. (2021): < P10, same duration and gap
BASELINE = fixed_baseline(SOURCE, "1991-01-01", "2020-12-31", min_samples=264)
RECIPE = xhw.SpatialRecipe(
    input_layer="event_membership",
    steps=(
        xhw.RecipeStep.segment(
            footprint=xhw.Footprint.connected(1),
            # recipe of data-v1: patches of at least 5% of the ocean area (default of xHW 0.0.1)
            min_area=xhw.MinArea(kind="domain_fraction", value=5.0),
        ),
        xhw.RecipeStep.track(
            min_overlap=0.0,
            max_gap_days=0,
            min_duration_days=5,
            # the linking rules of xHW 0.0.1 and 0.1.1, written out (same recipe_id)
            link_measure="overlap_smaller",
            dominance_measure="overlap_smaller",
            tie_rule="lowest_id",
            branch_rule="inherit",
        ),
    ),
)
# Only for the comparison below: the minimum area that xHW 0.1.1 proposes by default, 4 cells
# whatever the size of the domain. The products of this case keep RECIPE.
MIN_AREAS = {
    "5% of the ocean area (data-v1, default of xHW 0.0.1)": xhw.MinArea(
        kind="domain_fraction", value=5.0
    ),
    "4 cells (default of xHW 0.1.1)": xhw.MinArea(kind="cells", value=4.0),
}


def count_patches(mask, min_area) -> dict:
    """Daily patches of `mask` kept by `min_area`, before tracking and its duration filter.

    The segmentation step of RECIPE with another minimum area: face-connected patches of event
    membership on valid cell-days, each kept if its area (summed `cell_area`) passes the filter.
    Returns the id of that segmentation-only recipe, the daily patches and their cell-days.
    """
    segment = replace(RECIPE.steps[0], min_area=min_area)
    recipe = xhw.SpatialRecipe(input_layer=RECIPE.input_layer, steps=(segment,))
    patches = xhw.build_objects(mask, recipe=recipe)
    return {
        "segmentation_recipe_id": recipe.spec_id,
        "daily_patches": int(patches.dataset.sizes["object"]),
        "patch_cell_days": int((patches.dataset["label"] > 0).sum()),
    }


def min_area_comparison(mask) -> dict:
    """`count_patches` under each minimum area of `MIN_AREAS`, on the same mask.

    `full_recipe_id` is the recipe with tracking that each filter would give: for the 5% filter
    it is RECIPE, the one of the products.
    """
    result = {}
    for label, min_area in MIN_AREAS.items():
        segment = replace(RECIPE.steps[0], min_area=min_area)
        full = replace(RECIPE, steps=(segment, *RECIPE.steps[1:]))
        result[label] = count_patches(mask, min_area) | {"full_recipe_id": full.spec_id}
    return result


def run(data_dir: Path, output_dir: Path, products_dir: Path | None = None) -> dict:
    # %% Open and verify the registered daily SST subset
    raw, source = load_oisst(data_dir)
    assert source == SOURCE
    grid, baseline, definition = GRID, BASELINE, MHW
    grid.check(raw)
    print("NOAA OISST v2.1; Peru 1991–2025; reference 1991–2020; registered SHA-256 verified.")
    prepared = xhw.interpolate_gaps(
        raw, variable="sst", grid=grid, max_days=2, max_filled_fraction=0.05
    )

    # %% Marine heatwaves and cold spells use distinct percentile tails
    masks, catalogs, metrics, fits = {}, {}, {}, {}
    for name, detector in (("MHW", MHW), ("MCS", MCS)):
        fitted = xhw.fit_baseline(
            prepared, variable="sst", grid=grid, baseline=baseline, definition=detector
        )
        fitted.check_invariants()
        fits[name] = fitted
        masks[name] = xhw.detect(
            prepared, variable="sst", grid=grid, definition=detector, baseline_result=fitted
        )
        masks[name].check_invariants()
        catalogs[name] = xhw.build_catalog(masks[name], analysis_mode="retrospective")
        catalogs[name].check_against(masks[name])
        metrics[name] = temporal_summary(masks[name], catalogs[name])
    mask = masks["MHW"]
    figure = frequency_figure(masks, output_dir)
    figure = series_figure(
        raw,
        mask,
        variable="sst",
        selection={"lat": 15, "lon": 10},
        period=("2023-02-01", "2023-06-01"),
        output_dir=output_dir,
    )

    # %% Compare the same definition with a retrospective detrended baseline
    # The detrended fit keeps xHW's parameters (degree-1 trend, 3 annual harmonics, at least 3
    # years), as in data-v1; writing them in `params` would give another baseline_id.
    # tests/test_contracts.py fails if xHW changes them.
    dynamic = replace(baseline, method="detrended")
    fitted_dynamic = xhw.fit_baseline(
        prepared, variable="sst", grid=grid, baseline=dynamic, definition=definition
    )
    fitted_dynamic.check_invariants()
    dynamic_mask = xhw.detect(
        prepared, variable="sst", grid=grid, definition=definition, baseline_result=fitted_dynamic
    )
    dynamic_mask.check_invariants()
    dynamic_catalog = xhw.build_catalog(dynamic_mask, analysis_mode="retrospective")
    dynamic_catalog.check_against(dynamic_mask)
    metrics["detrended"] = temporal_summary(dynamic_mask, dynamic_catalog)
    common_valid = mask.dataset.valid & dynamic_mask.dataset.valid
    a, b = mask.dataset.event_membership, dynamic_mask.dataset.event_membership
    union = int(((a | b) & common_valid).sum())
    metrics["fixed_detrended_jaccard"] = (
        float(((a & b) & common_valid).sum()) / union if union else 1.0
    )
    figure = frequency_figure(
        {"Fixed MHW": mask, "Detrended MHW": dynamic_mask}, output_dir, name="baseline_comparison"
    )

    # %% Track event-membership patches; the default recipe would not track
    objects = xhw.build_objects(mask, recipe=RECIPE, analysis_mode="retrospective")
    objects.check_invariants()
    objects.check_against(mask)
    figure = sequence_figure(objects, ["2023-03-01", "2023-03-15", "2023-04-01"], output_dir)

    # %% The minimum patch area is a choice: 5% of the ocean area against 4 cells
    metrics["min_area_comparison"] = min_area_comparison(mask)
    for label, counts in metrics["min_area_comparison"].items():
        print(f"{label}: {counts['daily_patches']} daily patches, "
              f"{counts['patch_cell_days']} cell-days")

    # %% Derive branches and spacetime events with area-weighted intensity
    graph = xhw.build_lineage(objects, field=mask.intensity(), weighted=True)
    graph.check_invariants()
    graph.check_against(objects)
    metrics["lineage_catalog_export"] = lineage_catalog_status(graph, mask)
    event = largest_event(graph)
    figure = genealogy_figure(graph, event, output_dir)
    metrics_figure(graph, objects, event, output_dir)
    del figure
    metrics["spatial"] = spatial_summary(objects, graph)
    metrics["largest_size_time_event"] = int(event)

    # %% Preserve the distinction between reproduced output and scientific approval
    if products_dir is not None:
        entries = export_products(
            products_dir,
            "mhw",
            baseline=fits["MHW"],
            mask=mask,
            catalog=catalogs["MHW"],
            objects=objects,
            graph=graph,
        )
        entries |= export_products(
            products_dir, "mcs", baseline=fits["MCS"], mask=masks["MCS"], catalog=catalogs["MCS"]
        )
        entries |= export_products(
            products_dir, "detrended_mhw", mask=dynamic_mask, catalog=dynamic_catalog
        )
        write_products_manifest(products_dir, "oisst_peru", entries)
    report = write_report(
        output_dir,
        "oisst",
        metrics,
        grid=grid,
        baseline=baseline,
        definition=definition,
        recipe=RECIPE,
        graph=graph,
        review=(
            "temporal reference approved; dynamic and spatial summaries pending scientific review"
        ),
        extra={
            "selection": "Peru: latitude -12 to -4; longitude -82 to -77; 1991–2025",
            "dynamic_baseline": dynamic.to_dict(),
            "comparison_denominator": "union of membership on jointly valid cell-days",
            "common_valid_cell_days": int(common_valid.sum()),
            "source_resolution_degrees": 0.25,
        },
    )
    return report


if __name__ == "__main__":
    args = arguments(__doc__)
    run(args.data_dir, args.output_dir, args.products_dir)
