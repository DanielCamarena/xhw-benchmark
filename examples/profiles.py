# Copyright 2026 Daniel Camarena
# SPDX-License-Identifier: Apache-2.0

"""Example factories for the four xHW contracts: read them, adapt them, or write your own.

Copied unchanged from ``examples/profiles.py`` of xHW v0.1.1
(https://github.com/DanielCamarena/xhw/blob/v0.1.1/examples/profiles.py). The cases of this
project call these factories with their own product, resolution, reference and recipe, so
every value they use is written in the case script.

xHW needs no profile: an analysis declares its grid, source, definition and baseline in full,
so that every scientific decision is recorded with the product. These functions only group the
contracts used by the tutorials so that they are not typed out every time. They are example
code, not library defaults: this file is not installed with xHW and its values do not change
with xHW releases. Each function shows the complete contract it builds; the fields a user
decides are its arguments, and anything else can be changed in your own code.

    from profiles import fixed_baseline, marine_definition, surface_grid

    grid = surface_grid(product="NOAA OISST v2.1", resolution="0.25 degree")
    definition = marine_definition()                      # Hobday et al. (2016): P90, 5 days, gap 2
    baseline = fixed_baseline(source, "1991-01-01", "2020-12-31")
"""

from __future__ import annotations

import xhw


def surface_grid(
    *,
    product: str,
    resolution: str,
    lat: str = "lat",
    lon: str = "lon",
    domain: str = "ocean",
    domain_mask: str = "domain_mask",
    area: str = "cell_area",
) -> xhw.GridSpec:
    """A daily surface grid with `lat` and `lon` as both dimensions and coordinates.

    Fits a regular grid like OISST: time dimension ``time`` (standard calendar, one value per
    day), cell area in m2 in the variable `area`, and a static boolean `domain_mask` over
    (`lat`, `lon`). `product` and `resolution` describe your data and are recorded with every
    product. Other grids (for example ``y/x`` dimensions with 2-D latitude and longitude) need a
    `GridSpec` written out; check either with ``grid.check(ds)``.
    """
    return xhw.GridSpec(
        support="surface",
        topology="structured",
        time_dim="time",
        spatial_dims=(lat, lon),
        coords=xhw.CoordRoles(lat=lat, lon=lon),
        calendar="standard",
        frequency="1D",
        time_axes="single",
        periodic_x=False,
        cell_measure=xhw.CellMeasure(kind="area", var=area, units="m2"),
        vertical=None,
        domain=domain,
        domain_mask=domain_mask,
        domain_fraction=None,
        native=xhw.NativeGrid(product=product, resolution=resolution, is_native=True),
    )


def point_grid(
    *,
    product: str,
    resolution: str = "point",
    lat: str = "lat",
    lon: str = "lon",
    domain: str = "ocean",
    domain_mask: str = "domain_mask",
) -> xhw.GridSpec:
    """A daily series at one location: scalar `lat` and `lon` coordinates, no cell measure."""
    return xhw.GridSpec(
        support="point",
        topology="none",
        time_dim="time",
        spatial_dims=(),
        coords=xhw.CoordRoles(lat=lat, lon=lon),
        calendar="standard",
        frequency="1D",
        time_axes="single",
        periodic_x=False,
        cell_measure=xhw.CellMeasure(kind="none"),
        vertical=None,
        domain=domain,
        domain_mask=domain_mask,
        domain_fraction=None,
        native=xhw.NativeGrid(product=product, resolution=resolution, is_native=True),
    )


def marine_definition(
    *,
    cold: bool = False,
    percentile: float | None = None,
    min_duration_days: int = 5,
    max_gap_days: int = 2,
    variable: str = "sea_surface_temperature",
) -> xhw.DefinitionSpec:
    """Marine heatwave (Hobday et al. 2016) or, with ``cold=True``, cold spell (Schlegel et al.
    2021): a day exceeds the percentile of its day of the year, runs of at least
    `min_duration_days` qualify, and qualified runs separated by up to `max_gap_days` join.

    `percentile` defaults to 90 for heat and 10 for cold. Changing it, the duration or the gap
    gives a different definition (another `spec_id`), still labelled with the profile name.
    """
    if percentile is None:
        percentile = 10.0 if cold else 90.0
    return xhw.DefinitionSpec(
        profile="schlegel2021" if cold else "hobday2016",
        phenomenon="mcs" if cold else "mhw",
        variable=variable,
        combination="single",
        daily_statistic="native",
        day_definition="native",
        tail="lower" if cold else "upper",
        comparator="<" if cold else ">",
        threshold_kind="percentile",
        percentile=float(percentile),
        absolute_threshold=None,
        min_duration_days=min_duration_days,
        max_gap_days=max_gap_days,
        join_rule="qualify_then_join",
        missing_policy="as_non_exceedance",
        season_months=None,
        category_scheme="schlegel2021" if cold else "hobday2018",
    )


def fixed_baseline(
    source: xhw.SourceRef,
    start: str = "1991-01-01",
    end: str = "2020-12-31",
    *,
    atmospheric: bool = False,
    min_samples: int | None = None,
) -> xhw.BaselineSpec:
    """Fixed day-of-year climatology over the reference period [`start`, `end`].

    Marine: an 11-day window around each day of the year, 31-day smoothing, Hyndman-Fan type 7
    percentile. Atmospheric: a 15-day window, no smoothing, type 8. `min_samples` is the minimum
    number of valid values per window; by default 264 (marine) or 360 (atmospheric), which is
    80% of a 30-year reference period. Give it explicitly for any other reference period.
    """
    if min_samples is None:
        min_samples = 360 if atmospheric else 264
    return xhw.BaselineSpec(
        method="fixed_climatology",
        computed_on="temperature",
        reference_period=(start, end),
        source=source,
        doy_window_days=15 if atmospheric else 11,
        smoothing_window_days=None if atmospheric else 31,
        percentile_estimator="hyndman_fan_8" if atmospheric else "hyndman_fan_7",
        leap_day_policy="hobday_366_interp",
        min_samples=min_samples,
        fit_mode="retrospective",
        available_until=None,
        in_base_correction="none",
    )


def era5_profiles() -> dict:
    common = dict(
        phenomenon="ahw",
        day_definition="offset:-05:00",
        tail="upper",
        comparator=">",
        threshold_kind="percentile",
        absolute_threshold=None,
        min_duration_days=3,
        max_gap_days=0,
        join_rule="qualify_then_join",
        missing_policy="as_non_exceedance",
        season_months=None,
        category_scheme=None,
    )
    result = {}
    for variable, statistic in (("tx", "max"), ("tn", "min")):
        result[f"{variable.upper()}90"] = (
            xhw.DefinitionSpec(
                profile=f"perkins2013_{variable}90",
                variable=f"{variable}_daily",
                combination="single",
                daily_statistic=statistic,
                percentile=90.0,
                **common,
            ),
            variable,
        )
    for lag in (0, 1):
        result[f"TX+TN lag {lag}"] = (
            xhw.DefinitionSpec(
                profile="xhw_txtn90" if lag == 0 else "xhw_tx_then_tn90",
                variable="tx_daily&tn_daily",
                combination="and_daily",
                daily_statistic="native",
                percentile=None,
                components=(
                    xhw.DailyComponent(
                        variable="tx_daily",
                        daily_statistic="max",
                        percentile=90.0,
                        lag_days=0,
                    ),
                    xhw.DailyComponent(
                        variable="tn_daily",
                        daily_statistic="min",
                        percentile=90.0,
                        lag_days=lag,
                    ),
                ),
                **common,
            ),
            ("tx", "tn"),
        )
    return result


def example_profiles():
    """Return fresh, inspectable definitions using the existing publication API.

    Atmospheric examples use offset:-05:00 and daily TX/TN. Reference periods,
    units, grid and baseline remain separate explicit configurations.
    """
    air = era5_profiles()
    return {
        "mhw": marine_definition(),
        "mcs": marine_definition(cold=True),
        "ahw_tx90": air["TX90"][0],
        "ahw_tn90": air["TN90"][0],
        "ahw_txtn90": air["TX+TN lag 0"][0],
        "ahw_tx_then_tn90": air["TX+TN lag 1"][0],
    }
