# Reproducing the cases

[README](../README.md) · [Tutorials](TUTORIALS.md) · [Data](DATA.md) · [Plotting](PLOTTING.md)

The examples use xHW `0.1.1` and registered regional datasets. They never download
implicitly. Saved notebooks contain static results for reading without the data;
interactive controls need a running Jupyter kernel.

## Installation and analysis

Install xHW from its published tag on GitHub:

```bash
python -m pip install "xhw @ git+https://github.com/DanielCamarena/xhw.git@v0.1.1"
python -m pip install -r examples/requirements-interactive.txt
python -m pip check
python examples/verify_data.py --data-dir data
python examples/oisst_peru.py --data-dir data --output-dir outputs/oisst --products-dir outputs/rerun/oisst_peru
python examples/ostia_peru.py --data-dir data --output-dir outputs/ostia --products-dir outputs/rerun/ostia_resolution
python examples/oisst_equatorial.py --data-dir data --output-dir outputs/equatorial --products-dir outputs/rerun/oisst_equatorial
python examples/era5_peru.py --data-dir data --output-dir outputs/era5 --products-dir outputs/rerun/era5_peru
python examples/glorys_volume.py --data-dir data --output-dir outputs/glorys --products-dir outputs/rerun/glorys_volume
```

If inputs are absent, obtain them separately with `examples/fetch_data.py`; see
[Data](DATA.md). Commands work in PowerShell and POSIX shells. Each script writes
figures, a `report.json` and, when requested, compressed NetCDF products with a
`products_manifest.json`. Write them under `outputs/rerun/<case>`, never under
`products/<case>`: that folder keeps in git the manifest of the `data-v1` products, and the
export rewrites it. xHW 0.1.1 writes these five NetCDF products at schema `0.2`; the
full table of entity versions is in the xHW CHANGELOG. The products of `data-v1` were written
by xHW 0.0.1 (all `0.1`); reading such a file with 0.1.1 is tested here for the lineage graph
only.

## Notebooks and reports

```bash
python examples/execute_notebooks.py --case oisst --data-dir data --output-dir outputs/notebooks
python examples/execute_notebooks.py --data-dir data --output-dir outputs/notebooks
```

The second command runs all six notebooks and additionally requires the separately
registered North Pacific input. The runner uses fresh kernels, updates notebooks in
place and checks format and error outputs. Script reports and saved notebook outputs
retain the actual software versions and parameters of their producing execution.
Do not infer execution metadata from the current installation instructions.

Reports record source/checksum, selection, full Specs, date, Python, software versions,
code fingerprints and scientific-review state. Dataset manifests and file checksums
identify the input. Product manifests identify generated files. Recomputing a result
does not grant scientific approval.

## Checks

```bash
python -m pytest
python -m ruff check examples tests tools
python tools/validate_docs.py
```

The small offline tests cover dataset verification, product export, plotting and
example helpers; they do not download or execute all real-data cases. Analysis scripts
also invoke public baseline, mask, catalog, object and graph validation methods.
A failed check is an error, except the explicitly reported catalog qualification
constraint described below.

## The standard data release

`data-v1` holds six registered input datasets and five archives of derived products. The North
Pacific case is outside it. Each archive packs the `--products-dir` output of one case (OISST
Peru, OSTIA, equatorial OISST, ERA5 and GLORYS), run with xHW 0.0.1, with its
`products_manifest.json`; the maintainer packaged them.

The hashes and sizes of each `products_manifest.json` check that a downloaded `data-v1` file is
intact. A rerun with xHW 0.1.1 writes the products at schema 0.2 and with other provenance, so
its files do not reproduce those hashes; compare it with `data-v1` by content instead, as the next
section shows. The archives themselves are only the transport.

## Compare your products with data-v1

The reference is the [`data-v1` release](https://github.com/DanielCamarena/xhw-benchmark/releases/tag/data-v1),
not the `products/` folder. Download the archive of the case, `products_<case>.zip`
(`products_oisst_peru.zip`, `products_ostia_resolution.zip`, `products_oisst_equatorial.zip`,
`products_era5_peru.zip` or `products_glorys_volume.zip`), and unzip it into
`reference/data-v1/<case>`, so that its NetCDF files and `products_manifest.json` sit directly in
that folder. The candidate is the rerun written above to `outputs/rerun/<case>`. For OISST Peru:

```bash
python tools/check_products.py --products-dir reference/data-v1/oisst_peru
python tools/check_products.py --products-dir outputs/rerun/oisst_peru
python tools/compare_products.py --reference reference/data-v1/oisst_peru --candidate outputs/rerun/oisst_peru --out outputs/oisst_peru_comparison.json
```

**`check_products.py`** checks one folder against its own manifest (the list of files, their sizes
and SHA-256, the total) and against the xHW contracts that apply: daily time axes, no infinities,
catalog invariants and ranges and, for a lineage graph of schema 0.2, event qualification and
the graph against its objects. It prints a JSON report (or writes it with `--out FILE`) and exits
with status 1 if any check fails; a check whose prerequisites are missing reports why it was
skipped. On the reference, the manifest checks prove that the download is intact; its lineage
checks of schema 0.2 are skipped, and reading its other schema 0.1 files with xHW 0.1.1 is not
tested here.

**`compare_products.py`** pairs the NetCDF files of both folders by name, opens one pair at a
time and writes a JSON report to `--out`. Values are compared by position, and without
tolerances every value must be equal. `--tolerances FILE` gives bounds for floating-point
variables, keyed by variable or by `<product>/<variable>` (product: `baseline`, `mask`,
`catalog`, `objects` or `lineage`; the qualified key wins):

```json
{"<variable>": {"abs": 0, "rel": 1e-12}, "baseline/<variable>": {"abs": 1e-9, "rel": 0}}
```

Without a tolerance, a variable or coordinate must be exactly equal. With a tolerance, a
floating-point variable passes if `|candidate - reference| <= abs + rel * |reference|` at every
finite value, with the same NaN positions and no infinities. Coordinate values are compared too
(`structure.coordinates.numeric_comparison`). A tolerance that could not be applied, because the
variable changed role or layout, is listed per file in `tolerance_not_applied`; one that matched
nothing is listed in `unused_tolerances`, which must be empty for the verdict to pass.
`--fail-on-tolerance` makes the exit status 1 whenever `within_tolerance` is false, which is
useful in scripts, for example between two reruns with the same xHW version.

**Reading the report.** At the top: `files_only_in_reference`, `files_only_in_candidate`,
`unused_tolerances`, the global `within_tolerance` and `products`, grouped by type. Each file
keeps three classes apart:

| Class | What it holds | Decides `within_tolerance` |
|---|---|---|
| `structure` | dimensions whose sizes differ; coordinates and variables present on one side only; changed dimensions, shape or dtype; changed variable attributes | yes, except attribute changes and compatible dtype changes |
| `scientific_content` | per data variable: `equal` and, if not, `different_elements`, maximum absolute and relative differences, NaN transitions, `within_tolerance` when a tolerance applies | yes |
| `schema_and_provenance` | global attributes that differ, such as the schema version and the provenance of the run | no |

Between `data-v1` and a rerun with xHW 0.1.1 these differences are expected by design: the schema
goes from 0.1 to 0.2 and the provenance is that of the new run (`schema_and_provenance`); some
variables gain attributes about the window and cell bounds, such as `input_start`, `input_end` and
`bounds_version` (`structure.*.changed_attributes`); and the lineage graph of schema 0.2 holds
five variables that `data-v1` lacks (`structure.variables.only_in_candidate`). Those five variables
set `within_tolerance` to false for the graph file and for the whole report even when every shared
value matches, so `--fail-on-tolerance` would fail here; read the report instead.

In OISST Peru, nine floating-point metrics of the detrended catalog (`detrended_mhw_catalog.nc`:
intensities and onset and decline rates) also differ, by at most 3·10⁻¹², with the same rows,
NaN positions and no infinities; xHW, NumPy and xarray changed between the two runs. The
comparison of 03-12-2026 accepted them with bounds set from the input resolution (0.01 °C), not
from the differences measured:

```json
{"catalog/intensity_max": {"abs": 1e-5, "rel": 0}, "catalog/intensity_mean": {"abs": 1e-5, "rel": 0},
 "catalog/intensity_std": {"abs": 1e-5, "rel": 0}, "catalog/intensity_max_rel_threshold": {"abs": 1e-5, "rel": 0},
 "catalog/intensity_mean_rel_threshold": {"abs": 1e-5, "rel": 0},
 "catalog/intensity_cumulative": {"abs": 0.0041, "rel": 0},
 "catalog/intensity_cumulative_rel_threshold": {"abs": 0.0041, "rel": 0},
 "catalog/rate_onset": {"abs": 4e-5, "rel": 0}, "catalog/rate_decline": {"abs": 4e-5, "rel": 0}}
```

(1e-5 °C for maxima, means and spread; 1e-5 °C per day over the longest reference event of
410 days for the cumulative values; two temperature bounds over the shortest half-day interval for
the rates.) The rerun agrees with `data-v1` when no file is on one side only, the coordinates and
layouts are unchanged, the structural differences are the attribute additions and the five graph
variables above, and every `scientific_content` entry is equal or within such documented bounds.
Any other difference needs an explanation before the rerun is said to reproduce `data-v1`.
Because the comparison is positional, check row identities and coordinate order before reading
agreement into it. Agreement is numerical reproducibility, not scientific review.

## Memory on large examples

OSTIA and the equatorial Pacific retain several full-period temperature, mask and
baseline arrays. On a memory-limited machine, opt into disk backing before starting
the script or notebook kernel:

```bash
export XHW_MAPPED_ARRAYS=1                 # Linux/macOS shell
# PowerShell: $env:XHW_MAPPED_ARRAYS = "1"
python examples/ostia_peru.py --data-dir data --output-dir results/ostia
```

The helper copies labelled arrays to read-only NPY mappings under
`<output-dir>/_arrays`. It preserves values, dtypes, resolution, dates, missing
flags and scientific Specs; it does not change the installed core. Temporary
copies during fitting, detection and spatial operations still require RAM.
Reserve at least 10 GiB of free disk for OSTIA and 20 GiB for the equatorial case
per execution. New executions use unique filenames, so space accumulates. Keep
these files while a live notebook uses them; they are local working files, not
publication assets. The helpers never remove them automatically. Run reports
record the requested memory option separately from scientific parameters.

The North Pacific example instead partitions the temporal work by latitude while
retaining each cell's complete time series. It assembles the full 2012–2018 window
before segmentation, tracking and genealogy; spatial connectivity crosses temporal
processing block boundaries normally. This reduces working memory without changing
the data selection or detector. The full-period mask exports are divided by latitude
block; their manifest records the resulting files.

## Scientific review and interpretation limits

- The fixed-baseline OISST temporal regression has scientific approval.
  The tutorial reproduces its registered 16,702 MHW events and 422,215 event
  cell-days. Its dynamic, object and lineage extensions, and the ERA5/GLORYS real
  summaries, remain **executed and pending scientific review**. Numerical
  reproducibility does not turn them into approved scientific conclusions.
- OISST tracking retains 118 identities, while genealogy contains 136 components
  of the daily patches, including 18 shorter than five days (run of `data-v1` with xHW
  0.0.1). The tracker filters identities without deleting those patches. With xHW 0.0.1,
  `graph.to_event_catalog(mask)` marked all components qualified and raised
  `InvariantError: qualified events shorter than min_duration_days`, so the tutorial
  reported the constraint instead of a catalog. Since xHW 0.1.0 the graph keeps the short
  components marked by `event_qualified`, and the tracked catalog that `graph.to_event_catalog` builds in memory holds only the
  qualified events; `examples/_report.py::lineage_catalog_status` records both counts. See
  [Objects](https://github.com/DanielCamarena/xhw/blob/v0.1.1/docs/OBJECTS.md). In the run
  saved in [examples/oisst_peru.ipynb](../examples/oisst_peru.ipynb) with xHW 0.1.1, the tracked
  catalog holds 118 events and the 18 short components stay only in the graph.
- GLORYS has approximate retained-level midpoint thicknesses, not exact native
  model interfaces. Decimation changes support, adjacency and effective
  resolution. Its volume estimates describe that supplied support. ERA5 over
  ocean describes air, not ocean water.
- Missing observations, joined temporal gaps, filled values and spatially added
  cells remain separate flags. A split/merge represents qualifying overlap;
  genealogy is not physical attribution. Graph panels limited to 18 branches
  are labelled as subsets.
- A fresh retrieval may differ from the registered datasets; source services and
  file metadata can change. Downloading is separate from analysis. See [Data](DATA.md).
- macOS and global-domain memory costs require additional evidence.

Next: [Scientific contract](https://github.com/DanielCamarena/xhw/blob/v0.1.1/docs/SCIENTIFIC_CONTRACT.md)
