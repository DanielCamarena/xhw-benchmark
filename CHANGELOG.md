# Changelog

Code and data are versioned apart. A code tag (`v0.2.0`) marks scripts, notebooks, tests and
documentation; a data tag (`data-v1`) marks the release assets: the registered input datasets and
the processed products, with their checksums. A new code version does not change the data unless
its notes say so, and `examples/fetch_data.py` keeps reading the data tag named in the
[README](README.md#quick-start).

## Unreleased

Code only; the data stay `data-v1`. Tested with xHW 0.1.1 (tag `v0.1.1`). The products of
`data-v1` were written by xHW 0.0.1. A test reads with 0.1.1 a synthetic lineage graph of schema
0.1 written by xHW 0.0.1 (`tests/reference/xhw_0_0_1/`, made with
`tools/make_reference_xhw_0_0_1.py`); the products of `data-v1` themselves are not read by the
tests.

- **xHW 0.1.1.** It is installed from its GitHub tag, not from a local checkout. CI tests the tag
  and, as a non-blocking early warning, the default branch.
- `_report.py::lineage_catalog_status`: as in xHW 0.1.1, the tracked catalog is built in memory and
  checked; components shorter than the track minimum stay in the graph and are counted
  (`short_components`), next to `catalogued_events`. Before, with xHW 0.0.1, a graph with
  such components was reported as not exportable.
- Tests: a lineage graph written by xHW 0.0.1 reads and rewrites as schema 0.1; the products
  written now carry schema 0.2; a North Pacific strip with shifted latitudes is refused by
  `detect`.
- `tools/regress_data_v1.py` and `docs/DATA.md` no longer suggest a path inside an xHW checkout
  for the originals.
- **Examples reordered as in xHW.** `examples/_data.py` is retired. `profiles.py` and
  `synthetic_data.py` are copied unchanged from xHW v0.1.1; the loaders of the registered inputs
  move to `real_data.py` and return the data and its `SourceRef` only. Each case script (and its
  notebook) declares its grid, definitions, baseline and recipe in full at the top, with no
  default of xHW: the 5% patch filter of `data-v1` is written as
  `MinArea(kind="domain_fraction", value=5.0)` (with xHW 0.1.1 the default would be 4 cells)
  and the linking rules of tracking are written out. `examples/README.md` says what each file
  is for.
- OISST Peru compares the 5% filter of `data-v1` with the 4 cells that xHW 0.1.1 proposes by
  default, on the same mask (daily patches and cell-days before tracking, with the recipe ids;
  `min_area_comparison` in the report). The products keep the 5% filter.
  `tests/test_min_area_comparison.py` checks the counts against a plain labelling, that a
  missing day joined into an event is no patch cell, and that the 5% cut is inclusive and
  weighs area, not cells.
- OSTIA versus OISST: the arm averaged to 0.25 degree declared a native grid; it now records
  `is_native=False` and the OSTIA 0.05 degree source it comes from (`regridded_from`). Values do
  not change; the error came from `data-v1`.
- ERA5: the report recorded the SHA-256 of the annual hourly file even when the four-day sample
  was read; `hourly_input` now names the file actually read and, apart, its annual origin.
- `tools/compare_products.py` and `tools/check_products.py` compare the products of two runs
  (structure, content, schema and provenance apart, with optional tolerances) and check a
  product folder (manifest, lineage qualification, daily axes, ranges).
- Run reports list `inputs_read`: every registered file the run accepted, with its SHA-256 and
  whether it matched by bytes or by stored content, so a report names the file actually read
  (for example the compressed test dataset) and not only the original download.
- `lineage_catalog_status` reports `built and checked in memory`: the tracked catalog is not
  written as a product file.
- Reports add `qualified_spacetime_events` next to `spacetime_events` (all graph components).
  The North Pacific input is described as what it is: not among the `data-v1` assets, and
  obtained from the same public OISST with `download_oisst.py --region npacific`. The OSTIA
  tutorial states that the 5% filter is the condition of the comparison, not a per-arm choice.
- `tests/test_contracts.py`: the contracts of every case give the definition, baseline and
  recipe ids stored in the `data-v1` products, and the detrended fit still uses the parameters
  the cases describe.
- `docs/REPRODUCIBILITY.md`: the section on preparing the data release is replaced by what
  `data-v1` holds and how to check a product against its manifest; it named a maintainer tool
  that this repository does not distribute.
- `NOTICE` names this project and points to `docs/ATTRIBUTION.md` and `docs/REFERENCES.md`; it
  pointed to a `docs/THIRD_PARTY.md` that this repository never had.

- `download_oisst.py` and `download_sst_cci.py`: `--no-join` keeps the validated pieces (yearly
  for OISST, daily for SST CCI) and writes no joined file or manifest, so a long download does not
  need twice its space. A later run without it joins them without transferring again.
- `_acquire.py`: an atomic write retries the final replacement a few times when another program
  (a file synchroniser, an antivirus) briefly locks the target on Windows, instead of failing.
- Documentation: reruns write their products to `outputs/rerun/<case>`, no longer over the
  `data-v1` manifests in `products/<case>`; `docs/REPRODUCIBILITY.md` adds *Compare your products
  with data-v1* (the archives of the release, `tools/check_products.py`,
  `tools/compare_products.py` and how to read the report). The quick start fetches only the OISST
  file and names `outputs/oisst/report.json` as its success signal; the README tells code, xHW and
  data versions apart and gives the full North Pacific download command. The tutorials quote the
  counts saved with xHW 0.1.1 in `oisst_peru.ipynb`, and GLORYS reads the decimated file by
  default. `examples/README.md` adds *Adapt a case to your region*; case names link to their
  tutorials, every case has a run record link, and `docs/REFERENCES.md` links back.

## v0.2.0 (2026-11-04): rebuilt downloaders

Code only. **The data stay `data-v1`**: the same six input datasets and the same processed
products, byte for byte. The tutorials, notebooks and products do not change. Tested with xHW
0.0.1 (commit `aa44a80`).

### Downloaders

All six `examples/download_*.py` now share `examples/_acquire.py`:

- **The data contain the requested box.** `--region` (`peru`, `equatorial`, `npacific`) or
  `--box`, with `--box-policy enclose` by default (`inside` reproduces the registered requests).
  The extent received is checked and written to the manifest. Boxes crossing the antimeridian are
  requested in two parts and joined west to east.
- **Interrupted or extended runs resume.** A ledger per request keeps the state of each piece, and
  a file is reused only if its SHA-256 matches. A damaged answer is recorded (size, SHA-256,
  error), deleted and retried once; `--keep-failed` keeps it in quarantine instead. Only transient
  errors are retried. Every failure is reported, and the exit code says whether anything is
  missing.
- **Manifests are named after the request.** They hold `sha256`, `content_sha256`, software
  versions, the retrieval window and the box check, and are compared with the registered input
  where one exists.

New:

- `download_era5_pressure.py`: ERA5 pressure levels, with terrain masked hour by hour by surface
  pressure before the daily mean, maximum and minimum.
- `examples/_derived.py`: daily ERA5 derived variables (wind, radiation, net heat flux, three
  daily means for EHF, humidity, apparent temperature, NWS heat index, humidex), and UTCI, WBGT and
  mean radiant temperature through the optional `thermofeel`.

Per source:

- **ERA5 single levels:** a variable catalogue; monthly requests grouped by GRIB step type under
  the CDS cost limit (the registered plan stays available); ERA5T rejected unless
  `--allow-era5t`; daily files per variable.
- **Memory, every downloader:** ERA5 daily products and consolidated years (single and pressure
  levels) are built and written in month blocks (`--daily-block`), about one month of one
  variable in memory instead of a year of hourly data plus the whole daily product. OISST joins
  a box one year at a time, OSTIA writes years month by month and ESA SST CCI combines 31 days at
  a time, instead of the whole series, year or period; GLORYS already joined by slabs. Stored
  values, packing and attributes are those of a single join.
- **Compression, every downloader:** the NetCDF files each script keeps (pieces and products)
  are written with zlib and byte shuffle, level 4 by default (`--compression-level`);
  `--no-compress` writes them uncompressed. Before, only ERA5 compressed, with `--compress`;
  OISST, OSTIA and GLORYS never did, and SST CCI always used level 4. The encoding is part of
  each product's identity: another setting rewrites pieces and products in place, block by
  block, checking `content_sha256`, without rebuilding or downloading again. Values never
  change.
- **OISST:** the store snapshot is part of each piece's identity, and preliminary days are checked
  month by month.
- **GLORYS:** pinned dataset version and `--max-depth`.
- **OSTIA:** one request split into years.
- **ESA SST CCI:** `--include-icdr` and an ETag check.
- **GLORYS and OSTIA:** partial years only with `--allow-partial`.

The details are in [docs/DATA.md](docs/DATA.md#optional-acquisition-scripts).

### Checks

- **Offline tests:** 377 pass without network or credentials. CI tests against xHW 0.0.1 and,
  apart, against xHW's default branch; that CI has not run remotely yet.
- **`data-v1` regression:** [tools/regress_data_v1.py](tools/regress_data_v1.py) rebuilds the
  registered inputs from the historical originals without network.
  - ERA5 is replayed from the registered hourly files through `download_era5.py`.
  - Result: 115 checks passed, none failed, and the same `content_sha256` for every entry.
  - The OISST, GLORYS, OSTIA and ESA SST CCI downloaders are checked only against their services.
- **Short real downloads on 2026-11-03/04:** a box not aligned with any grid, 3 days to 1 month
  per source, and one antimeridian box each at the CDS and at Copernicus Marine. Every manifest
  passed the box check.
  - Found: a one-hour ERA5 answer carries a scalar `expver`, which the validator could not
    read. Fixed before this version.
  - Long downloads were not repeated.

## Initial release (2026-10-17, commit `58d2def`, tag `data-v1`)

Real-data cases for xHW 0.0.1 (OISST Peru, OSTIA versus OISST, OISST equatorial Pacific, OISST
North Pacific, ERA5 Peru, GLORYS volume), with notebooks, processed products, compressed test
datasets and their downloaders. The data were published as the `data-v1` release. The code had no
version tag.
