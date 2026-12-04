# Changelog

Code and data are versioned apart. A code tag (`v0.1.0`) marks scripts, notebooks, tests and
documentation; a data tag (`data-v1`) marks the release assets: the registered input datasets and
the processed products, with their checksums. A new code version does not change the data unless
its notes say so, and `examples/fetch_data.py` keeps reading the data tag named in the
[README](README.md#quick-start).

## v0.1.0 and data-v1 (2026-12-04): first release

Real-data cases for xHW 0.1.1, installed from its GitHub tag `v0.1.1`.

- **Six cases**, each a script and an executed notebook: OISST Peru, OSTIA versus OISST, OISST
  equatorial Pacific, OISST North Pacific, ERA5 Peru and GLORYS volume. Each script and notebook
  declares its grid, definitions, baseline and recipe in full at the top, with no default of xHW;
  [examples/README.md](examples/README.md) says what each file is for and how to adapt a case to
  another region.
- **Data (`data-v1`).** Seven registered input datasets (about 745 MB), losslessly compressed and
  registered with a file hash and a content hash, and six archives of processed products (about
  755 MB, schema `0.2`), computed with xHW 0.1.1 from commit `435cea1`. Every NetCDF file is a
  release asset; the manifests in git hold their hashes.
- **Reports** record source and checksum, the full contracts, software versions, the commit and
  the SHA-256 of every module of xHW and of `examples/`, the files actually read
  (`inputs_read`), and both `spacetime_events` (all graph components) and
  `qualified_spacetime_events`.
- **OISST Peru** compares the 5% patch filter of the products with the 4 cells that xHW 0.1.1
  proposes by default, on the same mask (`min_area_comparison` in the report).
- **Downloaders** (`examples/download_*.py`) on one shared module (`examples/_acquire.py`): plan
  by default, box check, resumable runs, bounded memory, `--no-join` for OISST and SST CCI.
- **Checks.** `tools/check_products.py` checks a product folder, `tools/compare_products.py`
  compares two runs by content, and `tools/check_notebook_equivalence.py` checks that each
  notebook writes the report of its script; for `data-v1` the six pairs gave equal reports.
  Offline tests run in CI against xHW `v0.1.1`.

The real-data summaries are pending scientific review, except the OISST temporal reference.
