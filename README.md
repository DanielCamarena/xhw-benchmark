# xhw-benchmark

The **full** working mode of [xHW](https://github.com/DanielCamarena/xhw): real data from several
sources, compressed NetCDF test datasets with their downloaders, the processed products, and the
scripts and notebooks that produce them. The xHW repository itself stays light and offline:

| | Fast mode: `xhw` | Full mode: `xhw-benchmark` (this repository) |
|---|---|---|
| Data | Synthetic only, generated in seconds | Real: OISST (Peru and equatorial Pacific), OSTIA, ERA5, GLORYS (and ESA SST CCI on request) |
| Network | None | Only to fetch the datasets (or to re-download from the sources) |
| Size | About 10 MB of source, docs and tests | Code, executed notebooks and figures; standard `data-v1` assets: datasets 299 MB, processed products about 329 MB |
| Time | Minutes | Real examples take seconds to minutes; larger domains need substantial memory or optional disk backing (see reproduction guide) |
| Purpose | Learn and test the API | Check results on real inputs and study their sensitivity |

![Frequency maps of the three arms and their product and resolution differences](products/ostia_resolution/resolution_frequency.png)

*Why a benchmark matters: the same MHW frequency, computed from OISST and from OSTIA at 0.25° and
at 0.05°, differs by product and by resolution, and the three-arm design lets you tell the two
apart ([case guide](docs/TUTORIALS.md#ostia-versus-oisst)).*

![A section through the retained GLORYS volume: temperature, event membership and patch labels by depth](docs/assets/glorys/vertical_section.png)

*xHW works in depth too: temperature, event membership and 3-D patch labels at 12 retained levels
of GLORYS, with no vertical interpolation ([case guide](docs/TUTORIALS.md#glorys)).*

## How it fits together

```text
registered data (data-v1)  ->  reproducible case (script / notebook)
        ->  report.json and figures (NetCDF products with --products-dir)
        ->  compare a rerun with data-v1 (the five standard cases)
```

The last step is described in
[Compare your products with data-v1](docs/REPRODUCIBILITY.md#compare-your-products-with-data-v1).

## Two ways in

**See results without installing anything.** The executed notebooks and the figures of every case
are in git. Read the written guides, with figures and counts, in
[`docs/TUTORIALS.md`](docs/TUTORIALS.md), or open a notebook from the table below.

**Reproduce OISST Peru.** The [Quick start](#quick-start) takes you from nothing to the first
real case in five commands.

**Learn the API without downloads.** The [quick start of xHW](https://github.com/DanielCamarena/xhw#quick-start)
runs on synthetic data, with nothing to download.

## Quick start

From the root of a clone, five commands take you from nothing to the first real case: install
xHW and the example requirements, download the one dataset it reads (5.1 MB), check it, and run
OISST off Peru. The script prints what it finds and writes its figures and a report to
`outputs/oisst`; the run has worked when the last command ends without an error and writes (or
updates) `outputs/oisst/report.json`.

```bash
python -m pip install "xhw @ git+https://github.com/DanielCamarena/xhw.git@v0.1.1"
python -m pip install -r examples/requirements-interactive.txt
python examples/fetch_data.py --only oisst --release-url https://github.com/DanielCamarena/xhw-benchmark/releases/download/data-v1
python examples/verify_data.py --data-dir data    # the registered files present: identical bytes or same content
python examples/oisst_peru.py --data-dir data --output-dir outputs/oisst
```

For the five standard cases, run `fetch_data.py` again without `--only` (all six datasets, about
299 MB); the file already present is verified and kept.

Then open [examples/README.md](examples/README.md): it says what each case shows, where each one
writes its choices (grid, definition, reference period, patch filter) and
[how to adapt them to your region](examples/README.md#adapt-a-case-to-your-region). For your own
daily file, follow the [recipe of xHW](https://github.com/DanielCamarena/xhw/blob/v0.1.1/examples/README.md#your-own-daily-file).

`fetch_data.py` copies from a local folder too (`--from-dir`) and keeps a file only if its bytes
or its stored values match the manifest. Nothing is ever overwritten. Environments and product
checks: [Reproducing the cases](docs/REPRODUCIBILITY.md); to check a rerun against `data-v1`, see
[Compare your products with data-v1](docs/REPRODUCIBILITY.md#compare-your-products-with-data-v1).

## Cases

Pick the case that answers your question. Each case name links to its written guide.

| Case | Question it answers | Figure | Script and notebook | Recorded run |
|---|---|---|---|---|
| [OISST Peru](docs/TUTORIALS.md#oisst) | How do MHW and MCS, fixed versus detrended baseline, objects and genealogy look at 0.25°? | [size and intensity of an event over time](docs/assets/oisst/metrics.png) | [script](examples/oisst_peru.py), [notebook](examples/oisst_peru.ipynb) | [oisst.json](docs/run_records/oisst.json) |
| [OSTIA vs OISST](docs/TUTORIALS.md#ostia-versus-oisst) | How much of a difference comes from the product and how much from the resolution (OISST, OSTIA at 0.25°, OSTIA at 0.05°)? | [frequency maps of three arms and their differences](products/ostia_resolution/resolution_frequency.png) | [script](examples/ostia_peru.py), [notebook](examples/ostia_peru.ipynb) | [ostia.json](docs/run_records/ostia.json), [products](products/ostia_resolution) |
| [OISST equatorial Pacific](docs/TUTORIALS.md#oisst-equatorial-pacific) | What do MHW and MCS look like over the Niño 3.4 box (8 000 ocean cells), and how does the 2015–16 El Niño appear as one large object with its genealogy? | [percentage of valid days in an MHW or MCS](docs/assets/equatorial/frequency.png) | [script](examples/oisst_equatorial.py), [notebook](examples/oisst_equatorial.ipynb) | [oisst_equatorial.json](docs/run_records/oisst_equatorial.json) |
| [OISST North Pacific](docs/TUTORIALS.md#north-pacific-oisst) | Does the method scale to a large domain, and what are the Blob objects in 2012–2018? Its input is not in `data-v1`: [get it first](docs/DATA.md#where-the-data-live) | [daily objects in a large domain](docs/assets/npacific/objects.png) | [script](examples/oisst_npacific.py), [notebook](examples/oisst_npacific.ipynb) | [oisst_npacific.json](docs/run_records/oisst_npacific.json) |
| [ERA5 Peru](docs/TUTORIALS.md#era5) | How are hourly data aggregated to local days, and what do TX90, TN90 and joint TX+TN give over land and ocean air? | [local-day TX/TN from hourly data](docs/assets/era5/aggregation.png) | [script](examples/era5_peru.py), [notebook](examples/era5_peru.ipynb) | [era5.json](docs/run_records/era5.json) |
| [GLORYS volume](docs/TUTORIALS.md#glorys) | Can voxels, physical vertical connectivity and volume-weighted genealogy be used on an ocean reanalysis? | [temperature, event membership and patch labels by depth](docs/assets/glorys/vertical_section.png) | [script](examples/glorys_volume.py), [notebook](examples/glorys_volume.ipynb) | [glorys.json](docs/run_records/glorys.json) |

The case reports describe results for the registered compressed datasets; their review status is
under [Status and limits](#status-and-limits).

## Data and products

- **Datasets** (`data/`, release assets of `data-v1`): six NetCDF files, losslessly compressed after the selections listed in DATA,
  299 MB in total, each registered with a file hash and a content hash. `verify_data.py` reports
  each as `identical bytes`, `same content` or `MISMATCH`. Sizes, sources, the script that obtains
  each one and the hashes: [Compressed test datasets and content hashes](docs/DATA.md#compressed-test-datasets-and-content-hashes).
  Credit lines and modifications: [`docs/ATTRIBUTION.md`](docs/ATTRIBUTION.md).
- **North Pacific input.** It is not among the `data-v1` assets (about 8.5 GB to transfer): see
  [Where the data live](docs/DATA.md#where-the-data-live) for the command and its registered
  checks.
- **Downloaders** (`examples/download_*.py`): they print their plan by default, resume
  interrupted runs and never reuse a file whose SHA-256 changed. Sources, accounts, behaviour and
  commands: [Optional acquisition scripts](docs/DATA.md#optional-acquisition-scripts).
- **Processed products** (`products/`, and the five `data-v1` product archives, about 329 MB):
  each case writes the products it computes (baseline, mask layers and per-cell catalog; objects
  and lineage graph where the case builds them) only when given
  `--products-dir outputs/rerun/<case>`; the `data-v1` comparison covers the five standard cases. Do not write into `products/<case>`. Files, schemas and
  sizes: [Processed products](docs/DATA.md#processed-products). Comparing a rerun with them:
  [Compare your products with data-v1](docs/REPRODUCIBILITY.md#compare-your-products-with-data-v1).
- **Git or release assets?** Code, notebooks, manifests, reports and figures are in git; every
  NetCDF is a release asset, and the manifests in git hold the hashes:
  [Git or release assets?](docs/DATA.md#git-or-release-assets).
- Plotting and exploration: [`docs/PLOTTING.md`](docs/PLOTTING.md).

## Layout

```
examples/    the six cases (script + notebook), their support modules, downloaders; see examples/README.md
  sources/   manifests: oisst.json era5.json glorys.json test_datasets.json
data/        the datasets (ignored by git; fetched or built)
products/    processed outputs per case: report.json, figures (git); large NetCDF (assets)
docs/        TUTORIALS.md, DATA.md, run records and figures
tests/       content hash, comparison helpers, input contracts
```

`profiles.py` and `synthetic_data.py` are copied unchanged from the `examples/` folder of xHW
v0.1.1; `_report.py`, `plotting.py` and `execute_notebooks.py` adapt their xHW counterparts;
`real_data.py` holds the loaders of the registered inputs. Each case script writes its four
contracts and its recipe in full ([examples/README.md](examples/README.md)).

## Versions

Code and data have separate tags. Code tags (`v0.2.0`) mark the scripts, notebooks, tests and
documentation; data tags (`data-v1`) mark the release assets. This checkout: code after the
`v0.2.0` tag ([Unreleased](CHANGELOG.md#unreleased)), dependency xHW `v0.1.1`, data `data-v1`
(products written with xHW 0.0.1). What each version changed is in [`CHANGELOG.md`](CHANGELOG.md).

## Status and limits

- The datasets are modified copies of NOAA, Copernicus Climate Change Service and Copernicus
  Marine data. The credit lines to keep, and what was changed in each file, are in
  [`docs/ATTRIBUTION.md`](docs/ATTRIBUTION.md); the licence agreements themselves were not read in
  full, so check them at publication.
- Reproducing a number is not a scientific review: the real-data summaries are pending review,
  except the OISST temporal reference, which has prior approval.
- OSTIA and OISST are different analyses: comparing them mixes product and resolution effects; the
  three-arm design in `ostia_peru.py` separates them.
- Run `python -m pytest` (offline; real-data tests need `data/`) and `python -m ruff check .`.

## Licence

The code, notebooks and documentation of this repository are under the [Apache License 2.0](LICENSE),
like xHW. The datasets and products distributed as release assets are modified copies of third-party
data and keep their providers' terms and credit lines: see [`docs/ATTRIBUTION.md`](docs/ATTRIBUTION.md).

## Scientific references and example configurations

See the [methodological bibliography](docs/REFERENCES.md) for complete references, DOI,
Bonino STL attribution and the verified Schlegel cold-category source. Plotting helpers
are example modules, separate from the installed API; the notebooks retain static figures.
