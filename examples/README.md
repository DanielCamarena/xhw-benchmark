# Examples

These are the real-data cases of [xHW](https://github.com/DanielCamarena/xhw): read them, run them
and adapt them. Each one opens a registered file, declares its contracts in full, detects, builds
objects and genealogy, and saves what it computed. They need xHW 0.1.1 from GitHub
(`python -m pip install "xhw @ git+https://github.com/DanielCamarena/xhw.git@v0.1.1"`) and the
registered datasets (see the [README](../README.md#quick-start)). For a first contact with xHW on
synthetic data, start with the [examples of xHW](https://github.com/DanielCamarena/xhw/tree/v0.1.1/examples).

## What each file is for

```
 ENTRY POINTS: run them                            SUPPORT: imported by the entry points
 ┌──────────────────────────────────────────┐     ┌───────────────────────────────────────────┐
 │ oisst_peru.py + .ipynb                   │     │ profiles.py      contract factories, from │
 │   MHW/MCS, fixed vs detrended baseline,  │◄────│   xHW v0.1.1, unchanged                   │
 │   objects and genealogy (0.25°)          │     │ real_data.py     registered inputs: open, │
 │ ostia_peru.py + .ipynb                   │◄────│   check against the manifest, SourceRef   │
 │   product and resolution effects         │     │ synthetic_data.py generated fields (tests)│
 │ oisst_equatorial.py + .ipynb             │     │ npacific_blocks.py latitude blocks (memory)│
 │   Niño 3.4 box, El Niño as one object    │     │ _report.py       run report and products  │
 │ oisst_npacific.py + .ipynb               │     │ plotting.py      Matplotlib recipes       │
 │   large domain, the 2013–2016 Blob       │     │ exploration.py   animations, HTML views   │
 │ era5_peru.py + .ipynb                    │     │ provenance.py    code fingerprints        │
 │   hourly to daily, TX90/TN90, TX+TN      │     │ array_storage.py optional disk backing    │
 │ glorys_volume.py + .ipynb                │     │ content_hash.py  hash of stored values    │
 │   voxels, vertical connectivity          │     └───────────────────────────────────────────┘
 └──────────────────────────────────────────┘
 DATA: fetch_data.py, verify_data.py, make_test_datasets.py, download_*.py (_acquire.py, _derived.py)
 INFRASTRUCTURE: execute_notebooks.py, requirements*.txt, sources/ (manifests)
```

| Your question | File |
|---|---|
| Which choices does a case make, and where are they written? | The block `The contracts of this case` at the top of each case script ([oisst_peru.py](oisst_peru.py), [ostia_peru.py](ostia_peru.py), [oisst_equatorial.py](oisst_equatorial.py), [oisst_npacific.py](oisst_npacific.py), [era5_peru.py](era5_peru.py), [glorys_volume.py](glorys_volume.py)); for OSTIA, `SPATIAL` and the function `analyse` |
| How is a registered file checked before it is used? | [real_data.py](real_data.py) (`checked_file`, `checked_test_dataset`) |
| What do the contract factories build? | [profiles.py](profiles.py) |
| How do I get and check the data? | [fetch_data.py](fetch_data.py), [verify_data.py](verify_data.py), [Data](../docs/DATA.md) |
| What did each case produce? | [Tutorials](../docs/TUTORIALS.md) and [run records](../docs/run_records) |
| How do I run my own daily file? | [Adapt a case to your region](#adapt-a-case-to-your-region), then the recipe [Your own daily file](https://github.com/DanielCamarena/xhw/blob/v0.1.1/examples/README.md#your-own-daily-file) of xHW |

## Every choice is written in the case

xHW has no profile of its own: an analysis declares its grid, source, definition and baseline in
full, and every product records them. Here each case script starts with those contracts and its
spatial recipe, built with the factories of [profiles.py](profiles.py) and with every value
written out, so that nothing depends on a default of the library. The loaders of
[real_data.py](real_data.py) return only the data and where they came from.

| Case | Grid | Definition | Baseline | Patches |
|---|---|---|---|---|
| [OISST Peru](../docs/TUTORIALS.md#oisst), [equatorial](../docs/TUTORIALS.md#oisst-equatorial-pacific) | NOAA OISST v2.1 AVHRR-only, 0.25° | MHW > P90 and MCS < P10, ≥ 5 days, gaps ≤ 2 | fixed 1991–2020, 264 values; MHW also with a detrended baseline, for comparison | ≥ 5% of the ocean area, tracked ≥ 5 days |
| [OSTIA vs OISST](../docs/TUTORIALS.md#ostia-versus-oisst) | each arm's product and resolution | MHW > P90, ≥ 5 days, gaps ≤ 2 | fixed 1991–2020, 264 values | ≥ 5% of the ocean area, and unfiltered |
| [North Pacific](../docs/TUTORIALS.md#north-pacific-oisst) | NOAA OISST v2.1 AVHRR-only, 0.25° | MHW and MCS, as above | fixed 1991–2020, 264 values | ≥ 10 000 km², tracked ≥ 5 days |
| [ERA5](../docs/TUTORIALS.md#era5) | ERA5 single levels, 0.25°, air over land and over ocean | TX90, TN90, TX+TN (lag 0 and 1), ≥ 3 days, no gaps, local day UTC−05:00 | fixed 1991–2020, atmospheric, 360 values | none |
| [GLORYS](../docs/TUTORIALS.md#glorys) | GLORYS12V1, every 8th cell, 12 levels (volume) | MHW > P90 on potential temperature | fixed 1993–2022, 264 values | none, tracked ≥ 5 days with overlap ≥ 0.1 |

The 5% patch filter (5% of the summed cell area of the ocean domain) is the one the `data-v1`
products were made with (the default of xHW 0.0.1); it is written as
`MinArea(kind="domain_fraction", value=5.0)`, so a later default of xHW cannot change it. The
linking rules of tracking are written too. The detrended comparison of the OISST cases keeps
xHW's fit parameters, as `data-v1` did; a test checks that they have not changed. The minimum valid values per window (264 marine, 360 atmospheric) are 80% of a full
30-year reference.

### Adapt a case to your region

Start from the script of the closest case and its tutorial section (linked in the table above).
A new box or a new file changes more than the input; before running, check:

1. **Input and provenance.** The loaders of [real_data.py](real_data.py) accept only the
   registered files. Another file, or the same product over another box, is a new input with its
   own `SourceRef` (product, version, query, checksum): see
   [Reproduction versus a new retrieval](../docs/DATA.md#reproduction-versus-a-new-retrieval) and
   the recipe [Your own daily file](https://github.com/DanielCamarena/xhw/blob/v0.1.1/examples/README.md#your-own-daily-file)
   of xHW.
2. **Grid and ocean mask.** The grid contract (resolution, coordinates, cell areas) must describe
   the new file, and the ocean support changes with the box: in the OISST cases it is every cell
   with at least one finite observation in the period.
3. **Reference years and `min_samples`.** The reference period must lie inside your data. The
   264 and 360 values are 80% of a full 30-year reference; a shorter reference needs its own
   value, written in the contract.
4. **The 5% filter is a physical area.** It is 5% of the ocean area retained in the box, so the
   minimum patch area in km² changes with that ocean area, not with the size of the box: recompute
   it for every new region. The North Pacific case writes an absolute 10 000 km² instead.

Treat the result as a new run, pending scientific review.

## Run them

```bash
python examples/verify_data.py --data-dir data
python examples/oisst_peru.py --data-dir data --output-dir outputs/oisst
python examples/execute_notebooks.py --case oisst --data-dir data --output-dir outputs/notebooks
```

The commands of every case, the memory options and the product checks are in
[Reproducing the cases](../docs/REPRODUCIBILITY.md); to check a rerun against `data-v1`, see
[Compare your products with data-v1](../docs/REPRODUCIBILITY.md#compare-your-products-with-data-v1).
