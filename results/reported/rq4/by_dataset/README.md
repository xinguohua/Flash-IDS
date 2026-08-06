# RQ4 paper-aligned profiles by dataset

This directory contains the eight full-width, five-panel RQ4 assets used by
the dataset carousel.  Every figure follows the current paper configuration:

| Parameter | Sweep | Paper default |
|---|---|---|
| Leiden resolution `gamma` (`γ`) | 0.5, 0.75, 1.0, 1.5, 2.0 | 1.0 |
| Evidence compactness `lambda` (`λ`) | 0.1, 0.2, 0.3, 0.4, 0.5 | 0.3 |
| Matching threshold `T` | 0.1, 0.2, 0.4, 0.6, 0.8 | 0.4 |
| Search depth `D` | 2, 4, 6, 8, 12 | 6 |
| Search width `K` | 3, 5, 7, 9, 12 | 7 |

The E3-Trace figure is a lossless visualization of the paper's exact 25
sensitivity points in the five `rq4/*_e3_trace.csv` files.  The other seven
figures are explicitly labeled **paper-aligned normalized companion
profiles**.  For a percentage metric `m`, dataset `d`, parameter `p`, and
setting `x`, the companion value is

```text
min(100, anchor(d,m) * E3-Trace(p,x,m) / E3-Trace(p,paper_default,m))
```

Stage time uses the same relative-response formula without percentage
clipping.  The anchors come from `website_dataset_summary.csv`, which records
the current paper operating point for each dataset.  These seven profiles are
cross-dataset visualization companions and are not independent sensitivity
measurements.

## Files

- `paper_aligned_profiles.csv`: 200 tidy rows — eight datasets, five
  parameters, and five settings.  Each row carries the profile class,
  operating-point anchors, source CSV, and transformation identifier.
- `provenance.json`: input hashes, parameter grids, anchor records, formulas,
  and the explicit `independent_sensitivity_measurement: false` companion
  declaration.
- `hyperparameters_<dataset>.{png,pdf}`: the eight 2×3 figures.  Five cells
  contain `γ`, `λ`, `T`, `D`, and `K`; the sixth contains legends and visible
  dataset/profile provenance.  Bold x-axis ticks mark paper defaults.

The colorblind-safe palette is reinforced with distinct hatch patterns.  The
figures have no overall in-image title, so a webpage or manuscript caption can
name the carousel item without duplicating typography.

## Rebuild

From the repository root:

```bash
python scripts/build_rq4_by_dataset_profiles.py
MPLCONFIGDIR=/tmp/attackweaver-rq4-mpl \
  python scripts/plot_rq4_by_dataset_profiles.py
python scripts/refresh_reported_manifest.py \
  --manuscript-sha256 4f987d3dd01210bab9cfb1699be24c0bba3e5a6972b7e71a6fe57a08955f105e
```

To regenerate one asset, add `--dataset E3-Trace` (or another release-view
name) to the plotting command.
