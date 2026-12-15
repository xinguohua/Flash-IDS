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

E3-Trace shows the 25 reported sensitivity measurements. The other seven
curves apply the relative changes from E3-Trace to each dataset's default
values. They do not provide independent measurements of sensitivity.

The plotted values are in `paper_aligned_profiles.csv`. See `provenance.json`
for the source files, hashes, and transformation formulas.

## Render the figures from the archived CSV

From the repository root:

```bash
MPLCONFIGDIR=/tmp/attackweaver-rq4-mpl \
  python scripts/plot_rq4_by_dataset_profiles.py
python scripts/refresh_reported_manifest.py \
  --manuscript-sha256 4f987d3dd01210bab9cfb1699be24c0bba3e5a6972b7e71a6fe57a08955f105e
```

To regenerate one asset, add `--dataset E3-Trace` (or another release-view
name) to the plotting command.
