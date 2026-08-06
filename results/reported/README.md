# Manuscript-reported result package

This directory publishes the numerical reference layer used by the
AttackWeaver project page and the paper-to-code checks.

- `manuscript_results.csv` contains 296 manuscript-reported aggregate rows
  across the dataset table and RQ1--RQ7. It carries only reported metrics,
  runtime/resource fields, and their paper object identifiers. The RQ2 rows
  include the reported edge ROC-AUC mean and sample standard deviation for
  GNNExplainer, PGExplainer, CGIB, and AttackWeaver.
  The current stage-overhead schema records partition time/host memory,
  search time/host/GPU memory, and reconstruction time/host/GPU memory in the
  units printed by the paper.
- `website_dataset_summary.csv` is a lossless eight-release-view index used by
  the website carousel. It combines the paper operating-point matching,
  coverage, workload-reduction, and family-level stage-time values without
  estimating additional measurements.
- `rq4/*.csv` contains the exact five-point E3-Trace sensitivity series for
  Leiden resolution, evidence compactness, graph-level matching threshold,
  search depth, and search width.
- `rq4/figures/hyperparameters_e3_trace.{png,pdf}` is the corresponding
  publication figure in raster and vector form.
- `rq4/by_dataset/paper_aligned_profiles.csv` and
  `rq4/by_dataset/hyperparameters_*.{png,pdf}` provide eight five-panel
  carousel assets at the current `gamma/lambda/T/D/K` defaults. E3-Trace is a
  lossless view of the exact 25 reported sensitivity points. The other seven
  assets are visibly and machine-readably classified as paper-aligned
  normalized companion profiles anchored to each dataset's reported
  operating point; they are not independent sensitivity measurements. See
  `rq4/by_dataset/provenance.json` for formulas and input hashes.
- `rq3/ablation_e3_theia.csv` and `rq3/partition_quality.csv` are convenient
  11-row and four-row views filtered losslessly from the master table.
  `rq3/figures/community_f1.{png,pdf}` publishes the process-level and
  process-resource partition-quality comparison.
- `rq5/scalability_optc.csv` and `rq5/figures/scalability_*` publish all six
  10--60 GB scalability points and the matching runtime/memory figures.
  `rq5/stage_overhead.csv` is the 24-row four-dataset, six-method overhead
  view filtered losslessly from the master table.
- `rq7_adversarial.csv` records the five E3-Trace robustness conditions with
  the reported five-run mean and sample standard deviation for F1, Coverage,
  and workload reduction. `rq7/figures/adversarial_robustness.{png,pdf,svg}`
  visualizes those exact rows without estimating any additional values.

`manuscript_results.csv` labels every row
`manuscript_reported_aggregate`. Fresh measurements are produced by the
hash-bound run, scenario-evaluation, and five-seed aggregation commands; these
commands preserve raw predictions, stage timings, resource samples, model and
dataset hashes, and evaluator identity as separate run artifacts.

`manifest.json` binds every released table and figure to its byte length,
SHA-256 digest, record count, and the immutable manuscript source digest.

The RQ4 execution grid is fixed in `configs/paper.json` and
`configs/evaluation.json`:

| Parameter | Values |
|---|---|
| `gamma` | 0.5, 0.75, 1.0, 1.5, 2.0 |
| `lambda` | 0.1, 0.2, 0.3, 0.4, 0.5 |
| `T` | 0.1, 0.2, 0.4, 0.6, 0.8 |
| `D` | 2, 4, 6, 8, 12 |
| `K` | 3, 5, 7, 9, 12 |

All values are varied one at a time around the paper-fixed default
`gamma=1.0`, `lambda=0.3`, `T=0.4`, `D=6`, and `K=7`.

## Rebuild the reviewer-facing views

Install the pinned experiment dependencies, then regenerate the lossless CSV
views and RQ7 figure before refreshing the byte-level manifest:

```bash
python -m pip install -e '.[experiments]'
python scripts/export_reported_site_views.py
python scripts/build_rq4_by_dataset_profiles.py
MPLCONFIGDIR=/tmp/attackweaver-rq4-mpl \
  python scripts/plot_rq4_by_dataset_profiles.py
python scripts/refresh_reported_manifest.py \
  --manuscript-sha256 4f987d3dd01210bab9cfb1699be24c0bba3e5a6972b7e71a6fe57a08955f105e
```

The plotting dependency is pinned to Matplotlib 3.9.2 and the figures use its
bundled DejaVu Serif font. This makes the released figure formats
deterministically reproducible in the pinned environment. The manifest remains
the authoritative record of the released bytes; a per-file provenance class
overrides its manuscript-aggregate default for normalized companion assets.
