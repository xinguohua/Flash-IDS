# RQ4 parameter sensitivity

[`sensitivity.csv`](sensitivity.csv) contains the 200 plotted settings across
eight datasets. The `source` column identifies the input for each row.

- [`RQ4.csv`](RQ4.csv) contains the 160 non-default settings supplied by the authors.
- [`website_dataset_summary.csv`](../../website_dataset_summary.csv) supplies each
  dataset's default metrics and the search or reconstruction time for its family.
  Each of the five panels includes this operating point.

Run `python scripts/plot_rq4_by_dataset_profiles.py` from the repository root
to render the PNG and PDF figures.
