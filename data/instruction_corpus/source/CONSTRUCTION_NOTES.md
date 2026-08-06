# AttackWeaver Automatic Construction Snapshot

> **Artifact status:** This directory is an automatically generated development snapshot used to test the data-construction pipeline. It is not the finalized 3,915-sample corpus reported in the paper, and its local counts must not be used as the paper-corpus statistics.

This directory contains report-level instruction-tuning examples produced by the development construction pipeline.

## Data sources

- OTRF Security Datasets: `Security-Datasets-repo/`, `otrf-security-datasets-scenario-summary.csv`, and `otrf-security-datasets-scenario-commands.csv`
- APTsDataset: `APTsDataset/`, `aptsdataset-scenario-summary.csv`, and `aptsdataset-scenario-commands.csv`
- Splunk Attack Data: `splunk-attack-data/` and `splunk-attack-data-scenario-summary.csv`

This development snapshot uses 1106 reports with ATT&CK technique labels and covers 336 ATT&CK techniques.

## Construction unit

The basic unit is a report/scenario, not an individual ATT&CK technique. A report may contain one ATT&CK technique or multiple techniques. For multi-technique reports, step-selection samples focus on one target step while preserving the full report context and the complete technique set.

## Evidence policy

Evidence is extracted from existing dataset artifacts only: adversary-view commands, scenario metadata, ATT&CK mappings, and dataset log path/source metadata. The script does not ask an LLM to invent log evidence. Splunk logs are often stored as Git LFS pointers in this checkout, so the auditable evidence for Splunk samples comes from the dataset YAML entries that name the log path, sourcetype, and source.

## Labels

ATT&CK labels determine the correct option and the coverage label. For `attack_path_step_selection`, the positive option is evidence tied to the target technique in the same report. Distractors are selected from unrelated behavior in the same report when available and otherwise from other reports or unrelated techniques.

For `attack_path_coverage_determination`, true samples include candidate paths covering every ATT&CK technique in the report. False samples either omit one report technique, replace a single-technique report path with an unrelated path, or mix in an unrelated technique path for larger reports.

## Files

- `attack_path_step_selection.jsonl`: 1496 development examples.
- `attack_path_coverage_determination.jsonl`: 2246 development examples.
- `dataset_construction_metadata.jsonl`: audit records with scenario IDs, source files, options, triples, paths, and labels. This file is not intended for fine-tuning.
- `dataset_construction_summary.csv`: source-level and total construction statistics.

The two JSONL files contain only `task`, `instruction`, `input`, and `output` and are compatible with the fine-tuning prompt format. They remain development artifacts rather than the finalized paper corpus.
