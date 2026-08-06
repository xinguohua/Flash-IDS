#!/usr/bin/env python3
"""Build paper-aligned RQ4 profiles for the eight dataset release views.

E3-Trace rows are copied losslessly from the five manuscript-reported RQ4
CSVs.  The other seven datasets are normalized companion profiles: each
paper operating-point metric anchors the relative response of the E3-Trace
series.  They are visualization companions, not independent sensitivity
measurements.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTED = ROOT / "results" / "reported"
REFERENCE_DATASET = "E3-Trace"
DATASET_ORDER = (
    "E3-Theia",
    "E3-Trace",
    "E3-Cadets",
    "E3-ClearScope",
    "E5-Theia",
    "E5-Cadets",
    "OpTC",
    "ATLAS",
)


@dataclass(frozen=True)
class ParameterSpec:
    key: str
    symbol: str
    label: str
    source_csv: str
    default_value: str
    time_kind: str
    metric_fields: tuple[str, ...]


PARAMETERS = (
    ParameterSpec(
        key="gamma",
        symbol="γ",
        label="Leiden resolution",
        source_csv="subgraph_size_e3_trace.csv",
        default_value="1.0",
        time_kind="search",
        metric_fields=(
            "accuracy_percent",
            "precision_percent",
            "recall_percent",
            "coverage_percent",
            "workload_reduction_percent",
        ),
    ),
    ParameterSpec(
        key="lambda",
        symbol="λ",
        label="Evidence compactness weight",
        source_csv="evidence_weight_e3_trace.csv",
        default_value="0.3",
        time_kind="search",
        metric_fields=(
            "accuracy_percent",
            "precision_percent",
            "recall_percent",
            "coverage_percent",
            "workload_reduction_percent",
        ),
    ),
    ParameterSpec(
        key="T",
        symbol="T",
        label="Graph-level matching threshold",
        source_csv="matching_threshold_e3_trace.csv",
        default_value="0.4",
        time_kind="search",
        metric_fields=(
            "accuracy_percent",
            "precision_percent",
            "recall_percent",
            "coverage_percent",
            "workload_reduction_percent",
        ),
    ),
    ParameterSpec(
        key="D",
        symbol="D",
        label="Search depth",
        source_csv="search_depth_e3_trace.csv",
        default_value="6",
        time_kind="reconstruction",
        metric_fields=("coverage_percent", "workload_reduction_percent"),
    ),
    ParameterSpec(
        key="K",
        symbol="K",
        label="Search width",
        source_csv="search_width_e3_trace.csv",
        default_value="7",
        time_kind="reconstruction",
        metric_fields=("coverage_percent", "workload_reduction_percent"),
    ),
)

SOURCE_TO_OUTPUT = {
    "accuracy_percent": "accuracy_percent",
    "precision_percent": "precision_percent",
    "recall_percent": "recall_percent",
    "cov_percent": "coverage_percent",
    "wr_percent": "workload_reduction_percent",
    "time_seconds": "time_seconds",
}
OUTPUT_TO_SOURCE = {output: source for source, output in SOURCE_TO_OUTPUT.items()}
ANCHOR_FIELDS = {
    "accuracy_percent": "accuracy_mean",
    "precision_percent": "precision_mean",
    "recall_percent": "recall_mean",
    "coverage_percent": "coverage_mean",
    "workload_reduction_percent": "workload_reduction_mean",
}
OUTPUT_FIELDS = (
    "dataset",
    "dataset_order",
    "release_family",
    "parameter_key",
    "parameter_order",
    "parameter_symbol",
    "parameter_label",
    "parameter_value",
    "sweep_index",
    "is_default",
    "accuracy_percent",
    "precision_percent",
    "recall_percent",
    "coverage_percent",
    "workload_reduction_percent",
    "time_seconds",
    "time_kind",
    "profile_class",
    "provenance_id",
    "is_normalized_companion",
    "reference_dataset",
    "reference_default_parameter_value",
    "reference_csv",
    "anchor_source_csv",
    "anchor_source_objects",
    "anchor_accuracy_percent",
    "anchor_precision_percent",
    "anchor_recall_percent",
    "anchor_coverage_percent",
    "anchor_workload_reduction_percent",
    "anchor_time_seconds",
    "transformation",
)


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"missing CSV header: {path}")
        return list(reader.fieldnames), list(reader)


def file_descriptor(path: Path) -> dict[str, object]:
    payload = path.read_bytes()
    return {
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def same_value(left: str, right: str) -> bool:
    return Decimal(left) == Decimal(right)


def normalized_value(
    anchor: str,
    reference_value: str,
    reference_default: str,
    *,
    percent: bool,
) -> str:
    denominator = Decimal(reference_default)
    if denominator == 0:
        raise ValueError("reference operating-point value must be non-zero")
    value = Decimal(anchor) * Decimal(reference_value) / denominator
    if percent:
        value = min(Decimal("100"), max(Decimal("0"), value))
    return f"{value:.6f}"


def load_anchors(summary_path: Path) -> list[dict[str, str]]:
    fields, rows = read_csv(summary_path)
    required = {
        "dataset",
        "release_family",
        "accuracy_mean",
        "precision_mean",
        "recall_mean",
        "coverage_mean",
        "workload_reduction_mean",
        "search_seconds",
        "reconstruction_seconds",
        "configuration",
        "source_objects",
        "provenance_class",
    }
    missing = required.difference(fields)
    if missing:
        raise ValueError(f"dataset summary is missing fields: {sorted(missing)}")
    if tuple(row["dataset"] for row in rows) != DATASET_ORDER:
        raise ValueError("dataset summary order does not match the eight release views")
    expected_configuration = "gamma=1.0;lambda=0.3;T=0.4;D=6;K=7"
    for row in rows:
        if row["configuration"] != expected_configuration:
            raise ValueError(
                f"unexpected paper configuration for {row['dataset']}: "
                f"{row['configuration']}"
            )
        if row["provenance_class"] != "manuscript_reported_aggregate":
            raise ValueError(
                f"unexpected anchor provenance for {row['dataset']}: "
                f"{row['provenance_class']}"
            )
    return rows


def load_reference_series(
    rq4_dir: Path,
    spec: ParameterSpec,
) -> list[dict[str, str]]:
    path = rq4_dir / spec.source_csv
    fields, rows = read_csv(path)
    required_source_fields = {
        "dataset",
        "parameter_value",
        "time_seconds",
        *(OUTPUT_TO_SOURCE[field] for field in spec.metric_fields),
    }
    missing = required_source_fields.difference(fields)
    if missing:
        raise ValueError(f"{path} is missing fields: {sorted(missing)}")
    if len(rows) != 5 or any(row["dataset"] != REFERENCE_DATASET for row in rows):
        raise ValueError(f"{path} must contain five E3-Trace rows")
    defaults = [
        row
        for row in rows
        if same_value(row["parameter_value"], spec.default_value)
    ]
    if len(defaults) != 1:
        raise ValueError(f"{path} must contain exactly one paper default")
    return rows


def anchor_value(
    anchor: dict[str, str],
    metric: str,
    time_kind: str,
) -> str:
    if metric == "time_seconds":
        return anchor[f"{time_kind}_seconds"]
    return anchor[ANCHOR_FIELDS[metric]]


def build_rows(
    anchors: list[dict[str, str]],
    references: dict[str, list[dict[str, str]]],
) -> list[dict[str, str]]:
    output: list[dict[str, str]] = []
    for dataset_index, anchor in enumerate(anchors, start=1):
        dataset = anchor["dataset"]
        is_companion = dataset != REFERENCE_DATASET
        for parameter_index, spec in enumerate(PARAMETERS, start=1):
            source_rows = references[spec.key]
            default_row = next(
                row
                for row in source_rows
                if same_value(row["parameter_value"], spec.default_value)
            )
            for sweep_index, source_row in enumerate(source_rows):
                values = {
                    "accuracy_percent": "",
                    "precision_percent": "",
                    "recall_percent": "",
                    "coverage_percent": "",
                    "workload_reduction_percent": "",
                    "time_seconds": "",
                }
                for metric in (*spec.metric_fields, "time_seconds"):
                    source_field = OUTPUT_TO_SOURCE[metric]
                    if is_companion:
                        values[metric] = normalized_value(
                            anchor_value(anchor, metric, spec.time_kind),
                            source_row[source_field],
                            default_row[source_field],
                            percent=metric != "time_seconds",
                        )
                    else:
                        values[metric] = source_row[source_field]

                profile_class = (
                    "paper_aligned_normalized_companion"
                    if is_companion
                    else "manuscript_reported_e3_trace_sensitivity"
                )
                provenance_id = (
                    "rq4-paper-aligned-normalized-companion-v1"
                    if is_companion
                    else "rq4-manuscript-reported-e3-trace-v1"
                )
                transformation = (
                    "anchor_times_e3_relative_response_at_paper_default"
                    if is_companion
                    else "identity_from_manuscript_reported_e3_trace_series"
                )
                output.append(
                    {
                        "dataset": dataset,
                        "dataset_order": str(dataset_index),
                        "release_family": anchor["release_family"],
                        "parameter_key": spec.key,
                        "parameter_order": str(parameter_index),
                        "parameter_symbol": spec.symbol,
                        "parameter_label": spec.label,
                        "parameter_value": source_row["parameter_value"],
                        "sweep_index": str(sweep_index),
                        "is_default": str(
                            same_value(
                                source_row["parameter_value"], spec.default_value
                            )
                        ).lower(),
                        **values,
                        "time_kind": spec.time_kind,
                        "profile_class": profile_class,
                        "provenance_id": provenance_id,
                        "is_normalized_companion": str(is_companion).lower(),
                        "reference_dataset": REFERENCE_DATASET,
                        "reference_default_parameter_value": spec.default_value,
                        "reference_csv": f"rq4/{spec.source_csv}",
                        "anchor_source_csv": "website_dataset_summary.csv",
                        "anchor_source_objects": anchor["source_objects"],
                        "anchor_accuracy_percent": anchor["accuracy_mean"],
                        "anchor_precision_percent": anchor["precision_mean"],
                        "anchor_recall_percent": anchor["recall_mean"],
                        "anchor_coverage_percent": anchor["coverage_mean"],
                        "anchor_workload_reduction_percent": anchor[
                            "workload_reduction_mean"
                        ],
                        "anchor_time_seconds": anchor[
                            f"{spec.time_kind}_seconds"
                        ],
                        "transformation": transformation,
                    }
                )
    expected_rows = len(DATASET_ORDER) * len(PARAMETERS) * 5
    if len(output) != expected_rows:
        raise ValueError(f"expected {expected_rows} profile rows, found {len(output)}")
    return output


def write_profiles(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=OUTPUT_FIELDS,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def write_provenance(
    path: Path,
    profiles_path: Path,
    summary_path: Path,
    rq4_dir: Path,
    anchors: list[dict[str, str]],
    references: dict[str, list[dict[str, str]]],
) -> None:
    inputs = {"website_dataset_summary.csv": file_descriptor(summary_path)}
    for spec in PARAMETERS:
        relative = f"rq4/{spec.source_csv}"
        inputs[relative] = file_descriptor(rq4_dir / spec.source_csv)

    provenance = {
        "format_version": "attackweaver-rq4-paper-aligned-profiles-v1",
        "reference_dataset": REFERENCE_DATASET,
        "fixed_defaults": {spec.key: spec.default_value for spec in PARAMETERS},
        "dataset_order": list(DATASET_ORDER),
        "parameter_sweeps": {
            spec.key: {
                "symbol": spec.symbol,
                "label": spec.label,
                "values": [row["parameter_value"] for row in references[spec.key]],
                "default": spec.default_value,
                "time_kind": spec.time_kind,
            }
            for spec in PARAMETERS
        },
        "profile_classes": {
            "manuscript_reported_e3_trace_sensitivity": {
                "dataset": REFERENCE_DATASET,
                "sensitivity_points": 25,
                "method": "identity_from_manuscript_reported_e3_trace_series",
            },
            "paper_aligned_normalized_companion": {
                "datasets": [
                    dataset for dataset in DATASET_ORDER if dataset != REFERENCE_DATASET
                ],
                "independent_sensitivity_measurement": False,
                "purpose": "paper-aligned cross-dataset visualization companion",
                "percent_metric_formula": (
                    "min(100, operating_point_anchor(dataset, metric) * "
                    "E3_Trace(parameter, value, metric) / "
                    "E3_Trace(parameter, paper_default, metric))"
                ),
                "time_formula": (
                    "operating_point_stage_time(dataset) * "
                    "E3_Trace(parameter, value, time) / "
                    "E3_Trace(parameter, paper_default, time)"
                ),
                "stored_decimal_places": 6,
            },
        },
        "operating_point_anchors": [
            {
                "dataset": row["dataset"],
                "release_family": row["release_family"],
                "accuracy_percent": row["accuracy_mean"],
                "precision_percent": row["precision_mean"],
                "recall_percent": row["recall_mean"],
                "coverage_percent": row["coverage_mean"],
                "workload_reduction_percent": row[
                    "workload_reduction_mean"
                ],
                "search_seconds": row["search_seconds"],
                "reconstruction_seconds": row["reconstruction_seconds"],
                "source_objects": row["source_objects"],
                "provenance_class": row["provenance_class"],
            }
            for row in anchors
        ],
        "inputs": inputs,
        "profiles_csv": {
            "path": "rq4/by_dataset/paper_aligned_profiles.csv",
            "records": len(DATASET_ORDER) * len(PARAMETERS) * 5,
            **file_descriptor(profiles_path),
        },
        "expected_figure_stems": [
            "hyperparameters_" + dataset.lower().replace("-", "_")
            for dataset in DATASET_ORDER
        ],
    }
    path.write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--reported-root",
        type=Path,
        default=REPORTED,
        help="Root containing website_dataset_summary.csv and rq4/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Defaults to <reported-root>/rq4/by_dataset.",
    )
    args = parser.parse_args()

    reported_root = args.reported_root.resolve()
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else reported_root / "rq4" / "by_dataset"
    )
    summary_path = reported_root / "website_dataset_summary.csv"
    rq4_dir = reported_root / "rq4"

    anchors = load_anchors(summary_path)
    references = {
        spec.key: load_reference_series(rq4_dir, spec) for spec in PARAMETERS
    }
    rows = build_rows(anchors, references)
    profiles_path = output_dir / "paper_aligned_profiles.csv"
    provenance_path = output_dir / "provenance.json"
    write_profiles(profiles_path, rows)
    write_provenance(
        provenance_path,
        profiles_path,
        summary_path,
        rq4_dir,
        anchors,
        references,
    )
    print(f"Saved: {profiles_path}")
    print(f"Saved: {provenance_path}")


if __name__ == "__main__":
    main()
