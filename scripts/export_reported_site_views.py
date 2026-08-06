#!/usr/bin/env python3
"""Export reviewer-facing views of already reported AttackWeaver results.

This script never estimates or synthesizes measurements.  It filters the
typed manuscript-result table into convenient RQ3/RQ5 CSVs and renders the
five existing RQ7 aggregate rows with their reported sample deviations.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTED = ROOT / "results" / "reported"


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"missing CSV header: {path}")
        return list(reader.fieldnames), list(reader)


def write_view(
    path: Path,
    fieldnames: list[str],
    rows: list[dict[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def export_csv_views() -> None:
    fields, rows = read_csv(REPORTED / "manuscript_results.csv")
    views = {
        REPORTED / "rq3" / "ablation_e3_theia.csv": [
            row
            for row in rows
            if row["RQ"] == "RQ3" and row["Record_Type"] == "Component Ablation"
        ],
        REPORTED / "rq3" / "partition_quality.csv": [
            row
            for row in rows
            if row["RQ"] == "RQ3" and row["Record_Type"] == "Partition Quality"
        ],
        REPORTED / "rq5" / "stage_overhead.csv": [
            row
            for row in rows
            if row["RQ"] == "RQ5"
            and row["Record_Type"] == "Runtime and Resource Overhead"
        ],
    }
    expected = {
        REPORTED / "rq3" / "ablation_e3_theia.csv": 11,
        REPORTED / "rq3" / "partition_quality.csv": 4,
        REPORTED / "rq5" / "stage_overhead.csv": 24,
    }
    actual = {path: len(rows_for_view) for path, rows_for_view in views.items()}
    if actual != expected:
        details = {str(path.relative_to(REPORTED)): count for path, count in actual.items()}
        raise ValueError(f"unexpected exported row counts: {details}")
    for path, rows_for_view in views.items():
        write_view(path, fields, rows_for_view)


def render_rq7() -> None:
    import matplotlib.pyplot as plt

    _, source_rows = read_csv(REPORTED / "rq7_adversarial.csv")
    expected_keys = [
        ("None", "0"),
        ("Provenance Graph Camouflage", "30"),
        ("Provenance Graph Camouflage", "50"),
        ("Query Semantic Dilution", "30"),
        ("Query Semantic Dilution", "50"),
    ]
    rows_by_key = {(row["condition"], row["level_percent"]): row for row in source_rows}
    if len(source_rows) != len(rows_by_key) or set(rows_by_key) != set(expected_keys):
        raise ValueError("RQ7 source conditions do not match the five paper conditions")
    rows = [rows_by_key[key] for key in expected_keys]

    def condition_label(row: dict[str, str]) -> str:
        condition = row["condition"]
        level = row["level_percent"]
        if condition == "None":
            return "Clean"
        short = {
            "Provenance Graph Camouflage": "Camouflage",
            "Query Semantic Dilution": "Dilution",
        }[condition]
        return f"{short}\n{level}%"

    labels = [condition_label(row) for row in rows]
    metrics = (
        ("F1", "f1_mean_percent", "f1_sample_std_percent", "#356a8a"),
        (
            "Coverage",
            "coverage_mean_percent",
            "coverage_sample_std_percent",
            "#b46f38",
        ),
        (
            "Workload reduction",
            "workload_reduction_mean_percent",
            "workload_reduction_sample_std_percent",
            "#64834e",
        ),
    )

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "svg.hashsalt": "attackweaver-rq7-adversarial-robustness",
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8), constrained_layout=True)
    for axis, (title, mean_field, std_field, color) in zip(axes, metrics):
        means = [float(row[mean_field]) for row in rows]
        deviations = [float(row[std_field]) for row in rows]
        positions = list(range(len(rows)))
        axis.errorbar(
            positions,
            means,
            yerr=deviations,
            fmt="o",
            capsize=3,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.8,
            markersize=8,
            elinewidth=1.2,
        )
        axis.set_title(title, fontweight="bold")
        axis.set_ylabel("Rate (%)")
        axis.set_xticks(positions, labels, rotation=22, ha="right")
        axis.set_ylim(45, 100)
        axis.grid(axis="y", alpha=0.2, linewidth=0.7)
        for position, mean in zip(positions, means):
            axis.text(position, mean + 1.2, f"{mean:.2f}", ha="center", va="bottom", fontsize=8)

    figure_dir = REPORTED / "rq7" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    stem = figure_dir / "adversarial_robustness"
    fixed_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
    fig.savefig(
        stem.with_suffix(".png"),
        facecolor="white",
        metadata={"Software": "AttackWeaver"},
    )
    fig.savefig(
        stem.with_suffix(".pdf"),
        facecolor="white",
        metadata={
            "Creator": "AttackWeaver",
            "Producer": "AttackWeaver",
            "CreationDate": fixed_time,
            "ModDate": fixed_time,
        },
    )
    svg_path = stem.with_suffix(".svg")
    fig.savefig(
        svg_path,
        facecolor="white",
        metadata={"Creator": "AttackWeaver", "Date": "2026-01-01"},
    )
    svg_lines = svg_path.read_text(encoding="utf-8").splitlines()
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_lines) + "\n",
        encoding="utf-8",
    )
    plt.close(fig)


def main() -> None:
    export_csv_views()
    render_rq7()


if __name__ == "__main__":
    main()
