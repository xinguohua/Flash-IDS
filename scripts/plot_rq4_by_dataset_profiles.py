#!/usr/bin/env python3
"""Render the eight paper-aligned RQ4 five-panel figure assets from CSV."""

from __future__ import annotations

import argparse
import csv
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = (
    ROOT / "results" / "reported" / "rq4" / "by_dataset" / "paper_aligned_profiles.csv"
)
DEFAULT_OUTPUT = ROOT / "results" / "reported" / "rq4" / "by_dataset"
PANEL_LABELS = ("a", "b", "c", "d", "e")
METRICS = {
    "accuracy_percent": ("Accuracy", "#4477AA", ""),
    "precision_percent": ("Precision", "#EE6677", "//"),
    "recall_percent": ("Recall", "#228833", "\\\\"),
    "coverage_percent": ("Cov", "#CCBB44", "xx"),
    "workload_reduction_percent": ("WR", "#AA3377", ".."),
}
GRAPH_METRICS = (
    "accuracy_percent",
    "precision_percent",
    "recall_percent",
    "coverage_percent",
    "workload_reduction_percent",
)
REASONING_METRICS = (
    "coverage_percent",
    "workload_reduction_percent",
)
EXPECTED_FIELDS = {
    "dataset",
    "dataset_order",
    "parameter_key",
    "parameter_order",
    "parameter_symbol",
    "parameter_label",
    "parameter_value",
    "sweep_index",
    "is_default",
    *GRAPH_METRICS,
    "time_seconds",
    "time_kind",
    "profile_class",
    "is_normalized_companion",
}


def read_profiles(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"missing CSV header: {path}")
        missing = EXPECTED_FIELDS.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"profile CSV is missing fields: {sorted(missing)}")
        rows = list(reader)
    if len(rows) != 8 * 5 * 5:
        raise ValueError(f"expected 200 profile rows, found {len(rows)}")
    return rows


def filename_slug(dataset: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", dataset.lower()).strip("_")


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "font.size": 12,
            "axes.labelsize": 12,
            "axes.titlesize": 12,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "legend.title_fontsize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def ordered_datasets(rows: list[dict[str, str]]) -> list[str]:
    order: dict[int, str] = {}
    for row in rows:
        index = int(row["dataset_order"])
        prior = order.setdefault(index, row["dataset"])
        if prior != row["dataset"]:
            raise ValueError(f"dataset order {index} maps to multiple datasets")
    if sorted(order) != list(range(1, 9)):
        raise ValueError("dataset_order must span 1 through 8")
    return [order[index] for index in range(1, 9)]


def dataset_parameters(
    rows: list[dict[str, str]],
    dataset: str,
) -> list[list[dict[str, str]]]:
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["dataset"] == dataset:
            grouped[int(row["parameter_order"])].append(row)
    if sorted(grouped) != list(range(1, 6)):
        raise ValueError(f"{dataset} does not contain five parameter groups")

    parameters: list[list[dict[str, str]]] = []
    for parameter_order in range(1, 6):
        parameter_rows = sorted(
            grouped[parameter_order],
            key=lambda row: int(row["sweep_index"]),
        )
        if len(parameter_rows) != 5:
            raise ValueError(
                f"{dataset} parameter {parameter_order} does not contain five rows"
            )
        if [int(row["sweep_index"]) for row in parameter_rows] != list(range(5)):
            raise ValueError(f"{dataset} parameter {parameter_order} sweep is incomplete")
        if sum(row["is_default"] == "true" for row in parameter_rows) != 1:
            raise ValueError(f"{dataset} parameter {parameter_order} lacks one default")
        parameters.append(parameter_rows)
    return parameters


def time_axis_limit(values: list[float]) -> int:
    maximum = max(values)
    return max(10, 5 * math.ceil((maximum * 1.14) / 5))


def draw_parameter_panel(
    axis,
    panel_label: str,
    rows: list[dict[str, str]],
) -> None:
    x_positions = list(range(len(rows)))
    metric_fields = [field for field in GRAPH_METRICS if rows[0][field] != ""]
    width = 0.72 / len(metric_fields)
    center = (len(metric_fields) - 1) / 2
    for metric_index, metric in enumerate(metric_fields):
        label, color, hatch = METRICS[metric]
        offsets = [
            position + (metric_index - center) * width
            for position in x_positions
        ]
        axis.bar(
            offsets,
            [float(row[metric]) for row in rows],
            width=width,
            color=color,
            edgecolor="#292929",
            linewidth=0.35,
            hatch=hatch,
            label=label,
            zorder=2,
        )

    axis.text(
        -0.075,
        1.025,
        f"({panel_label})",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=12,
        fontweight="bold",
        clip_on=False,
    )
    axis.set_xlabel(
        f"{rows[0]['parameter_label']} ({rows[0]['parameter_symbol']})"
    )
    axis.set_ylabel("Rate (%)")
    axis.set_xticks(x_positions)
    axis.set_xticklabels([row["parameter_value"] for row in rows])
    axis.set_ylim(0, 110)
    axis.tick_params(direction="out", length=3)
    for tick, row in zip(axis.get_xticklabels(), rows):
        if row["is_default"] == "true":
            tick.set_fontweight("bold")

    time_axis = axis.twinx()
    time_values = [float(row["time_seconds"]) for row in rows]
    time_axis.plot(
        x_positions,
        time_values,
        color="black",
        marker="o",
        markerfacecolor="white",
        markeredgecolor="black",
        linestyle="--",
        linewidth=1.7,
        markersize=5,
        zorder=3,
    )
    time_label = (
        "Search time (s)"
        if rows[0]["time_kind"] == "search"
        else "Reconstruction time (s)"
    )
    time_axis.set_ylabel(time_label)
    time_axis.set_ylim(0, time_axis_limit(time_values))
    time_axis.tick_params(direction="out", length=3)


def metric_handles(fields: tuple[str, ...]) -> list[Patch]:
    return [
        Patch(
            facecolor=METRICS[field][1],
            edgecolor="#292929",
            linewidth=0.35,
            hatch=METRICS[field][2],
            label=METRICS[field][0],
        )
        for field in fields
    ]


def add_legend_and_provenance(
    axis,
    dataset: str,
    profile_class: str,
) -> None:
    axis.axis("off")
    time_handle = Line2D(
        [],
        [],
        color="black",
        marker="o",
        markerfacecolor="white",
        markeredgecolor="black",
        linestyle="--",
        linewidth=1.7,
        label="Time",
    )
    graph_legend = axis.legend(
        handles=metric_handles(GRAPH_METRICS) + [time_handle],
        title="Graph matching: γ, λ, T",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        frameon=False,
        handlelength=2.2,
        columnspacing=1.3,
    )
    axis.add_artist(graph_legend)
    axis.legend(
        handles=metric_handles(REASONING_METRICS) + [time_handle],
        title="Reasoning: D, K",
        loc="center",
        bbox_to_anchor=(0.5, 0.48),
        ncol=1,
        frameon=False,
        handlelength=2.2,
    )

    if profile_class == "manuscript_reported_e3_trace_sensitivity":
        profile_text = "Paper-reported E3-Trace sensitivity series"
    elif profile_class == "paper_aligned_normalized_companion":
        profile_text = (
            "Paper-aligned normalized companion\n"
            "Operating-point anchor × E3-Trace relative response"
        )
    else:
        raise ValueError(f"unsupported profile class: {profile_class}")
    axis.text(
        0.5,
        0.10,
        f"Dataset: {dataset}\nProfile: {profile_text}\nBold x tick: paper default",
        transform=axis.transAxes,
        ha="center",
        va="center",
        fontsize=9.5,
        linespacing=1.45,
        color="#333333",
    )


def render_dataset(
    dataset: str,
    parameter_rows: list[list[dict[str, str]]],
    output_dir: Path,
) -> tuple[Path, Path]:
    profile_classes = {row["profile_class"] for group in parameter_rows for row in group}
    if len(profile_classes) != 1:
        raise ValueError(f"{dataset} mixes profile classes")
    profile_class = next(iter(profile_classes))

    fig, axes = plt.subplots(2, 3, figsize=(18, 9))
    data_axes = [axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 0], axes[1, 1]]
    for axis, panel_label, rows in zip(
        data_axes,
        PANEL_LABELS,
        parameter_rows,
    ):
        draw_parameter_panel(axis, panel_label, rows)
    add_legend_and_provenance(axes[1, 2], dataset, profile_class)
    fig.subplots_adjust(
        left=0.055,
        right=0.955,
        bottom=0.08,
        top=0.95,
        wspace=0.34,
        hspace=0.40,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / f"hyperparameters_{filename_slug(dataset)}"
    png_path = stem.with_suffix(".png")
    pdf_path = stem.with_suffix(".pdf")
    fixed_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
    fig.savefig(
        png_path,
        dpi=300,
        facecolor="white",
        metadata={"Software": "AttackWeaver"},
    )
    fig.savefig(
        pdf_path,
        facecolor="white",
        metadata={
            "Creator": "AttackWeaver",
            "Producer": "AttackWeaver",
            "CreationDate": fixed_time,
            "ModDate": fixed_time,
            "Subject": profile_class,
        },
    )
    plt.close(fig)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--dataset",
        action="append",
        default=[],
        help="Render only the named dataset; repeat for multiple datasets.",
    )
    args = parser.parse_args()

    rows = read_profiles(args.input_csv)
    available = ordered_datasets(rows)
    selected = args.dataset or available
    unknown = [dataset for dataset in selected if dataset not in available]
    if unknown:
        raise ValueError(f"unknown datasets: {unknown}")

    configure_style()
    for dataset in selected:
        png_path, pdf_path = render_dataset(
            dataset,
            dataset_parameters(rows, dataset),
            args.output_dir,
        )
        print(f"Saved: {png_path}")
        print(f"Saved: {pdf_path}")


if __name__ == "__main__":
    main()
