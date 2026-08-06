#!/usr/bin/env python3
"""Refresh byte identities for the curated manuscript-result payloads."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTED = ROOT / "results" / "reported"
SHA256 = re.compile(r"^[0-9a-f]{64}$")

PAYLOADS = (
    "manuscript_results.csv",
    "website_dataset_summary.csv",
    "rq3/ablation_e3_theia.csv",
    "rq3/figures/community_f1.pdf",
    "rq3/figures/community_f1.png",
    "rq3/partition_quality.csv",
    "rq4/evidence_weight_e3_trace.csv",
    "rq4/figures/hyperparameters_e3_trace.pdf",
    "rq4/figures/hyperparameters_e3_trace.png",
    "rq4/matching_threshold_e3_trace.csv",
    "rq4/search_depth_e3_trace.csv",
    "rq4/search_width_e3_trace.csv",
    "rq4/subgraph_size_e3_trace.csv",
    "rq5/figures/scalability_memory.pdf",
    "rq5/figures/scalability_memory.png",
    "rq5/figures/scalability_memory.svg",
    "rq5/figures/scalability_runtime.pdf",
    "rq5/figures/scalability_runtime.png",
    "rq5/figures/scalability_runtime.svg",
    "rq5/scalability_optc.csv",
    "rq5/stage_overhead.csv",
    "rq7/figures/adversarial_robustness.pdf",
    "rq7/figures/adversarial_robustness.png",
    "rq7/figures/adversarial_robustness.svg",
    "rq7_adversarial.csv",
)


def csv_record_count(path: Path) -> int:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        try:
            next(reader)
        except StopIteration as error:
            raise ValueError(f"empty CSV payload: {path}") from error
        return sum(1 for _ in reader)


def descriptor(path: Path) -> dict[str, object]:
    payload = path.read_bytes()
    value: dict[str, object] = {
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    if path.suffix == ".csv":
        value["records"] = csv_record_count(path)
    return value


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manuscript-sha256", required=True)
    args = parser.parse_args()
    if SHA256.fullmatch(args.manuscript_sha256) is None:
        raise ValueError("--manuscript-sha256 must be lower-case SHA-256")

    files = {relative: descriptor(REPORTED / relative) for relative in PAYLOADS}
    manifest = {
        "format_version": "attackweaver-reported-results-v1",
        "source_manuscript_sha256": args.manuscript_sha256,
        "provenance_class": "manuscript_reported_aggregate",
        "files": files,
    }
    (REPORTED / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
