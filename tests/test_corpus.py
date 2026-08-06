import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest

from attackweaver.corpus import (
    build_instruction_corpus,
    canonical_payload_sha256,
    deterministic_stratified_select,
    reorder_step_options,
)
from attackweaver.lora import load_jsonl, validate_paper_corpus


SUMMARY_FIELDS = (
    "scenario_id",
    "title",
    "type",
    "platform",
    "technique_count",
    "technique_ids",
    "tactic_count",
    "tactics",
    "adversary_view_command_count",
    "example_commands",
    "host_log_files",
    "network_log_files",
    "cloud_log_files",
    "other_log_files",
    "metadata_path",
)


def _write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def _step_input(dataset: str, suffix: str) -> str:
    return (
        f"Report: report-{suffix}\n"
        f"Dataset: {dataset}\n"
        "ATT&CK techniques: T1001\n"
        "Target technique: T1001\n"
        "Options:\n"
        f"A. evidence-a-{suffix}\n"
        f"B. evidence-b-{suffix}\n"
        f"C. evidence-c-{suffix}\n"
        f"D. evidence-d-{suffix}"
    )


def _mapping_row(scenario_id: str, metadata_path: str) -> dict[str, str]:
    return {
        "scenario_id": scenario_id,
        "title": f"Report {scenario_id}",
        "type": "test",
        "platform": "Linux",
        "technique_count": "1",
        "technique_ids": "T1001",
        "tactic_count": "1",
        "tactics": "TA0001",
        "adversary_view_command_count": "1",
        "example_commands": "observed-command",
        "host_log_files": "1",
        "network_log_files": "0",
        "cloud_log_files": "0",
        "other_log_files": "0",
        "metadata_path": metadata_path,
    }


def _write_fixture(root: Path) -> tuple[Path, tuple[Path, ...]]:
    root.mkdir(parents=True, exist_ok=True)
    source = root / "constructed"
    datasets = (
        ("otrf-security-datasets", "otrf-1"),
        ("aptsdataset", "apt-1"),
        ("splunk-attack-data", "splunk-1"),
    )
    summary_names = (
        "otrf-security-datasets-scenario-summary.csv",
        "aptsdataset-scenario-summary.csv",
        "splunk-attack-data-scenario-summary.csv",
    )
    summary_paths = []
    for (dataset, scenario), name in zip(datasets, summary_names):
        path = root / name
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerow(_mapping_row(scenario, f"{dataset}/{scenario}.yml"))
        summary_paths.append(path)

    step_specs = (
        ("step-000001", "otrf-security-datasets", "otrf-1", "A"),
        ("step-000002", "aptsdataset", "apt-1", "C"),
    )
    step_rows = []
    metadata_rows = []
    for sample_id, dataset, scenario, label in step_specs:
        suffix = sample_id[-1]
        options = {
            option: f"evidence-{option.casefold()}-{suffix}"
            for option in ("A", "B", "C", "D")
        }
        step_rows.append(
            {
                "task": "attack_path_step_selection",
                "instruction": "Select one observed option.",
                "input": _step_input(dataset, suffix),
                "output": label,
            }
        )
        metadata_rows.append(
            {
                "sample_id": sample_id,
                "task": "attack_path_step_selection",
                "dataset": dataset,
                "scenario_id": scenario,
                "technique_ids": ["T1001"],
                "target_technique": "T1001",
                "source_files": [f"{dataset}/{scenario}.log"],
                "label": label,
                "options": options,
                "candidate_triples": [options[key] for key in ("A", "B", "C", "D")],
                "candidate_paths": [],
            }
        )

    coverage_specs = (
        ("coverage-000001", "otrf-security-datasets", "otrf-1", "True"),
        ("coverage-000002", "otrf-security-datasets", "otrf-1", "False"),
        ("coverage-000003", "splunk-attack-data", "splunk-1", "True"),
        ("coverage-000004", "splunk-attack-data", "splunk-1", "False"),
    )
    coverage_rows = []
    for sample_id, dataset, scenario, label in coverage_specs:
        path = f"T1001: actor -> host -> {dataset}/{scenario}.log"
        coverage_rows.append(
            {
                "task": "attack_path_coverage_determination",
                "instruction": "Determine observed path coverage.",
                "input": (
                    f"Report: {scenario}\nDataset: {dataset}\n"
                    f"ATT&CK techniques: T1001\nCandidate paths:\n1. {path}"
                ),
                "output": label,
            }
        )
        metadata_rows.append(
            {
                "sample_id": sample_id,
                "task": "attack_path_coverage_determination",
                "dataset": dataset,
                "scenario_id": scenario,
                "technique_ids": ["T1001"],
                "target_technique": "",
                "source_files": [f"{dataset}/{scenario}.log"],
                "label": label,
                "false_reason": "" if label == "True" else "omits observed path",
                "options": [],
                "candidate_triples": [],
                "candidate_paths": [path],
            }
        )
    _write_jsonl(source / "attack_path_step_selection.jsonl", step_rows)
    _write_jsonl(source / "attack_path_coverage_determination.jsonl", coverage_rows)
    _write_jsonl(source / "dataset_construction_metadata.jsonl", metadata_rows)
    return source, tuple(summary_paths)


def test_option_permutation_remaps_answer_without_changing_evidence() -> None:
    source = _step_input("otrf-security-datasets", "x")
    reordered, answer, old_to_new = reorder_step_options(
        source, "B", ("C", "D", "A", "B")
    )
    assert answer == "D"
    assert old_to_new == {"C": "A", "D": "B", "A": "C", "B": "D"}
    old_lines = {line[3:] for line in source.splitlines() if line[:3] in {"A. ", "B. ", "C. ", "D. "}}
    new_lines = {line[3:] for line in reordered.splitlines() if line[:3] in {"A. ", "B. ", "C. ", "D. "}}
    assert old_lines == new_lines


def test_proportional_stratified_selection_is_exact_and_stable() -> None:
    records = []
    sizes = {("a", "true"): 4, ("a", "false"): 2, ("b", "true"): 2, ("b", "false"): 2}
    for (dataset, label), count in sizes.items():
        for index in range(count):
            records.append(
                {
                    "sample_id": f"{dataset}-{label}-{index}",
                    "dataset": dataset,
                    "label": label,
                }
            )
    first = deterministic_stratified_select(records, target_count=5, seed=7)
    second = deterministic_stratified_select(records, target_count=5, seed=7)
    assert first == second
    assert Counter((row["dataset"], row["label"]) for row in first) == {
        ("a", "true"): 2,
        ("a", "false"): 1,
        ("b", "true"): 1,
        ("b", "false"): 1,
    }


def test_small_build_is_reproducible_and_content_addressed(tmp_path: Path) -> None:
    source, summaries = _write_fixture(tmp_path / "inputs")
    first = build_instruction_corpus(
        source,
        tmp_path / "first",
        mapping_csv_paths=summaries,
        seed=17,
        step_target=3,
        coverage_target=2,
        require_paper_counts=False,
    )
    second = build_instruction_corpus(
        source,
        tmp_path / "second",
        mapping_csv_paths=summaries,
        seed=17,
        step_target=3,
        coverage_target=2,
        require_paper_counts=False,
    )
    for name in (
        "attackweaver_instruction_corpus.jsonl",
        "corpus_provenance.jsonl",
        "report_log_mappings.jsonl",
        "corpus_manifest.json",
    ):
        assert (tmp_path / "first" / name).read_bytes() == (
            tmp_path / "second" / name
        ).read_bytes()

    samples = load_jsonl(first.corpus_path)
    assert validate_paper_corpus(samples, require_paper_counts=False)["counts"] == {
        "step_selection": 3,
        "coverage_determination": 2,
    }
    for sample in samples:
        payload = asdict(sample)
        observed = payload.pop("record_sha256")
        assert observed == canonical_payload_sha256(payload)
    assert sum(1 for _ in first.provenance_path.open(encoding="utf-8")) == 5
    assert sum(1 for _ in first.mapping_path.open(encoding="utf-8")) == 3
    assert first.manifest["outputs"][first.corpus_path.name]["sha256"] == hashlib.sha256(
        first.corpus_path.read_bytes()
    ).hexdigest()
    assert first.manifest == second.manifest


def test_constructor_fails_closed_on_unknown_source_schema(tmp_path: Path) -> None:
    source, summaries = _write_fixture(tmp_path / "inputs")
    step_path = source / "attack_path_step_selection.jsonl"
    rows = [json.loads(line) for line in step_path.read_text(encoding="utf-8").splitlines()]
    rows[0]["unreviewed_field"] = "must not pass"
    _write_jsonl(step_path, rows)
    with pytest.raises(ValueError, match="schema mismatch"):
        build_instruction_corpus(
            source,
            tmp_path / "output",
            mapping_csv_paths=summaries,
            step_target=3,
            coverage_target=2,
            require_paper_counts=False,
        )
