import json

import pytest

from attackweaver.cli import main


def test_demo_is_grounded_and_offline(capsys) -> None:
    assert main(["demo"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["termination"] == "covered"
    observed_ids = {
        triple["edge_id"]
        for path in payload["paths"]
        for triple in path["observed_triples"]
    }
    returned_ids = {edge_id for path in payload["paths"] for edge_id in path["edge_ids"]}
    assert returned_ids <= observed_ids


def test_reason_reads_only_supplied_candidate_ids(tmp_path, capsys) -> None:
    triples = tmp_path / "triples.jsonl"
    triples.write_text(
        json.dumps(
            {
                "edge_id": "only-edge",
                "source": "a",
                "relation": "EXEC",
                "target": "b",
                "timestamp": 1,
                "score": 1,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        main(
            [
                "reason",
                "--triples",
                str(triples),
                "--report",
                "execute",
                "--anchor",
                "a",
                "--required-relation",
                "EXEC",
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["paths"][0]["edge_ids"] == ["only-edge"]


def test_validate_corpus_uses_explicit_evaluation_manifest(tmp_path, capsys) -> None:
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(
        json.dumps(
            {
                "sample_id": "train-1",
                "task": "step_selection",
                "instruction": "Choose an observed candidate.",
                "input": "Report and candidates",
                "output": "A",
                "source_dataset": "training-source",
                "record_sha256": "a" * 64,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    evaluation_manifest = tmp_path / "evaluation.json"
    evaluation_manifest.write_text(
        json.dumps(
            {
                "source_ids": ["heldout-source"],
                "record_sha256": ["b" * 64],
            }
        ),
        encoding="utf-8",
    )

    assert (
        main(
            [
                "validate-corpus",
                str(corpus),
                "--allow-nonpaper-counts",
                "--evaluation-manifest",
                str(evaluation_manifest),
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["evaluation_manifest"]["source_id_count"] == 1

    corpus.write_text(
        json.dumps(
            {
                "sample_id": "train-1",
                "task": "step_selection",
                "instruction": "Choose an observed candidate.",
                "input": "Report and candidates",
                "output": "A",
                "source_dataset": "training-source",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc_info:
        main(
            [
                "validate-corpus",
                str(corpus),
                "--allow-nonpaper-counts",
                "--evaluation-manifest",
                str(evaluation_manifest),
            ]
        )
    assert exc_info.value.code == 2
    assert "lack record_sha256" in capsys.readouterr().err
