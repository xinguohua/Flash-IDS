import csv
import hashlib
import json
from pathlib import Path

from attackweaver.paper_suite import MANUSCRIPT_SHA256


ROOT = Path(__file__).parents[1]
REPORTED = ROOT / "results" / "reported"


def _parameter_values(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 5
    assert {row["dataset"] for row in rows} == {"E3-Trace"}
    return [float(row["parameter_value"]) for row in rows]


def test_reported_rq4_series_exactly_match_execution_grid() -> None:
    paper = json.loads((ROOT / "configs" / "paper.json").read_text(encoding="utf-8"))
    sweeps = paper["evaluation"]["sweeps"]
    sources = {
        "gamma": "subgraph_size_e3_trace.csv",
        "lambda": "evidence_weight_e3_trace.csv",
        "threshold": "matching_threshold_e3_trace.csv",
        "max_depth": "search_depth_e3_trace.csv",
        "top_k": "search_width_e3_trace.csv",
    }
    for parameter, filename in sources.items():
        assert _parameter_values(REPORTED / "rq4" / filename) == [
            float(value) for value in sweeps[parameter]
        ]


def test_reported_master_table_is_typed_and_complete() -> None:
    with (REPORTED / "manuscript_results.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 296
    assert {row["Provenance_Class"] for row in rows} == {
        "manuscript_reported_aggregate"
    }
    assert {f"RQ{index}" for index in range(1, 8)} <= {
        row["RQ"] for row in rows
    }
    assert all(row["Record_ID"] for row in rows)
    object_to_rq = {
        "tab:accrute": "RQ1",
        "tab:interpretation_auc": "RQ2",
        "tab:abluty": "RQ3",
        "fig:param_analysis": "RQ4",
        "tab:perform": "RQ5",
        "tab:method_comparison": "RQ6",
        "tab:llm_backend_cost": "RQ6",
        "tab:adversarial_attack": "RQ7",
    }
    for row in rows:
        if row["Paper_Object"] in object_to_rq:
            assert row["RQ"] == object_to_rq[row["Paper_Object"]]
    rq2 = [row for row in rows if row["RQ"] == "RQ2"]
    assert len(rq2) == 20
    assert {row["Method_or_Variant"] for row in rq2} == {
        "GNNExplainer",
        "PGExplainer",
        "CGIB",
        "AttackWeaver",
    }
    assert all(row["Reported_Edge_ROC_AUC_pct"] for row in rq2)
    rq3_table = [
        row for row in rows if row["Paper_Object"] == "tab:abluty"
    ]
    rq3_cf1 = [
        row for row in rows if row["Paper_Object"] == "fig:partition_quality"
    ]
    assert len(rq3_table) == 11
    assert len(rq3_cf1) == 4
    assert all(row["Reported_Community_F1_pct"] for row in rq3_cf1)
    rq4 = [row for row in rows if row["RQ"] == "RQ4"]
    assert len(rq4) == 25
    assert {row["Parameter"] for row in rq4} == {
        "Leiden Resolution",
        "Evidence Compactness Weight",
        "Graph-level Matching Threshold",
        "Search Depth",
        "Search Width",
    }
    rq5 = [row for row in rows if row["Paper_Object"] == "tab:perform"]
    assert len(rq5) == 24
    assert {row["Method_or_Variant"] for row in rq5} == {
        "Poirot",
        "DeepHunter",
        "ProvG-Searcher",
        "IsoNet++",
        "APT-CGLP",
        "AttackWeaver",
    }
    scalability = [
        row for row in rows if row["Paper_Object"] == "fig:scalability"
    ]
    assert len(scalability) == 6
    assert [int(row["Parameter_Value"]) for row in scalability] == [
        10,
        20,
        30,
        40,
        50,
        60,
    ]

    with (REPORTED / "rq7_adversarial.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rq7 = list(csv.DictReader(handle))
    assert len(rq7) == 5
    assert {row["level_percent"] for row in rq7} == {"0", "30", "50"}
    assert {row["provenance_class"] for row in rq7} == {
        "manuscript_reported_aggregate"
    }


def test_reported_manifest_binds_every_payload() -> None:
    manifest = json.loads((REPORTED / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format_version"] == "attackweaver-reported-results-v1"
    assert manifest["source_manuscript_sha256"] == MANUSCRIPT_SHA256
    assert len(manifest["files"]) == 24
    for relative, descriptor in manifest["files"].items():
        path = REPORTED / relative
        payload = path.read_bytes()
        assert len(payload) == descriptor["bytes"]
        assert hashlib.sha256(payload).hexdigest() == descriptor["sha256"]
        if path.suffix == ".csv":
            with path.open(newline="", encoding="utf-8") as handle:
                assert sum(1 for _ in csv.DictReader(handle)) == descriptor["records"]


def test_reported_rq5_scalability_has_all_six_paper_points() -> None:
    with (REPORTED / "rq5" / "scalability_optc.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert [int(row["audit_log_volume_gb"]) for row in rows] == [
        10,
        20,
        30,
        40,
        50,
        60,
    ]
    assert float(rows[0]["partition_time_seconds"]) == 67.8
    assert float(rows[-1]["partition_time_seconds"]) == 275.6
    assert {row["provenance_class"] for row in rows} == {
        "manuscript_reported_aggregate"
    }
