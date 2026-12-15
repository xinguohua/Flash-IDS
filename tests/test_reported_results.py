import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

from attackweaver.paper_suite import MANUSCRIPT_SHA256


ROOT = Path(__file__).parents[1]
REPORTED = ROOT / "results" / "reported"
RQ4_DATASET_ORDER = (
    "E3-Theia",
    "E3-Trace",
    "E3-Cadets",
    "E3-ClearScope",
    "E5-Theia",
    "E5-Cadets",
    "OpTC",
    "ATLAS",
)
RQ4_DATASET_STEMS = (
    "hyperparameters_e3_theia",
    "hyperparameters_e3_trace",
    "hyperparameters_e3_cadets",
    "hyperparameters_e3_clearscope",
    "hyperparameters_e5_theia",
    "hyperparameters_e5_cadets",
    "hyperparameters_optc",
    "hyperparameters_atlas",
)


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
    assert len(manifest["files"]) == 43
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


def test_website_dataset_summary_restores_all_release_views() -> None:
    with (REPORTED / "website_dataset_summary.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert tuple(row["dataset"] for row in rows) == RQ4_DATASET_ORDER
    assert {row["configuration"] for row in rows} == {
        "gamma=1.0;lambda=0.3;T=0.4;D=6;K=7"
    }
    assert {row["provenance_class"] for row in rows} == {
        "manuscript_reported_aggregate"
    }
    expected = {
        "E3-Theia": (99.56, 97.75, 97.89, 97.82, 89.90, 58.70, 17, 27),
        "E3-Trace": (99.55, 97.84, 97.67, 97.75, 91.29, 57.85, 17, 27),
        "E3-Cadets": (99.68, 98.64, 98.13, 98.39, 89.34, 58.03, 17, 27),
        "E3-ClearScope": (99.70, 98.91, 98.13, 98.52, 97.56, 64.47, 17, 27),
        "E5-Theia": (97.80, 84.38, 95.78, 89.72, 93.81, 47.74, 21, 28),
        "E5-Cadets": (98.50, 89.41, 95.88, 92.53, 89.59, 47.78, 21, 28),
        "OpTC": (98.26, 88.24, 95.26, 91.62, 90.12, 32.57, 23, 30),
        "ATLAS": (99.66, 98.64, 97.91, 98.27, 95.74, 63.37, 16, 19),
    }
    columns = (
        "accuracy_mean",
        "precision_mean",
        "recall_mean",
        "f1_mean",
        "coverage_mean",
        "workload_reduction_mean",
        "search_seconds",
        "reconstruction_seconds",
    )
    assert {
        row["dataset"]: tuple(float(row[column]) for column in columns)
        for row in rows
    } == expected


def test_rq4_dataset_profiles_preserve_reported_defaults_and_provenance() -> None:
    profile_path = REPORTED / "rq4" / "by_dataset" / "sensitivity.csv"
    with profile_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    with (REPORTED / "website_dataset_summary.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        summaries = {
            row["dataset"]: row for row in csv.DictReader(handle)
        }

    assert len(rows) == 200
    assert tuple(dict.fromkeys(row["dataset"] for row in rows)) == RQ4_DATASET_ORDER
    assert {row["parameter_key"] for row in rows} == {
        "gamma",
        "lambda",
        "T",
        "D",
        "K",
    }
    for dataset in RQ4_DATASET_ORDER:
        dataset_rows = [row for row in rows if row["dataset"] == dataset]
        assert len(dataset_rows) == 25
        assert sum(row["is_default"] == "true" for row in dataset_rows) == 5

    with (profile_path.parent / "RQ4.csv").open(encoding="utf-8", newline="") as handle:
        supplied = list(csv.DictReader(handle))

    def key(row):
        return row["dataset"], row["parameter_key"], row["sweep_index"]

    inputs = {key(row): row for row in supplied}
    assert len(inputs) == len(supplied) == 160
    assert len({key(row) for row in rows}) == 200
    assert {key(row) for row in rows if row["is_default"] == "false"} == set(inputs)
    for row in rows:
        if row["is_default"] == "true":
            assert row["source"] == "website_dataset_summary.csv"
            assert row["sweep_index"] == "2"
        else:
            assert row["source"] == "RQ4.csv"
            for field, value in inputs[key(row)].items():
                if field == "parameter_value":
                    assert Decimal(row[field]) == Decimal(value)
                else:
                    assert row[field] == value

    metric_fields = {
        "accuracy_percent": "accuracy_mean",
        "precision_percent": "precision_mean",
        "recall_percent": "recall_mean",
        "coverage_percent": "coverage_mean",
        "workload_reduction_percent": "workload_reduction_mean",
    }
    for row in rows:
        if row["is_default"] != "true":
            continue
        summary = summaries[row["dataset"]]
        available_metrics = (
            metric_fields
            if row["parameter_key"] in {"gamma", "lambda", "T"}
            else {
                "coverage_percent": "coverage_mean",
                "workload_reduction_percent": "workload_reduction_mean",
            }
        )
        for profile_field, summary_field in available_metrics.items():
            assert Decimal(row[profile_field]) == Decimal(summary[summary_field])
        time_field = (
            "search_seconds"
            if row["parameter_key"] in {"gamma", "lambda", "T"}
            else "reconstruction_seconds"
        )
        assert Decimal(row["time_seconds"]) == Decimal(summary[time_field])


def test_rq4_dataset_figures_and_website_carousel_are_complete() -> None:
    figure_dir = REPORTED / "rq4" / "by_dataset"
    website = (ROOT / "website" / "hyperparameters.html").read_text(
        encoding="utf-8"
    )
    manifest = json.loads((REPORTED / "manifest.json").read_text(encoding="utf-8"))
    for stem in RQ4_DATASET_STEMS:
        png_path = figure_dir / f"{stem}.png"
        pdf_path = figure_dir / f"{stem}.pdf"
        png = png_path.read_bytes()
        pdf = pdf_path.read_bytes()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        assert int.from_bytes(png[16:20], "big") == 5400
        assert int.from_bytes(png[20:24], "big") == 2700
        assert pdf.startswith(b"%PDF-")
        assert len(pdf) > 10_000
        for suffix in ("png", "pdf"):
            relative = f"rq4/by_dataset/{stem}.{suffix}"
            assert relative in manifest["files"]

    visible = {"hyperparameters_e5_theia", "hyperparameters_e5_cadets",
               "hyperparameters_atlas", "hyperparameters_optc"}
    for stem in RQ4_DATASET_STEMS:
        assert (f"rq4/by_dataset/{stem}.png" in website) == (stem in visible)
    assert website.count("data-src=") == 4
    assert "<a " not in website
    assert 'id="figure-image"' in website
    assert 'id="figure-link"' not in website
    assert "Open full resolution" not in website
    assert " download=" not in website
