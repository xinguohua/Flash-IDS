from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping, Tuple

import pytest

import attackweaver.paper_point_recipe_factory as factory
from attackweaver.observation_domain import observation_domain_sha256
from attackweaver.paper_suite import PaperRunPoint, build_paper_suite_plan
from attackweaver.scenario_evaluation import GroundTruthArtifact


def _canonical(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8") + b"\n"


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_canonical(value))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _flags(command: Mapping[str, object]) -> Mapping[str, object]:
    arguments = command["arguments"]
    assert isinstance(arguments, list)
    result = {}
    index = 0
    while index < len(arguments):
        token = arguments[index]
        if (
            isinstance(token, Mapping)
            and set(token) == {"literal"}
            and isinstance(token["literal"], str)
            and token["literal"].startswith("--")
        ):
            following = None if index + 1 >= len(arguments) else arguments[index + 1]
            if (
                isinstance(following, Mapping)
                and set(following) == {"literal"}
                and isinstance(following["literal"], str)
                and following["literal"].startswith("--")
            ):
                result[token["literal"]] = None
                index += 1
            elif following is None:
                result[token["literal"]] = None
                index += 1
            else:
                result[token["literal"]] = following
                index += 2
        else:
            index += 1
    return result


@dataclass(frozen=True)
class _TinyPlan:
    points: Tuple[PaperRunPoint, ...]
    plan_sha256: str
    input_sha256: Mapping[str, str]


def _synthetic_catalog_for_points(
    points: Tuple[PaperRunPoint, ...], *, plan_sha256: str = "d" * 64
):
    """Build a structurally valid catalog whose comparison inputs are shared.

    Learned artifacts are intentionally seed-specific.  Evaluation sources and
    policies are not, which lets negative tests change exactly one controlled
    input without accidentally relying on another point in the 2,220-cell plan.
    """

    plan = _TinyPlan(
        points=points,
        plan_sha256=plan_sha256,
        input_sha256={"fixture": "e" * 64},
    )
    bindings = {}

    def bind(name: str, size: int = 1) -> str:
        if name not in bindings:
            bindings[name] = {
                "bytes": size,
                "path": "synthetic/" + hashlib.sha256(name.encode()).hexdigest() + ".bin",
                "sha256": hashlib.sha256(("content:" + name).encode()).hexdigest(),
            }
        return name

    rows = {}
    for point in points:
        requirements = factory.point_catalog_requirements(point)
        common = {}
        for role in requirements["point_roles"]:
            if role == "domain":
                name = f"domain:{point.rq}:{point.unit_id}"
            elif role == "volume_source":
                size = int(point.condition.split("=", 1)[1]) * 1_000_000_000
                common[role] = bind(f"volume:{point.condition}", size)
                continue
            elif role == "volume_slice":
                name = f"slice:{point.condition}"
            elif role in {"edge_labels", "prediction_policy"}:
                name = f"shared:{point.rq}:{point.unit_id}:{role}"
            elif role in {
                "adapter_manifest",
                "matcher",
                "matcher_manifest",
                "transe",
            }:
                name = f"learned:{point.rq}:{point.unit_id}:{point.seed}:{role}"
            elif role in {"baseline_checkpoint", "baseline_manifest"}:
                name = (
                    f"learned:{point.rq}:{point.unit_id}:{point.method}:"
                    f"{point.seed}:{role}"
                )
            else:
                name = f"common:{point.rq}:{point.unit_id}:{point.method}:{role}"
            common[role] = bind(name)
        contract = factory.scenario_contract(point)
        scenario_ids = list(contract["allowed_scenario_ids"])
        if contract["coverage"] == "single":
            scenario_ids = scenario_ids[:1]
        jobs = [
            {
                "assets": {
                    role: bind(f"scenario:{scenario_id}:{role}")
                    for role in requirements["scenario_roles"]
                },
                "scenario_id": scenario_id,
            }
            for scenario_id in scenario_ids
        ]
        rows[point.run_id] = {
            "assets": common,
            "scenario_jobs": jobs,
            "timeout_seconds": 60,
        }
    return plan, {
        "assets": bindings,
        "format_version": factory.ASSET_CATALOG_VERSION,
        "plan_sha256": plan.plan_sha256,
        "points": rows,
    }


def _two_seed_points(rq: str, predicate) -> Tuple[PaperRunPoint, PaperRunPoint]:
    full = build_paper_suite_plan(Path(__file__).resolve().parents[1])
    candidates = [point for point in full.points if point.rq == rq and predicate(point)]
    first = candidates[0]
    same_cell = [
        point
        for point in candidates
        if (
            point.table,
            point.unit_id,
            point.method,
            point.condition,
        )
        == (first.table, first.unit_id, first.method, first.condition)
    ]
    by_seed = {point.seed: point for point in same_cell}
    seeds = sorted(by_seed)[:2]
    assert len(seeds) == 2
    return by_seed[seeds[0]], by_seed[seeds[1]]


def _same_seed_comparison_points(rq: str) -> Tuple[PaperRunPoint, PaperRunPoint]:
    full = build_paper_suite_plan(Path(__file__).resolve().parents[1])
    first = next(point for point in full.points if point.rq == rq and point.seed == 2026)
    candidates = [
        point
        for point in full.points
        if point.rq == rq
        and point.seed == first.seed
        and point.table == first.table
        and point.unit_id == first.unit_id
    ]
    assert len(candidates) >= 2
    return candidates[0], candidates[1]


def _real_multiscenario_fixture(tmp_path: Path):
    scenario_ids = tuple(
        factory.scenario_contract(
            PaperRunPoint(
                rq="RQ3",
                table="tab:abluty",
                unit_id="E3-Theia",
                method="full",
                condition="component-ablation",
                seed=2026,
                metrics=(
                    "graph.precision",
                    "graph.recall",
                    "node.coverage",
                    "node.workload_reduction",
                ),
                entrypoint="attackweaver execute-paper-point",
            )
        )["allowed_scenario_ids"]
    )
    point = PaperRunPoint(
        rq="RQ3",
        table="tab:abluty",
        unit_id="E3-Theia",
        method="full",
        condition="component-ablation",
        seed=2026,
        metrics=(
            "graph.precision",
            "graph.recall",
            "node.coverage",
            "node.workload_reduction",
        ),
        entrypoint="attackweaver execute-paper-point",
    )
    plan = _TinyPlan(
        points=(point,),
        plan_sha256="a" * 64,
        input_sha256={"fixture": "b" * 64},
    )
    bindings = {}

    def add(name: str, content: bytes):
        relative = f"inputs/{hashlib.sha256(name.encode()).hexdigest()}.bin"
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        bindings[name] = {
            "bytes": len(content),
            "path": relative,
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        return name

    truth_names = {}
    truths = {}
    dataset_sha = _digest("fixture-dataset")
    for scenario_id in scenario_ids:
        scenario_sha = _digest("scenario:" + scenario_id)
        truth = GroundTruthArtifact(
            scenario_id=scenario_id,
            dataset_id="E3-Theia",
            scenario_sha256=scenario_sha,
            dataset_sha256=dataset_sha,
            source_sha256={"dataset": dataset_sha, "scenario": scenario_sha},
            all_node_ids=(f"{scenario_id}:attack", f"{scenario_id}:benign"),
            attack_node_ids=(f"{scenario_id}:attack",),
            graph_pair_labels=None,
        )
        name = f"truth:{scenario_id}"
        add(name, _canonical(truth.to_dict()))
        truth_names[scenario_id] = name
        truths[scenario_id] = truth

    source_assets = {
        truth_names[scenario_id]: {
            "file_sha256": bindings[truth_names[scenario_id]]["sha256"],
            "kind": "ground_truth",
            "semantic_sha256": truths[scenario_id].artifact_sha256,
        }
        for scenario_id in scenario_ids
    }
    domain = {
        "community_truth": None,
        "domain_sha256": "",
        "edge_labels": None,
        "format_version": "attackweaver.observation-domain.v1",
        "graph_labels": None,
        "llm_policy": {
            "completion_cost_per_million_usd": None,
            "pricing_asset_name": None,
            "prompt_cost_per_million_usd": None,
            "required": False,
        },
        "node_labels": [
            {
                "label": node_id in truths[scenario_id].attack_node_ids,
                "node_id": node_id,
                "scenario_id": scenario_id,
                "source_asset_name": truth_names[scenario_id],
            }
            for scenario_id in scenario_ids
            for node_id in truths[scenario_id].all_node_ids
        ],
        "required_stages": [],
        "scenario_ids": list(scenario_ids),
        "source_assets": source_assets,
        "unit_id": "E3-Theia",
    }
    domain["domain_sha256"] = observation_domain_sha256(domain)
    add("domain", _canonical(domain))

    requirements = factory.point_catalog_requirements(point)
    common = {}
    for role in requirements["point_roles"]:
        if role == "domain":
            common[role] = "domain"
        else:
            common[role] = add(f"common:{role}", (role + "\n").encode())
    jobs = []
    for scenario_id in scenario_ids:
        assets = {}
        for role in requirements["scenario_roles"]:
            if role == "ground_truth":
                assets[role] = truth_names[scenario_id]
            else:
                name = f"{scenario_id}:{role}"
                assets[role] = add(name, (name + "\n").encode())
        jobs.append({"assets": assets, "scenario_id": scenario_id})
    catalog = {
        "assets": bindings,
        "format_version": factory.ASSET_CATALOG_VERSION,
        "plan_sha256": plan.plan_sha256,
        "points": {
            point.run_id: {
                "assets": common,
                "scenario_jobs": jobs,
                "timeout_seconds": 60,
            }
        },
    }
    plan_path = tmp_path / "plan.json"
    catalog_path = tmp_path / "catalog.json"
    _write(plan_path, {"fixture": True})
    _write(catalog_path, catalog)
    return plan, catalog, plan_path, catalog_path


def _rq6_shared_domain_fixture(tmp_path: Path):
    full = build_paper_suite_plan(Path(__file__).resolve().parents[1])
    baseline = next(
        point
        for point in full.points
        if point.rq == "RQ6" and point.method == "Poirot" and point.seed == 2026
    )
    attackweaver = next(
        point
        for point in full.points
        if point.rq == "RQ6"
        and point.method == "AttackWeaver-Qwen2.5-14B-LoRA"
        and point.seed == baseline.seed
        and point.unit_id == baseline.unit_id
    )
    plan = _TinyPlan(
        points=(baseline, attackweaver),
        plan_sha256="7" * 64,
        input_sha256={"fixture": "8" * 64},
    )
    bindings = {}

    def add(name: str, content: bytes) -> str:
        relative = f"inputs/{hashlib.sha256(name.encode()).hexdigest()}.bin"
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        bindings[name] = {
            "bytes": len(content),
            "path": relative,
            "sha256": hashlib.sha256(content).hexdigest(),
        }
        return name

    scenario_id = str(factory.scenario_contract(baseline)["allowed_scenario_ids"][0])
    scenario_sha = _digest("rq6-scenario")
    dataset_sha = _digest("rq6-dataset")
    truth = GroundTruthArtifact(
        scenario_id=scenario_id,
        dataset_id=baseline.unit_id,
        scenario_sha256=scenario_sha,
        dataset_sha256=dataset_sha,
        source_sha256={"dataset": dataset_sha, "scenario": scenario_sha},
        all_node_ids=("attack-node", "benign-node"),
        attack_node_ids=("attack-node",),
        graph_pair_labels={"pair-negative": False, "pair-positive": True},
    )
    truth_name = add("rq6:truth", _canonical(truth.to_dict()))
    source_assets = {
        truth_name: {
            "file_sha256": bindings[truth_name]["sha256"],
            "kind": "ground_truth",
            "semantic_sha256": truth.artifact_sha256,
        }
    }
    domain = {
        "community_truth": None,
        "domain_sha256": "",
        "edge_labels": None,
        "format_version": "attackweaver.observation-domain.v1",
        "graph_labels": None,
        # Pricing is an execution input of the AttackWeaver backend, not a
        # property of the label universe shared with a non-LLM baseline.
        "llm_policy": {
            "completion_cost_per_million_usd": None,
            "pricing_asset_name": None,
            "prompt_cost_per_million_usd": None,
            "required": False,
        },
        "node_labels": [
            {
                "label": node_id in truth.attack_node_ids,
                "node_id": node_id,
                "scenario_id": scenario_id,
                "source_asset_name": truth_name,
            }
            for node_id in truth.all_node_ids
        ],
        # This is the union across the baseline and LLM-backed recipes.  The
        # baseline executor selects an empty subset; the LLM point selects this
        # one measured stage.
        "required_stages": ["reconstruction"],
        "scenario_ids": [scenario_id],
        "source_assets": source_assets,
        "unit_id": baseline.unit_id,
    }
    domain["domain_sha256"] = observation_domain_sha256(domain)
    domain_name = add("rq6:shared-domain", _canonical(domain))

    shared_scenario_assets = {}
    scenario_roles = set(factory.point_catalog_requirements(baseline)["scenario_roles"])
    assert scenario_roles == set(
        factory.point_catalog_requirements(attackweaver)["scenario_roles"]
    )
    for role in sorted(scenario_roles):
        if role == "ground_truth":
            shared_scenario_assets[role] = truth_name
        else:
            shared_scenario_assets[role] = add(
                f"rq6:scenario:{role}", (f"{role}\n").encode()
            )

    rows = {}
    shared_transe = add("rq6:transe", b"transe\n")
    for point in plan.points:
        common = {}
        for role in factory.point_catalog_requirements(point)["point_roles"]:
            if role == "domain":
                common[role] = domain_name
            elif role == "transe":
                common[role] = shared_transe
            else:
                common[role] = add(
                    f"rq6:{point.method}:{role}", (f"{point.method}:{role}\n").encode()
                )
        rows[point.run_id] = {
            "assets": common,
            "scenario_jobs": [
                {"assets": dict(shared_scenario_assets), "scenario_id": scenario_id}
            ],
            "timeout_seconds": 60,
        }
    catalog = {
        "assets": bindings,
        "format_version": factory.ASSET_CATALOG_VERSION,
        "plan_sha256": plan.plan_sha256,
        "points": rows,
    }
    plan_path = tmp_path / "rq6-plan.json"
    catalog_path = tmp_path / "rq6-catalog.json"
    _write(plan_path, {"fixture": True})
    _write(catalog_path, catalog)
    return plan, catalog, plan_path, catalog_path, baseline, attackweaver


def test_materializer_measures_multiscenario_inputs_and_publishes_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, _catalog, plan_path, catalog_path = _real_multiscenario_fixture(tmp_path)
    monkeypatch.setattr(
        factory.PaperSuitePlan,
        "from_dict",
        classmethod(lambda cls, payload: plan),
    )
    repository_root = Path(__file__).resolve().parents[1]
    output = tmp_path / "bundle"
    bundle = factory.materialize_recipe_bundle(
        plan_path,
        catalog_path,
        repository_root=repository_root,
        asset_root=tmp_path,
        output_dir=output,
    )
    assert bundle["recipe_count"] == 1
    assert output.is_dir()
    recipe_path = output / "recipes" / f"{plan.points[0].run_id}.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    commands = recipe["stages"][0]["commands"]
    assert [row["subcommand"] for row in commands] == [
        "materialize-community-domain",
        "hunt",
        "materialize-community-domain",
        "hunt",
        "materialize-community-domain",
        "hunt",
        "merge-observation-domains",
    ]
    assert len(recipe["final"]["predictions"]) == 3
    assert recipe["domain"]["output"] == "runtime_observation_domain"
    assert all("output" in row for row in recipe["ground_truth"])
    assets = json.loads((output / "paper-cell-assets.json").read_text())
    assert factory.GENERATED_SOURCE_TREE_ASSET in assets["assets"]
    assert f"recipe:{plan.points[0].run_id}" in assets["assets"]
    assert all(set(row) == {"path", "sha256"} for row in assets["assets"].values())
    with pytest.raises(ValueError, match="already exists"):
        factory.materialize_recipe_bundle(
            plan_path,
            catalog_path,
            repository_root=repository_root,
            asset_root=tmp_path,
            output_dir=output,
        )


def test_rq6_baseline_and_llm_materialize_one_shared_observation_domain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (
        plan,
        catalog,
        plan_path,
        catalog_path,
        baseline,
        attackweaver,
    ) = _rq6_shared_domain_fixture(tmp_path)
    monkeypatch.setattr(
        factory.PaperSuitePlan,
        "from_dict",
        classmethod(lambda cls, payload: plan),
    )
    output = tmp_path / "rq6-bundle"
    result = factory.materialize_recipe_bundle(
        plan_path,
        catalog_path,
        repository_root=Path(__file__).resolve().parents[1],
        asset_root=tmp_path,
        output_dir=output,
    )
    assert result["recipe_count"] == 2
    baseline_recipe = json.loads(
        (output / "recipes" / f"{baseline.run_id}.json").read_text(encoding="utf-8")
    )
    llm_recipe = json.loads(
        (output / "recipes" / f"{attackweaver.run_id}.json").read_text(
            encoding="utf-8"
        )
    )
    assert baseline_recipe["domain"] == llm_recipe["domain"]
    assert baseline_recipe["pricing"] is None
    assert llm_recipe["pricing"]["asset_name"].endswith(":pricing")

    changed = deepcopy(catalog)
    original_domain = changed["points"][attackweaver.run_id]["assets"]["domain"]
    replacement = "rq6:different-domain-name"
    original_binding = changed["assets"][original_domain]
    changed["assets"][replacement] = {
        **original_binding,
        "path": "inputs/" + hashlib.sha256(replacement.encode()).hexdigest() + ".bin",
    }
    changed["points"][attackweaver.run_id]["assets"]["domain"] = replacement
    with pytest.raises(ValueError, match="RQ6.*comparability invariant"):
        factory.preflight_recipe_catalog(plan, changed)


def test_materializer_rejects_tampered_and_aliased_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, catalog, plan_path, catalog_path = _real_multiscenario_fixture(tmp_path)
    monkeypatch.setattr(
        factory.PaperSuitePlan,
        "from_dict",
        classmethod(lambda cls, payload: plan),
    )
    first_name = next(iter(catalog["assets"]))
    first_path = tmp_path / catalog["assets"][first_name]["path"]
    first_path.write_bytes(first_path.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="byte count mismatch|SHA-256 mismatch"):
        factory.materialize_recipe_bundle(
            plan_path,
            catalog_path,
            repository_root=Path(__file__).resolve().parents[1],
            asset_root=tmp_path,
            output_dir=tmp_path / "tampered-bundle",
        )

    # Duplicate global names for one normalized path are rejected before I/O.
    plan, catalog, plan_path, catalog_path = _real_multiscenario_fixture(
        tmp_path / "alias"
    )
    monkeypatch.setattr(
        factory.PaperSuitePlan,
        "from_dict",
        classmethod(lambda cls, payload: plan),
    )
    names = list(catalog["assets"])
    catalog["assets"][names[1]]["path"] = catalog["assets"][names[0]]["path"]
    _write(catalog_path, catalog)
    with pytest.raises(ValueError, match="duplicate asset aliases"):
        factory.materialize_recipe_bundle(
            plan_path,
            catalog_path,
            repository_root=Path(__file__).resolve().parents[1],
            asset_root=tmp_path / "alias",
            output_dir=tmp_path / "alias" / "aliased-bundle",
        )


def test_layout_seal_measures_files_and_never_overwrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, catalog, plan_path, _catalog_path = _real_multiscenario_fixture(tmp_path)
    monkeypatch.setattr(
        factory.PaperSuitePlan,
        "from_dict",
        classmethod(lambda cls, payload: plan),
    )
    layout = {
        "assets": {
            name: binding["path"] for name, binding in catalog["assets"].items()
        },
        "format_version": factory.ASSET_LAYOUT_VERSION,
        "plan_sha256": plan.plan_sha256,
        "points": catalog["points"],
    }
    layout_path = tmp_path / "layout.json"
    output_path = tmp_path / "sealed-catalog.json"
    _write(layout_path, layout)
    sealed = factory.seal_asset_catalog(
        plan_path,
        layout_path,
        asset_root=tmp_path,
        output_path=output_path,
    )
    assert output_path.read_bytes() == _canonical(sealed)
    assert sealed["assets"] == catalog["assets"]
    with pytest.raises(ValueError, match="already exists"):
        factory.seal_asset_catalog(
            plan_path,
            layout_path,
            asset_root=tmp_path,
            output_path=output_path,
        )


def test_complete_2220_plan_catalog_preflight_and_command_shapes() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    plan = build_paper_suite_plan(repository_root)
    bindings = {}
    points = {}

    def bind(name: str, size: int = 1) -> str:
        if name not in bindings:
            bindings[name] = {
                "bytes": size,
                "path": "synthetic/" + hashlib.sha256(name.encode()).hexdigest() + ".bin",
                "sha256": "c" * 64,
            }
        return name

    for point in plan.points:
        requirements = factory.point_catalog_requirements(point)
        common = {}
        for role in requirements["point_roles"]:
            if role == "domain":
                name = f"domain:{point.rq}:{point.unit_id}"
            elif role == "volume_source":
                size = int(point.condition.split("=", 1)[1]) * 1_000_000_000
                name = f"volume:{point.condition}"
                common[role] = bind(name, size)
                continue
            elif role == "volume_slice":
                name = f"slice:{point.condition}"
            elif role in {"edge_labels", "prediction_policy"}:
                name = f"shared:{point.rq}:{point.unit_id}:{role}"
            elif role in {
                "adapter_manifest",
                "matcher",
                "matcher_manifest",
                "transe",
            }:
                name = f"shared:{point.rq}:{point.unit_id}:{point.seed}:{role}"
            else:
                name = f"common:{role}:{point.method}"
            common[role] = bind(name)
        contract = factory.scenario_contract(point)
        scenario_ids = list(contract["allowed_scenario_ids"])
        if contract["coverage"] == "single":
            scenario_ids = scenario_ids[:1]
        jobs = []
        for scenario_id in scenario_ids:
            job_assets = {
                role: bind(f"scenario:{scenario_id}:{role}")
                for role in requirements["scenario_roles"]
            }
            jobs.append({"assets": job_assets, "scenario_id": scenario_id})
        points[point.run_id] = {
            "assets": common,
            "scenario_jobs": jobs,
            "timeout_seconds": 60,
        }
    catalog = {
        "assets": bindings,
        "format_version": factory.ASSET_CATALOG_VERSION,
        "plan_sha256": plan.plan_sha256,
        "points": points,
    }
    recipes = factory.preflight_recipe_catalog(plan, catalog)
    assert len(recipes) == 2220

    rq1 = next(
        point for point in plan.points if point.rq == "RQ1" and point.method == "AttackWeaver"
    )
    rq1_commands = recipes[rq1.run_id]["stages"][0]["commands"]
    assert [row["subcommand"] for row in rq1_commands] == [
        "predict-matcher",
        "adapt-matcher-prediction",
    ]
    rq2 = next(point for point in plan.points if point.rq == "RQ2")
    rq2_commands = recipes[rq2.run_id]["stages"][0]["commands"]
    assert [row["subcommand"] for row in rq2_commands] == [
        "predict-matcher",
        "adapt-matcher-prediction",
        "explain-split",
    ]
    matcher_flags = {
        token["literal"]: rq2_commands[0]["arguments"][index + 1]
        for index, token in enumerate(rq2_commands[0]["arguments"][:-1])
        if token.get("literal") in {"--pairs", "--split"}
    }
    explain_flags = {
        token["literal"]: rq2_commands[2]["arguments"][index + 1]
        for index, token in enumerate(rq2_commands[2]["arguments"][:-1])
        if token.get("literal") in {"--pairs", "--split"}
    }
    assert matcher_flags == explain_flags
    partition = next(
        point for point in plan.points if point.table == "fig:partition_quality"
    )
    assert len(recipes[partition.run_id]["final"]["predictions"]) == 26
    assert len(recipes[partition.run_id]["final"]["hunt_results"]) == 26
    rq4 = next(point for point in plan.points if point.rq == "RQ4")
    assert len(recipes[rq4.run_id]["final"]["predictions"]) == len(
        factory.scenario_contract(rq4)["allowed_scenario_ids"]
    )
    rq5 = next(
        point
        for point in plan.points
        if point.rq == "RQ5" and point.condition.startswith("audit-log-volume-gb=")
    )
    ingest = recipes[rq5.run_id]["stages"][0]["commands"][0]
    literals = [token.get("literal") for token in ingest["arguments"] if "literal" in token]
    assert "--slice" in literals
    assert "--manifest" in literals
    rq6 = next(candidate for candidate in plan.points if candidate.rq == "RQ6")
    assert len(recipes[rq6.run_id]["final"]["predictions"]) == 1
    rq7 = next(candidate for candidate in plan.points if candidate.rq == "RQ7")
    assert len(recipes[rq7.run_id]["final"]["predictions"]) == len(
        factory.scenario_contract(rq7)["allowed_scenario_ids"]
    )
    requirements = factory.describe_asset_requirements(plan)
    assert requirements["format_version"] == factory.ASSET_REQUIREMENTS_VERSION
    assert len(requirements["points"]) == 2220


def test_partition_and_gamma_recipes_feed_runtime_domain_outputs_to_hunt() -> None:
    complete = build_paper_suite_plan(Path(__file__).resolve().parents[1])
    points = (
        next(
            point
            for point in complete.points
            if point.rq == "RQ3"
            and "partition=process_level" in point.method
            and point.seed == 2026
        ),
        next(
            point
            for point in complete.points
            if point.rq == "RQ4"
            and point.condition == "gamma=0.5"
            and point.seed == 2026
        ),
    )
    for point in points:
        plan, catalog = _synthetic_catalog_for_points((point,))
        recipe = factory.preflight_recipe_catalog(plan, catalog)[point.run_id]
        commands = recipe["stages"][0]["commands"]
        producers = [
            row for row in commands if row["subcommand"] == "materialize-community-domain"
        ]
        hunts = [row for row in commands if row["subcommand"] == "hunt"]
        mergers = [
            row for row in commands if row["subcommand"] == "merge-observation-domains"
        ]
        assert len(producers) == len(hunts) > 0
        assert len(mergers) == 1
        for producer, hunt in zip(producers, hunts):
            producer_flags = _flags(producer)
            hunt_flags = _flags(hunt)
            assert producer_flags["--events"] == hunt_flags["--events"]
            assert producer_flags["--query-artifact"] == hunt_flags["--query-artifact"]
            assert producer_flags["--pairs-output"] == hunt_flags["--graph-pairs"]
            assert producer_flags["--split-output"] == hunt_flags["--pair-split"]
            assert producer_flags["--ground-truth-output"] == hunt_flags["--ground-truth"]
            assert (
                producer_flags["--community-pair-map-output"]
                == hunt_flags["--community-pair-map"]
            )
            if point.rq == "RQ3":
                assert producer_flags["--ablation-config"] == hunt_flags[
                    "--ablation-config"
                ]
                assert producer_flags["--ablation-id"] == hunt_flags["--ablation-id"]
            else:
                assert producer_flags["--gamma"] == hunt_flags["--gamma"] == {
                    "literal": "0.5"
                }
        assert recipe["domain"] == {
            "asset_name": catalog["points"][point.run_id]["assets"]["domain"],
            "output": "runtime_observation_domain",
        }
        assert all("output" in binding for binding in recipe["ground_truth"])


def test_rq5_volume_recipes_are_label_free_stage_measurements() -> None:
    complete = build_paper_suite_plan(Path(__file__).resolve().parents[1])
    points = tuple(
        next(
            point
            for point in complete.points
            if point.rq == "RQ5"
            and point.condition == f"audit-log-volume-gb={volume}"
            and point.seed == 2026
        )
        for volume in (10, 50)
    )
    plan, catalog = _synthetic_catalog_for_points(points)
    recipes = factory.preflight_recipe_catalog(plan, catalog)
    recipe_hashes = set()
    volume_inputs = set()
    for point in points:
        recipe = recipes[point.run_id]
        recipe_hashes.add(recipe["recipe_sha256"])
        commands = recipe["stages"][0]["commands"]
        ingest = next(row for row in commands if row["subcommand"] == "ingest-release")
        hunt = next(row for row in commands if row["subcommand"] == "hunt")
        assert [row["subcommand"] for row in commands] == ["ingest-release", "hunt"]
        ingest_flags = _flags(ingest)
        hunt_flags = _flags(hunt)
        volume_inputs.add(json.dumps(ingest_flags["--input"], sort_keys=True))
        assert hunt_flags["--events"] == ingest_flags["--output"]
        assert hunt_flags["--require-reviewed-query-containment"] is None
        assert not {
            "--community-pair-map",
            "--graph-pairs",
            "--ground-truth",
            "--pair-split",
            "--prediction-output",
        }.intersection(hunt_flags)
        assert recipe["domain"] == {
            "asset_name": catalog["points"][point.run_id]["assets"]["domain"],
            "request_asset": catalog["points"][point.run_id]["assets"]["domain"],
        }
        assert recipe["ground_truth"] == []
        assert recipe["final"]["predictions"] == []
        assert recipe["final"]["hunt_results"]
    assert len(recipe_hashes) == len(points)
    assert len(volume_inputs) == len(points)


def test_camouflage_recipe_closes_all_signed_event_inputs() -> None:
    complete = build_paper_suite_plan(Path(__file__).resolve().parents[1])
    point = next(
        point
        for point in complete.points
        if point.rq == "RQ7"
        and point.condition == "provenance-graph-camouflage-30"
        and point.seed == 2026
    )
    plan, catalog = _synthetic_catalog_for_points((point,))
    recipe = factory.preflight_recipe_catalog(plan, catalog)[point.run_id]
    commands = recipe["stages"][0]["commands"]
    producers = [
        row for row in commands if row["subcommand"] == "materialize-community-domain"
    ]
    hunts = [row for row in commands if row["subcommand"] == "hunt"]
    perturbations = [
        row for row in commands if row["subcommand"] == "apply-benign-camouflage"
    ]
    assert len(producers) == len(hunts) == len(perturbations) > 0
    for producer, hunt, perturbation in zip(producers, hunts, perturbations):
        producer_flags = _flags(producer)
        hunt_flags = _flags(hunt)
        perturbation_flags = _flags(perturbation)
        assert producer_flags["--event-perturbation"] == hunt_flags[
            "--perturbation-manifest"
        ]
        assert producer_flags["--perturbation-parent-events"] == hunt_flags[
            "--perturbation-parent-events"
        ] == perturbation_flags["--provenance-events"]
        assert producer_flags["--perturbation-source-events"] == hunt_flags[
            "--perturbation-source-events"
        ] == perturbation_flags["--benign-events"]
        assert producer_flags["--benign-ground-truth"] == hunt_flags[
            "--perturbation-benign-ground-truth"
        ] == perturbation_flags["--benign-ground-truth"]


@pytest.mark.parametrize(
    ("rq", "scope", "role"),
    (
        ("RQ1", "common", "transe"),
        ("RQ2", "scenario", "split"),
        ("RQ3", "common", "matcher"),
        ("RQ4", "scenario", "query_artifact"),
        ("RQ5", "scenario", "ground_truth"),
        ("RQ6", "scenario", "events"),
        ("RQ7", "scenario", "report"),
    ),
    ids=("rq1", "rq2", "rq3", "rq4", "rq5", "rq6", "rq7"),
)
def test_same_seed_comparisons_reject_changed_controlled_input(
    rq: str, scope: str, role: str
) -> None:
    points = _same_seed_comparison_points(rq)
    plan, catalog = _synthetic_catalog_for_points(points)
    changed = deepcopy(catalog)
    replacement = f"changed:same-seed:{rq}:{role}"
    changed["assets"][replacement] = {
        "bytes": 1,
        "path": "synthetic/" + hashlib.sha256(replacement.encode()).hexdigest() + ".bin",
        "sha256": hashlib.sha256(replacement.encode()).hexdigest(),
    }
    row = changed["points"][points[1].run_id]
    if scope == "common":
        row["assets"][role] = replacement
    else:
        row["scenario_jobs"][0]["assets"][role] = replacement
    with pytest.raises(ValueError, match=rf"{rq}.*comparability invariant"):
        factory.preflight_recipe_catalog(plan, changed)


@pytest.mark.parametrize(
    ("rq", "predicate", "scope", "role"),
    (
        ("RQ1", lambda point: point.method == "Poirot", "scenario", "ground_truth"),
        ("RQ2", lambda point: point.method == "AttackWeaver", "common", "edge_labels"),
        ("RQ3", lambda point: point.method == "full", "scenario", "report"),
        ("RQ4", lambda point: point.condition == "gamma=0.5", "scenario", "events"),
        (
            "RQ5",
            lambda point: point.condition == "audit-log-volume-gb=10",
            "common",
            "volume_slice",
        ),
        ("RQ6", lambda point: point.method == "Poirot", "scenario", "query_artifact"),
        (
            "RQ7",
            lambda point: point.condition == "provenance-graph-camouflage-30",
            "scenario",
            "benign_events",
        ),
        (
            "RQ7",
            lambda point: point.condition == "provenance-graph-camouflage-30",
            "scenario",
            "benign_ground_truth",
        ),
    ),
    ids=(
        "rq1",
        "rq2",
        "rq3",
        "rq4",
        "rq5-volume",
        "rq6",
        "rq7-benign-events",
        "rq7-benign-truth",
    ),
)
def test_cross_seed_comparisons_reject_changed_evaluation_asset(
    rq: str, predicate, scope: str, role: str
) -> None:
    points = _two_seed_points(rq, predicate)
    plan, catalog = _synthetic_catalog_for_points(points)
    changed = deepcopy(catalog)
    replacement = f"changed:{rq}:{role}"
    changed["assets"][replacement] = {
        "bytes": 1,
        "path": "synthetic/" + hashlib.sha256(replacement.encode()).hexdigest() + ".bin",
        "sha256": hashlib.sha256(b"changed").hexdigest(),
    }
    row = changed["points"][points[1].run_id]
    if scope == "common":
        row["assets"][role] = replacement
    else:
        row["scenario_jobs"][0]["assets"][role] = replacement
    with pytest.raises(ValueError, match="cross-seed"):
        factory.preflight_recipe_catalog(plan, changed)
