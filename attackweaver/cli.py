"""Small, side-effect-free command line interface for artifact validation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Optional, Sequence

from .backends import DeterministicScoreBackend
from .lora import load_evaluation_manifest
from .lora import load_jsonl as load_lora_jsonl
from .lora import validate_paper_corpus
from .reasoning import AnchorEntity, GroundedReasoner, ObservedTriple


def _load_triples(path: Path) -> tuple[ObservedTriple, ...]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                rows.append(ObservedTriple(**payload))
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid triple at line {line_number}: {exc}") from exc
    return tuple(rows)


def _result_payload(result, observed) -> dict[str, object]:
    return {
        "termination": result.termination,
        "rounds": result.rounds,
        "coverage": asdict(result.coverage),
        "backend_rejections": list(result.backend_rejections),
        "paths": [
            {
                "anchor_id": path.anchor_id,
                "edge_ids": list(path.edge_ids),
                "observed_triples": [asdict(observed[edge_id]) for edge_id in path.edge_ids],
            }
            for path in result.paths
        ],
    }


def _run_reason(args: argparse.Namespace) -> int:
    triples = _load_triples(args.triples)
    backend = DeterministicScoreBackend(args.required_relation)
    reasoner = GroundedReasoner(triples, backend=backend)
    anchors = tuple(AnchorEntity(anchor_id) for anchor_id in args.anchor)
    result = reasoner.reason(args.report, anchors)
    print(json.dumps(_result_payload(result, reasoner.observed), indent=2, sort_keys=True))
    return 0


def _run_demo(_: argparse.Namespace) -> int:
    triples = (
        ObservedTriple("e1", "browser", "WRITE", "payload", 1.0, 0.96),
        ObservedTriple("e2", "payload", "EXEC", "shell", 2.0, 0.93),
        ObservedTriple("e3", "shell", "CONNECT", "c2", 3.0, 0.91),
        ObservedTriple("e4", "shell", "READ", "user-cache", 4.0, 0.08),
    )
    backend = DeterministicScoreBackend(("WRITE", "EXEC", "CONNECT"))
    reasoner = GroundedReasoner(triples, backend=backend)
    result = reasoner.reason(
        "A downloaded payload executes a shell and connects to command and control.",
        (AnchorEntity("browser", 1.0),),
    )
    print(json.dumps(_result_payload(result, reasoner.observed), indent=2, sort_keys=True))
    return 0


def _run_validate_corpus(args: argparse.Namespace) -> int:
    samples = load_lora_jsonl(args.corpus)
    evaluation_manifest = (
        load_evaluation_manifest(args.evaluation_manifest)
        if args.evaluation_manifest is not None
        else None
    )
    manifest = validate_paper_corpus(
        samples,
        require_paper_counts=not args.allow_nonpaper_counts,
        evaluation_manifest=evaluation_manifest,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="attackweaver",
        description="Validate and run the paper-derived AttackWeaver artifact.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="run a no-network grounded toy example")
    demo.set_defaults(handler=_run_demo)

    reason = subparsers.add_parser("reason", help="reason over observed JSONL triples")
    reason.add_argument("--triples", type=Path, required=True)
    reason.add_argument("--report", required=True)
    reason.add_argument("--anchor", action="append", required=True)
    reason.add_argument("--required-relation", action="append", default=[])
    reason.set_defaults(handler=_run_reason)

    corpus = subparsers.add_parser(
        "validate-corpus", help="validate Alpaca JSONL and emit a SHA-256 manifest"
    )
    corpus.add_argument("corpus", type=Path)
    corpus.add_argument(
        "--allow-nonpaper-counts",
        action="store_true",
        help="validate a development subset without claiming the paper's 3,915 samples",
    )
    corpus.add_argument(
        "--evaluation-manifest",
        type=Path,
        help=(
            "JSON manifest of held-out source IDs and record SHA-256 values; "
            "non-empty hash lists require hashes on every corpus row"
        ),
    )
    corpus.set_defaults(handler=_run_validate_corpus)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
