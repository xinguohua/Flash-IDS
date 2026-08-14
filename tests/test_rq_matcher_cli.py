from pathlib import Path

from attackweaver.cli import build_parser


def test_predict_matcher_cli_binds_completed_test_split_defaults():
    args = build_parser().parse_args(
        [
            "predict-matcher",
            "--pairs",
            "pairs.jsonl",
            "--split",
            "split.json",
            "--transe",
            "transe.pt",
            "--matcher",
            "matcher.pt",
            "--matcher-manifest",
            "matcher.manifest.json",
            "--output",
            "predictions.json",
        ]
    )
    assert args.partition == "test"
    assert args.batch_size == 20
    assert args.require_complete_matcher is True
    assert args.matcher_manifest == Path("matcher.manifest.json")
    assert args.handler.__name__ == "_run_predict_matcher"


def test_matcher_adapter_and_full_split_explainer_are_cli_entrypoints():
    parser = build_parser()
    adapter = parser.parse_args(
        [
            "adapt-matcher-prediction",
            "--matcher-prediction",
            "matcher-predictions.json",
            "--ground-truth",
            "truth.json",
            "--policy",
            "policy.json",
            "--output",
            "prediction.json",
        ]
    )
    assert adapter.handler.__name__ == "_run_adapt_matcher_prediction"

    explainer = parser.parse_args(
        [
            "explain-split",
            "--method",
            "attackweaver",
            "--pairs",
            "pairs.jsonl",
            "--split",
            "split.json",
            "--transe",
            "transe.pt",
            "--matcher",
            "matcher.pt",
            "--matcher-manifest",
            "matcher.manifest.json",
            "--edge-labels",
            "edge-labels.json",
            "--config",
            "explainer.json",
            "--output-dir",
            "explanations",
        ]
    )
    assert explainer.require_complete_matcher is True
    assert explainer.handler.__name__ == "_run_explain_split"
