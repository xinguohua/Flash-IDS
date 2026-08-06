import pytest

from attackweaver.lora import (
    AlpacaSample,
    EvaluationManifest,
    LoraTrainingConfig,
    render_alpaca,
    validate_paper_corpus,
)


def sample(task="step_selection", source="otrf", record_sha256=None) -> AlpacaSample:
    return AlpacaSample(
        sample_id=f"{task}-{source}",
        task=task,
        instruction="Choose only an observed candidate.",
        input="Report and candidates",
        output="A" if task == "step_selection" else "true",
        source_dataset=source,
        record_sha256=record_sha256,
    )


def test_lora_config_requires_unspecified_choices() -> None:
    explicit_runtime = {
        "seed": 123,
        "max_length": 2048,
        "per_device_batch_size": 2,
        "gradient_accumulation_steps": 4,
    }
    with pytest.raises(ValueError, match="target_modules"):
        LoraTrainingConfig(
            base_model_id="Qwen/Qwen2.5-14B",
            base_model_revision="immutable-sha",
            target_modules=(),
            **explicit_runtime,
        )
    with pytest.raises(TypeError):
        LoraTrainingConfig(
            base_model_id="Qwen/Qwen2.5-14B",
            base_model_revision="immutable-sha",
            target_modules=("q_proj", "v_proj"),
        )
    config = LoraTrainingConfig(
        base_model_id="Qwen/Qwen2.5-14B",
        base_model_revision="immutable-sha",
        target_modules=("q_proj", "v_proj"),
        **explicit_runtime,
    )
    assert (config.rank, config.learning_rate, config.epochs) == (8, 1e-4, 5)
    assert config.seed == 123
    with pytest.raises(ValueError, match="explicit integer"):
        LoraTrainingConfig(
            base_model_id="Qwen/Qwen2.5-14B",
            base_model_revision="immutable-sha",
            target_modules=("q_proj",),
            seed=123,
            max_length=True,
            per_device_batch_size=2,
            gradient_accumulation_steps=4,
        )


def test_corpus_manifest_is_stable_and_rejects_leakage() -> None:
    rows = [sample(), sample("coverage_determination", "splunk")]
    first = validate_paper_corpus(rows, require_paper_counts=False)
    second = validate_paper_corpus(reversed(rows), require_paper_counts=False)
    assert first == second
    with pytest.raises(ValueError, match="leakage"):
        validate_paper_corpus([sample(source="darpa-e3")], require_paper_counts=False)
    with pytest.raises(ValueError, match="2,788"):
        validate_paper_corpus(rows)


@pytest.mark.parametrize(
    "source",
    [
        "DARPA E3",
        "e3",
        "trace315",
        "theia33",
        "ClearScope 3.6",
        "cadets-93",
        "theia5",
        "DARPA OpTC",
        "OpTC/day1",
        "ATLAS scenario 7",
    ],
)
def test_common_evaluation_aliases_and_scenarios_are_rejected(source) -> None:
    with pytest.raises(ValueError, match="source leakage"):
        validate_paper_corpus([sample(source=source)], require_paper_counts=False)


def test_explicit_evaluation_manifest_checks_sources_and_record_hashes() -> None:
    training_hash = "a" * 64
    evaluation_hash = "b" * 64
    hash_manifest = EvaluationManifest(("heldout-scenario",), (evaluation_hash,))

    with pytest.raises(ValueError, match="lack record_sha256"):
        validate_paper_corpus(
            [sample(source="training")],
            require_paper_counts=False,
            evaluation_manifest=hash_manifest,
        )
    with pytest.raises(ValueError, match="SHA-256 intersection"):
        validate_paper_corpus(
            [sample(source="training", record_sha256=evaluation_hash)],
            require_paper_counts=False,
            evaluation_manifest=hash_manifest,
        )
    with pytest.raises(ValueError, match="explicit manifest"):
        validate_paper_corpus(
            [sample(source="HeldOut Scenario", record_sha256=training_hash)],
            require_paper_counts=False,
            evaluation_manifest=hash_manifest,
        )

    result = validate_paper_corpus(
        [sample(source="training", record_sha256=training_hash)],
        require_paper_counts=False,
        evaluation_manifest=hash_manifest,
    )
    assert result["evaluation_manifest"]["source_id_count"] == 1
    assert result["evaluation_manifest"]["record_sha256_count"] == 1


def test_alpaca_render_and_coverage_label_validation() -> None:
    row = sample("coverage_determination", "aptsdataset")
    assert "### Instruction:" in render_alpaca(row)
    with pytest.raises(ValueError, match="true or false"):
        AlpacaSample(
            sample_id="bad",
            task="coverage_determination",
            instruction="i",
            input="x",
            output="maybe",
            source_dataset="splunk",
        )
