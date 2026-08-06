from __future__ import annotations

import copy

import pytest
import torch

from attackweaver.config import MatchingConfig
from attackweaver.matching import AttackWeaverMatcher, GraphTensor
from attackweaver.training import (
    BatchFactoryExhaustedError,
    MatchingBatch,
    MatchingBatchError,
    MatchingCheckpointError,
    MatchingTrainer,
    MatchingTrainingConfig,
    PAPER_GNN_BATCH_SIZE,
    PAPER_GNN_LEARNING_RATE,
    PAPER_GNN_OPTIMIZER,
    PAPER_GNN_TRAINING_STEPS,
    load_matcher_checkpoint,
)


def _graph_batch(num_graphs: int, *, feature_offset: float = 0.0) -> GraphTensor:
    node_rows = []
    edge_rows = []
    sources = []
    targets = []
    node_types = []
    graph_ids = []
    for graph_id in range(num_graphs):
        base = graph_id / max(num_graphs, 1) + feature_offset
        node_rows.extend(((base, 0.25), (base + 0.1, 0.75)))
        edge_rows.append((0.2 + feature_offset, 0.8 - feature_offset))
        sources.append(graph_id * 2)
        targets.append(graph_id * 2 + 1)
        node_types.extend((0, 1))
        graph_ids.extend((graph_id, graph_id))
    return GraphTensor(
        node_features=torch.tensor(node_rows, dtype=torch.float32),
        edge_index=torch.tensor((sources, targets), dtype=torch.long),
        edge_features=torch.tensor(edge_rows, dtype=torch.float32),
        node_types=torch.tensor(node_types, dtype=torch.long),
        batch=torch.tensor(graph_ids, dtype=torch.long),
    )


def _batch(num_graphs: int = PAPER_GNN_BATCH_SIZE) -> MatchingBatch:
    return MatchingBatch(
        query=_graph_batch(num_graphs),
        provenance=_graph_batch(num_graphs, feature_offset=0.05),
        labels=torch.tensor(
            [graph_id % 2 for graph_id in range(num_graphs)], dtype=torch.float32
        ),
    )


def _model() -> AttackWeaverMatcher:
    return AttackWeaverMatcher(
        node_feature_dim=2,
        edge_feature_dim=2,
        config=MatchingConfig(gumbel_temperature=0.7),
    )


def _assert_same_model(
    left: AttackWeaverMatcher, right: AttackWeaverMatcher
) -> None:
    left_state, right_state = left.state_dict(), right.state_dict()
    assert set(left_state) == set(right_state)
    assert all(torch.equal(left_state[name], right_state[name]) for name in left_state)


def test_training_config_locks_every_paper_fixed_constant() -> None:
    config = MatchingTrainingConfig(seed=13)
    assert config.optimizer == PAPER_GNN_OPTIMIZER == "Adam"
    assert config.learning_rate == PAPER_GNN_LEARNING_RATE == 1e-4
    assert config.batch_size == PAPER_GNN_BATCH_SIZE == 20
    assert config.total_steps == PAPER_GNN_TRAINING_STEPS == 500_000

    with pytest.raises(TypeError):
        MatchingTrainingConfig()  # type: ignore[call-arg]
    with pytest.raises(ValueError, match="optimizer"):
        MatchingTrainingConfig(seed=13, optimizer="AdamW")
    with pytest.raises(ValueError, match="learning rate"):
        MatchingTrainingConfig(seed=13, learning_rate=2e-4)
    with pytest.raises(ValueError, match="batch size"):
        MatchingTrainingConfig(seed=13, batch_size=19)
    with pytest.raises(ValueError, match="500,000"):
        MatchingTrainingConfig(seed=13, total_steps=1)


def test_one_internal_step_is_deterministic_and_uses_adam() -> None:
    torch.manual_seed(101)
    first_model = _model()
    initial = copy.deepcopy(first_model.state_dict())
    first = MatchingTrainer(first_model, MatchingTrainingConfig(seed=29))
    first_result = first._train_one_step(_batch())

    second_model = _model()
    second_model.load_state_dict(initial)
    second = MatchingTrainer(second_model, MatchingTrainingConfig(seed=29))
    second_result = second._train_one_step(_batch())

    assert isinstance(first.optimizer, torch.optim.Adam)
    assert first.optimizer.param_groups[0]["lr"] == 1e-4
    assert first_model.training is True
    assert first.current_step == second.current_step == 1
    assert first_result == second_result
    _assert_same_model(first_model, second_model)


def test_batch_contract_enforces_exactly_twenty_graph_pairs() -> None:
    trainer = MatchingTrainer(_model(), MatchingTrainingConfig(seed=3))
    with pytest.raises(MatchingBatchError, match="exactly 20"):
        trainer._train_one_step(_batch(19))
    assert trainer.current_step == 0

    malformed = MatchingBatch(
        query=_graph_batch(20),
        provenance=_graph_batch(20, feature_offset=0.05),
        labels=torch.zeros(19),
    )
    with pytest.raises(MatchingBatchError, match=r"shape \[20\]"):
        trainer._train_one_step(malformed)
    assert trainer.current_step == 0


def test_checkpoint_round_trip_restores_optimizer_step_and_rng(tmp_path) -> None:
    torch.manual_seed(211)
    uninterrupted_model = _model()
    initial = copy.deepcopy(uninterrupted_model.state_dict())
    uninterrupted = MatchingTrainer(
        uninterrupted_model, MatchingTrainingConfig(seed=47)
    )
    uninterrupted._train_one_step(_batch())
    checkpoint = tmp_path / "matching-checkpoint.pt"
    uninterrupted.save_checkpoint(checkpoint)

    uninterrupted_second = uninterrupted._train_one_step(_batch())

    resumed_model = _model()
    resumed_model.load_state_dict(initial)
    resumed = MatchingTrainer(resumed_model, MatchingTrainingConfig(seed=47))
    resumed.load_checkpoint(checkpoint)
    assert resumed.current_step == 1
    resumed_second = resumed._train_one_step(_batch())

    assert resumed_second == uninterrupted_second
    assert resumed.current_step == uninterrupted.current_step == 2
    _assert_same_model(resumed_model, uninterrupted_model)

    incompatible = MatchingTrainer(_model(), MatchingTrainingConfig(seed=48))
    with pytest.raises(MatchingCheckpointError, match="config does not match"):
        incompatible.load_checkpoint(checkpoint)
    assert incompatible.current_step == 0


def test_batch_factory_exhaustion_and_invalid_values_fail_closed() -> None:
    trainer = MatchingTrainer(_model(), MatchingTrainingConfig(seed=5))

    def exhausted(_: int) -> MatchingBatch:
        raise StopIteration

    with pytest.raises(BatchFactoryExhaustedError, match="step 0"):
        trainer.fit(exhausted)
    assert trainer.current_step == 0

    with pytest.raises(MatchingBatchError, match="invalid value"):
        trainer.fit(lambda _: None)  # type: ignore[arg-type,return-value]
    assert trainer.current_step == 0


def test_inference_checkpoint_loader_requires_completed_training(tmp_path) -> None:
    trainer = MatchingTrainer(_model(), MatchingTrainingConfig(seed=71))
    checkpoint = tmp_path / "matching-inference.pt"
    trainer.save_checkpoint(checkpoint)

    with pytest.raises(MatchingCheckpointError, match="completed 500,000-step"):
        load_matcher_checkpoint(checkpoint)

    restored = load_matcher_checkpoint(checkpoint, require_complete=False)
    assert isinstance(restored, AttackWeaverMatcher)
    assert restored.training is False
    _assert_same_model(restored, trainer.model)

    state = dict(trainer.state_dict())
    state["current_step"] = PAPER_GNN_TRAINING_STEPS
    torch.save(state, checkpoint)
    completed = load_matcher_checkpoint(checkpoint)
    assert completed.training is False
    _assert_same_model(completed, trainer.model)
