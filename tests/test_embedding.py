import pytest
import torch

from attackweaver.embedding import TransEConfig, TransEEmbedder
from attackweaver.graph import CanonicalTriple


def _config(seed: int = 17) -> TransEConfig:
    return TransEConfig(
        embedding_dim=8,
        learning_rate=0.03,
        epochs=8,
        batch_size=2,
        margin=1.0,
        negatives_per_positive=2,
        p_norm=1,
        seed=seed,
        weight_decay=0.0,
        normalize_entities=True,
        corrupt_head_probability=0.5,
        init_bound=0.2,
        device="cpu",
    )


def _triples():
    return (
        CanonicalTriple("process:p1", "WRITE", "file:f1"),
        CanonicalTriple("file:f1", "READ", "process:p2"),
        CanonicalTriple("process:p2", "SEND", "socket:s1"),
        CanonicalTriple("socket:s1", "RECV", "process:p1"),
    )


def test_transe_is_deterministic_and_fit_is_train_only() -> None:
    first = TransEEmbedder(_config())
    second = TransEEmbedder(_config())
    first_losses = first.fit(_triples())
    second_losses = second.fit(reversed(_triples()))

    assert first.entity_ids == tuple(sorted(first.entity_ids))
    assert first.relation_ids == tuple(sorted(first.relation_ids))
    assert first_losses == pytest.approx(second_losses, abs=0.0, rel=0.0)
    assert torch.equal(first.entity_vectors(), second.entity_vectors())
    assert torch.equal(first.relation_vectors(), second.relation_vectors())
    with pytest.raises(RuntimeError, match="already fitted"):
        first.fit(_triples())
    with pytest.raises(KeyError, match="not present in training"):
        first.entity_vectors(["process:test-only"])


def test_transe_state_round_trip_does_not_refit(tmp_path) -> None:
    trained = TransEEmbedder(_config(seed=9))
    trained.fit(_triples())
    state_path = tmp_path / "transe.pt"
    trained.save(state_path)

    loaded = TransEEmbedder.load(state_path)
    assert loaded.is_fitted
    assert loaded.entity_ids == trained.entity_ids
    assert loaded.relation_ids == trained.relation_ids
    assert loaded.training_triples == trained.training_triples
    assert torch.equal(loaded.entity_vectors(), trained.entity_vectors())
    assert torch.equal(loaded.relation_vectors(), trained.relation_vectors())
    assert torch.equal(loaded.score(_triples()), trained.score(_triples()))


def test_transe_config_requires_every_unspecified_training_choice() -> None:
    with pytest.raises(TypeError):
        TransEConfig(embedding_dim=8)  # type: ignore[call-arg]
