"""A2 dataset, MLP, and model-artifact tests."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from src.domain.entities import Incident, Priority
from src.learning.dataset import (
    DemandExample,
    examples_from_incidents,
    target_vector,
)
from src.learning.mlp import MLP, MLPConfig, Standardizer
from src.learning.model import DemandModel


def _incident(
    iid: str, location: str, timestamp: float, skills: str
) -> Incident:
    return Incident(
        incident_id=iid,
        location=location,
        priority=Priority.HIGH,
        deadline=10_000.0,
        required_capability=skills,
        timestamp=timestamp,
        time_required=10.0,
    )


def test_targets_count_multi_skill_window(
    synthetic_schema, synthetic_geography
) -> None:
    incidents = [
        _incident("I1", "N0", 100.0, "A"),
        _incident("I2", "N1", 2_000.0, "A;B"),
        _incident("I3", "N2", 5_000.0, "B"),
    ]
    skills = synthetic_schema.skills
    assert skills == ("A", "B")

    first = target_vector(
        0.0, incidents, synthetic_schema, synthetic_geography,
        target_window=1_800.0,
    )
    expected_first = [0.0] * synthetic_schema.output_size
    expected_first[0 * len(skills) + skills.index("A")] = 1.0
    assert list(first) == expected_first

    second = target_vector(
        1_800.0, incidents, synthetic_schema, synthetic_geography,
        target_window=1_800.0,
    )
    expected_second = [0.0] * synthetic_schema.output_size
    expected_second[1 * len(skills) + skills.index("A")] = 1.0
    expected_second[1 * len(skills) + skills.index("B")] = 1.0
    assert list(second) == expected_second

    third = target_vector(
        3_600.0, incidents, synthetic_schema, synthetic_geography,
        target_window=1_800.0,
    )
    expected_third = [0.0] * synthetic_schema.output_size
    expected_third[2 * len(skills) + skills.index("B")] = 1.0
    assert list(third) == expected_third


def test_features_ignore_future_rows_and_match_prefix(
    synthetic_city, synthetic_schema, synthetic_geography
) -> None:
    incidents = [
        _incident("I1", "N0", 100.0, "A"),
        _incident("I2", "N1", 2_000.0, "A;B"),
    ]
    examples = examples_from_incidents(
        incidents, synthetic_city, synthetic_schema, synthetic_geography,
        step=1_800.0, target_window=1_800.0, horizon=3_600.0,
    )
    assert [example.now for example in examples] == [0.0, 1_800.0, 3_600.0]

    name = "demand_1800_0_A"
    index = synthetic_schema.index_of(name)
    assert examples[0].features[index] == 0.0
    assert examples[1].features[index] == 1.0

    # Truncating the incident list at the example time must not change the
    # features: no future row can leak in.
    truncated = examples_from_incidents(
        [i for i in incidents if i.timestamp <= 1_800.0],
        synthetic_city, synthetic_schema, synthetic_geography,
        step=1_800.0, target_window=1_800.0, horizon=1_800.0,
    )
    assert truncated[-1].features == examples[1].features


def test_standardizer_roundtrip() -> None:
    scaler = Standardizer.fit([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]])
    row = [4.0, 8.0]
    restored = scaler.inverse(scaler.transform(row))
    assert restored == pytest.approx(row)


def test_mlp_learns_linear_function() -> None:
    rng = random.Random(3)
    features = [
        [rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)]
        for _ in range(64)
    ]
    targets = [[2.0 * x[0] - x[1] + 0.5] for x in features]
    config = MLPConfig(
        hidden_layers=(8,), learning_rate=0.03, epochs=80,
        batch_size=16, l2=0.0, seed=11,
    )
    model = MLP(2, 1, config.hidden_layers, rng=random.Random(config.seed))
    initial = sum(
        (model.predict(x)[0] - y[0]) ** 2 for x, y in zip(features, targets)
    ) / len(features)
    trace = model.fit(features, targets, config)
    final = sum(
        (model.predict(x)[0] - y[0]) ** 2 for x, y in zip(features, targets)
    ) / len(features)
    assert trace.train_loss[-1] < trace.train_loss[0]
    assert final < initial * 0.1


def test_demand_model_save_load_predictions_identical(
    tmp_path: Path, synthetic_schema
) -> None:
    rng = random.Random(5)
    examples = [
        DemandExample(
            now=float(i * 1_800),
            features=tuple(rng.uniform(0.0, 3.0) for _ in range(synthetic_schema.size)),
            targets=tuple(float(rng.randrange(3)) for _ in range(synthetic_schema.output_size)),
        )
        for i in range(12)
    ]
    config = MLPConfig(
        hidden_layers=(6,), learning_rate=0.01, epochs=3,
        batch_size=4, l2=0.0, seed=2,
    )
    model = DemandModel.fit(
        examples, synthetic_schema, config,
        validation_examples=examples[:4],
        metadata={"unit": "test"},
    )
    assert model.metadata["train_examples"] == 12
    assert "validation_mse" in model.metadata

    path = tmp_path / "model.json"
    model.save(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["kind"] == "district_skill_demand_mlp"
    assert "feature_scaler" in payload
    assert "schema" in payload

    loaded = DemandModel.load(path)
    for example in examples:
        assert loaded.predict(example.features) == model.predict(
            example.features
        )
