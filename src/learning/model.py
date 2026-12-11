"""Trained demand-model artifact: preprocessing + MLP + forecast adapter.

The saved JSON is self-contained (schema, standardisation statistics, weights,
training metadata), so evaluation never depends on hidden training state.
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.domain.entities import Incident
from src.domain.scenario import Scenario
from src.learning.dataset import DemandExample
from src.learning.features import FeatureSchema, features_at
from src.learning.geography import Geography
from src.learning.mlp import MLP, MLPConfig, Standardizer, TrainingTrace

MODEL_KIND = "district_skill_demand_mlp"
MODEL_VERSION = 1
DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[2] / "models" / "demand_mlp.json"
)


@dataclass
class DemandModel:
    schema: FeatureSchema
    mlp: MLP
    feature_scaler: Standardizer
    target_scaler: Standardizer
    config: MLPConfig
    metadata: dict[str, Any] = field(default_factory=dict)
    trace: TrainingTrace | None = None

    # -- training ---------------------------------------------------------

    @classmethod
    def fit(
        cls,
        train_examples: Sequence[DemandExample],
        schema: FeatureSchema,
        config: MLPConfig,
        *,
        validation_examples: Sequence[DemandExample] = (),
        metadata: dict[str, Any] | None = None,
        progress: bool = False,
    ) -> "DemandModel":
        if not train_examples:
            raise ValueError("train_examples must not be empty")
        features = [list(example.features) for example in train_examples]
        targets = [list(example.targets) for example in train_examples]
        feature_scaler = Standardizer.fit(features)
        target_scaler = Standardizer.fit(targets)
        x_train = [feature_scaler.transform(row) for row in features]
        y_train = [target_scaler.transform(row) for row in targets]

        x_val: list[list[float]] | None = None
        y_val: list[list[float]] | None = None
        if validation_examples:
            x_val = [
                feature_scaler.transform(example.features)
                for example in validation_examples
            ]
            y_val = [
                target_scaler.transform(example.targets)
                for example in validation_examples
            ]

        mlp = MLP(
            input_size=schema.size,
            output_size=schema.output_size,
            hidden_layers=config.hidden_layers,
            rng=_rng(config.seed),
        )
        trace = mlp.fit(
            x_train, y_train, config,
            validation_features=x_val,
            validation_targets=y_val,
            progress=progress,
        )
        model = cls(
            schema=schema,
            mlp=mlp,
            feature_scaler=feature_scaler,
            target_scaler=target_scaler,
            config=config,
            metadata=dict(metadata or {}),
            trace=trace,
        )
        model.metadata.update({
            "train_examples": len(train_examples),
            "validation_examples": len(validation_examples),
            "train_mse": _mse(model, train_examples),
            "validation_mse": _mse(model, validation_examples),
            "train_mae": _mae(model, train_examples),
            "validation_mae": _mae(model, validation_examples),
            "best_epoch": trace.best_epoch,
        })
        return model

    # -- inference --------------------------------------------------------

    def predict(self, features: Sequence[float]) -> tuple[float, ...]:
        scaled = self.feature_scaler.transform(features)
        raw = self.target_scaler.inverse(self.mlp.predict(scaled))
        return tuple(max(0.0, value) for value in raw)

    def forecast_values(
        self,
        now: float,
        known_incidents: Iterable[Incident],
        scenario: Scenario,
        geography: Geography,
    ) -> tuple[float, ...]:
        features = features_at(
            now, known_incidents, scenario, self.schema, geography
        )
        return self.predict(features)

    def forecast_by_district(
        self,
        now: float,
        known_incidents: Iterable[Incident],
        scenario: Scenario,
        geography: Geography,
    ) -> dict[int, dict[str, float]]:
        values = self.forecast_values(
            now, known_incidents, scenario, geography
        )
        result: dict[int, dict[str, float]] = {}
        for index, (district, skill) in enumerate(
            self.schema.output_labels()
        ):
            result.setdefault(district, {})[skill] = values[index]
        return result

    def compatible_with(
        self, scenario: Scenario, geography: Geography
    ) -> bool:
        """Whether the trained schema matches this city and roster."""
        skills = {
            skill for responder in scenario.responders
            for skill in responder.capabilities
        }
        districts = {info.district for info in geography.districts}
        return (
            set(self.schema.skills) == skills
            and set(self.schema.districts) == districts
        )

    # -- persistence ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": MODEL_KIND,
            "version": MODEL_VERSION,
            "schema": self.schema.to_dict(),
            "config": self.config.to_dict(),
            "feature_scaler": self.feature_scaler.to_dict(),
            "target_scaler": self.target_scaler.to_dict(),
            "mlp": self.mlp.state_dict(),
            "metadata": self.metadata,
        }
        if self.trace is not None:
            payload["trace"] = {
                "train_loss": list(self.trace.train_loss),
                "validation_loss": list(self.trace.validation_loss),
                "best_epoch": self.trace.best_epoch,
            }
        return payload

    def save(self, path: str | Path = DEFAULT_MODEL_PATH) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1)
            fh.write("\n")
        return path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DemandModel":
        if data.get("kind") != MODEL_KIND:
            raise ValueError(
                f"not a {MODEL_KIND} file: kind={data.get('kind')!r}"
            )
        trace_data = data.get("trace")
        trace = None
        if trace_data is not None:
            trace = TrainingTrace(
                train_loss=tuple(float(v) for v in trace_data["train_loss"]),
                validation_loss=tuple(
                    float(v) for v in trace_data["validation_loss"]
                ),
                best_epoch=int(trace_data["best_epoch"]),
            )
        return cls(
            schema=FeatureSchema.from_dict(data["schema"]),
            mlp=MLP.from_state_dict(data["mlp"]),
            feature_scaler=Standardizer.from_dict(data["feature_scaler"]),
            target_scaler=Standardizer.from_dict(data["target_scaler"]),
            config=MLPConfig.from_dict(data["config"]),
            metadata=dict(data.get("metadata", {})),
            trace=trace,
        )

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "DemandModel":
        return cls.from_dict(
            json.loads(Path(path).read_text(encoding="utf-8"))
        )


def _rng(seed: int):
    import random
    return random.Random(seed)


def _mse(
    model: DemandModel, examples: Sequence[DemandExample]
) -> float:
    if not examples:
        return float("nan")
    total = 0.0
    for example in examples:
        prediction = model.predict(example.features)
        total += sum(
            (p - t) ** 2 for p, t in zip(prediction, example.targets)
        ) / len(example.targets)
    return total / len(examples)


def _mae(
    model: DemandModel, examples: Sequence[DemandExample]
) -> float:
    if not examples:
        return float("nan")
    total = 0.0
    for example in examples:
        prediction = model.predict(example.features)
        total += sum(
            abs(p - t) for p, t in zip(prediction, example.targets)
        ) / len(example.targets)
    return total / len(examples)


def baseline_metrics(
    examples: Sequence[DemandExample], schema: FeatureSchema
) -> dict[str, float]:
    """Naive baselines reported next to the learned model.

    * ``mean_mse`` uses the training-set mean count per output (a constant
      predictor; the actual mean is approximated by the example mean).
    * ``persistence_mse`` predicts the next window with the previous window
      of the same district/skill (``demand_1800_*`` features).
    """
    if not examples:
        return {"mean_mse": float("nan"), "persistence_mse": float("nan")}
    n = len(examples)
    width = len(examples[0].targets)
    means = [
        sum(example.targets[i] for example in examples) / n
        for i in range(width)
    ]
    mean_mse = sum(
        sum(
            (mean - target) ** 2
            for mean, target in zip(means, example.targets)
        ) / width
        for example in examples
    ) / n

    persistence_indexes: dict[tuple[int, str], int] = {}
    for district in schema.districts:
        for skill in schema.skills:
            try:
                persistence_indexes[(district, skill)] = schema.index_of(
                    f"demand_1800_{district}_{skill}"
                )
            except KeyError:
                persistence_indexes = {}
                break
        if not persistence_indexes:
            break
    if persistence_indexes:
        total = 0.0
        for example in examples:
            error = 0.0
            for output_idx, (district, skill) in enumerate(
                schema.output_labels()
            ):
                predicted = example.features[
                    persistence_indexes[(district, skill)]
                ]
                error += (predicted - example.targets[output_idx]) ** 2
            total += error / width
        persistence_mse = total / n
    else:
        persistence_mse = float("nan")
    return {"mean_mse": mean_mse, "persistence_mse": persistence_mse}


def format_metric(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    return f"{value:.4f}"
