"""A small feed-forward MLP in pure standard-library Python.

The assignment allows external ML libraries, but the project deliberately
keeps the whole pipeline dependency-free: deterministic JSON weights,
deterministic seeded initialisation, and no numerical magic beyond plain
float arithmetic.  The network is a regressor (linear output) trained with
minibatch SGD on mean squared error.
"""
from __future__ import annotations

import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_HIDDEN_LAYERS: tuple[int, ...] = (24,)


@dataclass(frozen=True)
class MLPConfig:
    hidden_layers: tuple[int, ...] = DEFAULT_HIDDEN_LAYERS
    learning_rate: float = 0.01
    epochs: int = 12
    batch_size: int = 32
    l2: float = 1e-4
    seed: int = 7

    def __post_init__(self) -> None:
        if not self.hidden_layers:
            raise ValueError("hidden_layers must not be empty")
        if any(size <= 0 for size in self.hidden_layers):
            raise ValueError("hidden layer sizes must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if self.epochs < 0:
            raise ValueError("epochs must be >= 0")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if not math.isfinite(self.l2) or self.l2 < 0:
            raise ValueError("l2 must be finite and >= 0")

    def to_dict(self) -> dict[str, object]:
        return {
            "hidden_layers": list(self.hidden_layers),
            "learning_rate": self.learning_rate,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "l2": self.l2,
            "seed": self.seed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "MLPConfig":
        return cls(
            hidden_layers=tuple(int(v) for v in data["hidden_layers"]),
            learning_rate=float(data["learning_rate"]),
            epochs=int(data["epochs"]),
            batch_size=int(data["batch_size"]),
            l2=float(data["l2"]),
            seed=int(data["seed"]),
        )


@dataclass(frozen=True)
class Standardizer:
    mean: tuple[float, ...]
    std: tuple[float, ...]

    @classmethod
    def fit(cls, rows: Sequence[Sequence[float]]) -> "Standardizer":
        if not rows:
            raise ValueError("cannot fit Standardizer on zero rows")
        width = len(rows[0])
        if width == 0:
            raise ValueError("cannot fit Standardizer on zero-width rows")
        if any(len(row) != width for row in rows):
            raise ValueError("all rows must have the same width")
        n = len(rows)
        means = [sum(row[i] for row in rows) / n for i in range(width)]
        stds: list[float] = []
        for i in range(width):
            variance = sum((row[i] - means[i]) ** 2 for row in rows) / n
            std = math.sqrt(variance)
            # A constant feature carries no information; scaling it to 0 is
            # safer than dividing by zero.
            stds.append(std if std > 1e-12 else 1.0)
        return cls(mean=tuple(means), std=tuple(stds))

    def transform(self, row: Sequence[float]) -> list[float]:
        if len(row) != len(self.mean):
            raise ValueError(
                f"expected {len(self.mean)} values, got {len(row)}"
            )
        return [
            (value - mean) / std
            for value, mean, std in zip(row, self.mean, self.std)
        ]

    def inverse(self, row: Sequence[float]) -> list[float]:
        if len(row) != len(self.mean):
            raise ValueError(
                f"expected {len(self.mean)} values, got {len(row)}"
            )
        return [
            value * std + mean
            for value, mean, std in zip(row, self.mean, self.std)
        ]

    def to_dict(self) -> dict[str, list[float]]:
        return {"mean": list(self.mean), "std": list(self.std)}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Standardizer":
        return cls(
            mean=tuple(float(v) for v in data["mean"]),
            std=tuple(float(v) for v in data["std"]),
        )


@dataclass(frozen=True)
class TrainingTrace:
    train_loss: tuple[float, ...]
    validation_loss: tuple[float, ...]
    best_epoch: int


class MLP:
    """Fully-connected regressor with ReLU hidden layers."""

    def __init__(
        self,
        input_size: int,
        output_size: int,
        hidden_layers: Sequence[int],
        *,
        rng: random.Random,
    ) -> None:
        if input_size <= 0 or output_size <= 0:
            raise ValueError("input_size and output_size must be positive")
        sizes = [input_size, *hidden_layers, output_size]
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_layers = tuple(int(size) for size in hidden_layers)
        self.weights: list[list[list[float]]] = []
        self.biases: list[list[float]] = []
        for fan_in, fan_out in zip(sizes, sizes[1:]):
            # He initialisation for ReLU; the output layer is linear but the
            # same scale is harmless and keeps the code simple.
            scale = math.sqrt(2.0 / fan_in)
            self.weights.append([
                [rng.gauss(0.0, scale) for _ in range(fan_in)]
                for _ in range(fan_out)
            ])
            self.biases.append([0.0] * fan_out)
        self._sizes = sizes

    # -- inference --------------------------------------------------------

    def _forward(
        self, row: Sequence[float]
    ) -> tuple[list[list[float]], list[list[float]]]:
        activations: list[list[float]] = [list(row)]
        pre_activations: list[list[float]] = []
        current = list(row)
        for layer_idx, (weights, bias) in enumerate(
            zip(self.weights, self.biases)
        ):
            z = [
                sum(w * x for w, x in zip(weight_row, current)) + b
                for weight_row, b in zip(weights, bias)
            ]
            pre_activations.append(z)
            if layer_idx < len(self.weights) - 1:
                current = [value if value > 0.0 else 0.0 for value in z]
            else:
                current = z
            activations.append(current)
        return activations, pre_activations

    def predict(self, row: Sequence[float]) -> list[float]:
        activations, _ = self._forward(row)
        return activations[-1]

    def predict_many(self, rows: Sequence[Sequence[float]]) -> list[list[float]]:
        return [self.predict(row) for row in rows]

    # -- training ---------------------------------------------------------

    def _accumulate(
        self,
        row: Sequence[float],
        target: Sequence[float],
        grad_w: list[list[list[float]]],
        grad_b: list[list[float]],
        scale: float,
    ) -> float:
        activations, pre_activations = self._forward(row)
        output = activations[-1]
        loss = sum(
            (predicted - wanted) ** 2
            for predicted, wanted in zip(output, target)
        ) / self.output_size

        delta = [
            scale * 2.0 * (predicted - wanted) / self.output_size
            for predicted, wanted in zip(output, target)
        ]
        for layer_idx in range(len(self.weights) - 1, -1, -1):
            previous = activations[layer_idx]
            weights = self.weights[layer_idx]
            for out_idx, d in enumerate(delta):
                grad_b[layer_idx][out_idx] += d
                grad_row = grad_w[layer_idx][out_idx]
                for in_idx, value in enumerate(previous):
                    grad_row[in_idx] += d * value
            if layer_idx > 0:
                previous_delta = [0.0] * len(previous)
                for out_idx, d in enumerate(delta):
                    weight_row = weights[out_idx]
                    for in_idx, weight in enumerate(weight_row):
                        previous_delta[in_idx] += d * weight
                delta = [
                    value if z > 0.0 else 0.0
                    for value, z in zip(previous_delta, pre_activations[layer_idx - 1])
                ]
        return loss

    def _apply(
        self,
        grad_w: list[list[list[float]]],
        grad_b: list[list[float]],
        learning_rate: float,
        l2: float,
    ) -> None:
        for layer_idx in range(len(self.weights)):
            weights = self.weights[layer_idx]
            grad_layer = grad_w[layer_idx]
            for out_idx in range(len(weights)):
                for in_idx in range(len(weights[out_idx])):
                    gradient = grad_layer[out_idx][in_idx]
                    if l2:
                        gradient += l2 * weights[out_idx][in_idx]
                    weights[out_idx][in_idx] -= learning_rate * gradient
                self.biases[layer_idx][out_idx] -= (
                    learning_rate * grad_b[layer_idx][out_idx]
                )

    def _zero_grads(
        self,
    ) -> tuple[list[list[list[float]]], list[list[float]]]:
        return (
            [
                [[0.0] * self._sizes[i] for _ in range(self._sizes[i + 1])]
                for i in range(len(self._sizes) - 1)
            ],
            [[0.0] * size for size in self._sizes[1:]],
        )

    def fit(
        self,
        features: Sequence[Sequence[float]],
        targets: Sequence[Sequence[float]],
        config: MLPConfig,
        *,
        validation_features: Sequence[Sequence[float]] | None = None,
        validation_targets: Sequence[Sequence[float]] | None = None,
        progress: bool = False,
    ) -> TrainingTrace:
        if len(features) != len(targets):
            raise ValueError("features and targets must have equal length")
        if not features:
            raise ValueError("no training rows")
        if len(features[0]) != self.input_size:
            raise ValueError("feature width does not match input_size")
        if len(targets[0]) != self.output_size:
            raise ValueError("target width does not match output_size")
        if (validation_features is None) != (validation_targets is None):
            raise ValueError(
                "validation_features and validation_targets must both be given"
            )

        rng = random.Random(config.seed)
        train_losses: list[float] = []
        val_losses: list[float] = []
        best_loss = float("inf")
        best_state: tuple[
            list[list[list[float]]], list[list[float]]
        ] | None = None
        best_epoch = -1
        order = list(range(len(features)))

        for epoch in range(config.epochs):
            rng.shuffle(order)
            epoch_loss = 0.0
            for start in range(0, len(order), config.batch_size):
                batch = order[start:start + config.batch_size]
                grad_w, grad_b = self._zero_grads()
                batch_loss = 0.0
                for idx in batch:
                    batch_loss += self._accumulate(
                        features[idx], targets[idx], grad_w, grad_b,
                        scale=1.0 / len(batch),
                    )
                self._apply(
                    grad_w, grad_b,
                    config.learning_rate,
                    config.l2 / max(1, len(batch)),
                )
                epoch_loss += batch_loss
            train_loss = epoch_loss / len(features)
            train_losses.append(train_loss)

            if validation_features is not None:
                val_loss = sum(
                    sum(
                        (predicted - wanted) ** 2
                        for predicted, wanted in zip(
                            self.predict(row), target
                        )
                    ) / self.output_size
                    for row, target in zip(
                        validation_features, validation_targets
                    )
                ) / len(validation_features)
                val_losses.append(val_loss)
                if val_loss < best_loss:
                    best_loss = val_loss
                    best_epoch = epoch
                    best_state = (self._copy_weights(), self._copy_biases())
            if progress:
                message = f"epoch {epoch + 1}/{config.epochs} loss={train_loss:.5f}"
                if validation_features is not None:
                    message += f" val={val_losses[-1]:.5f}"
                print(message)

        if best_state is not None:
            self.weights, self.biases = best_state
        elif config.epochs > 0:
            best_epoch = config.epochs - 1
        return TrainingTrace(
            train_loss=tuple(train_losses),
            validation_loss=tuple(val_losses),
            best_epoch=best_epoch,
        )

    def _copy_weights(self) -> list[list[list[float]]]:
        return [
            [list(row) for row in layer] for layer in self.weights
        ]

    def _copy_biases(self) -> list[list[float]]:
        return [list(layer) for layer in self.biases]

    def state_dict(self) -> dict[str, object]:
        return {
            "input_size": self.input_size,
            "output_size": self.output_size,
            "hidden_layers": list(self.hidden_layers),
            "weights": [
                [list(row) for row in layer] for layer in self.weights
            ],
            "biases": [list(layer) for layer in self.biases],
        }

    @classmethod
    def from_state_dict(cls, data: dict[str, object]) -> "MLP":
        model = cls.__new__(cls)
        model.input_size = int(data["input_size"])
        model.output_size = int(data["output_size"])
        model.hidden_layers = tuple(
            int(v) for v in data["hidden_layers"]  # type: ignore[arg-type]
        )
        model.weights = [
            [[float(v) for v in row] for row in layer]  # type: ignore[union-attr]
            for layer in data["weights"]  # type: ignore[union-attr]
        ]
        model.biases = [
            [float(v) for v in layer]
            for layer in data["biases"]  # type: ignore[union-attr]
        ]
        model._sizes = [
            model.input_size, *model.hidden_layers, model.output_size
        ]
        return model


def save_mlp_state(model: MLP, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(model.state_dict(), fh)
        fh.write("\n")
    return path


def load_mlp_state(path: str | Path) -> MLP:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return MLP.from_state_dict(data)
