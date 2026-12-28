"""LSTM-агент: реконструкция окна и балл аномальности."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from agents.base import BaseAgent
from agents.contracts import AgentRequest, AgentResponse, AgentStatus

ScoreAggregation = Literal["mean", "max"]


def make_windows(
    x: np.ndarray,
    window_size: int,
    stride: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """RU: Нарезает ряд на окна.

Возвращает windows формы (n_windows, window_size, n_channels)
и стартовые индексы.

    EN: Split a 2D series into sliding windows.
    """

    if x.ndim != 2:
        raise ValueError(f"Ожидался двумерный массив, получено {x.shape}")
    if x.shape[0] < window_size:
        raise ValueError("Ряд короче размера окна")

    starts = np.arange(0, x.shape[0] - window_size + 1, stride)
    windows = np.stack([x[start : start + window_size] for start in starts])
    return windows.astype(np.float32), starts


def fit_scaler(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """RU: Вычисляет среднее и стандартное отклонение по каналам.

    EN: Compute per-channel mean and standard deviation.
    """
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-9] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def apply_scaler(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """RU: Стандартизует ряд заданными средними и std.

    EN: Standardize a series with given mean and std.
    """
    return ((x - mean) / std).astype(np.float32)


class LSTMAutoencoder(nn.Module):
    """Сжимает окно в латентный вектор и восстанавливает его."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        num_layers: int = 1,
    ) -> None:
        """RU: Инициализирует слои LSTM-автоэнкодера.

        EN: Initialize the LSTM autoencoder layers.
        """
        super().__init__()
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim
        self.encoder = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_dim, input_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """RU: Восстанавливает входное окно.

        EN: Reconstruct the input window.
        """
        _, (hidden, _) = self.encoder(x)
        latent = self.to_latent(hidden[-1])
        decoder_input = self.from_latent(latent).unsqueeze(1)
        decoder_input = decoder_input.repeat(1, x.size(1), 1)
        decoded, _ = self.decoder(decoder_input)
        return self.output(decoded)


@dataclass
class TrainHistory:
    loss: list[float]


class LSTMAgent(BaseAgent):
    """Агент-детектор на LSTM-автоэнкодере."""

    name = "lstm_agent"
    version = "0.2.0"
    capabilities = ("reconstruction", "anomaly_score", "channel_attribution")

    def __init__(
        self,
        n_channels: int,
        window_size: int,
        hidden_dim: int = 64,
        latent_dim: int = 32,
        num_layers: int = 1,
        lr: float = 1e-3,
        seed: int = 0,
        device: str | None = None,
        score_aggregation: ScoreAggregation = "mean",
    ) -> None:
        """RU: Инициализирует LSTM-агент, модель и scaler.

        EN: Initialize the LSTM agent, model, and scaler.
        """
        if score_aggregation not in ("mean", "max"):
            raise ValueError(
                "score_aggregation должен быть 'mean' или 'max', "
                f"получено {score_aggregation!r}"
            )

        self.n_channels = n_channels
        self.window_size = window_size
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.num_layers = num_layers
        self.lr = lr
        self.seed = seed
        self.score_aggregation = score_aggregation
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self.model = LSTMAutoencoder(
            input_dim=n_channels,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
        ).to(self.device)
        self.mean: np.ndarray | None = None
        self.std: np.ndarray | None = None
        self.history = TrainHistory(loss=[])
        self._optimizer: torch.optim.Optimizer | None = None

    # ------------------------------------------------------------------
    # Обучение
    # ------------------------------------------------------------------
    def _windows_tensor(self, x: np.ndarray) -> torch.Tensor:
        """RU: Преобразует ряд в тензор скользящих окон.

        EN: Convert a series to a tensor of sliding windows.
        """
        windows, _ = make_windows(x, self.window_size, stride=1)
        return torch.from_numpy(windows).to(self.device)

    def _train_epochs(
        self,
        x: np.ndarray,
        epochs: int,
        batch_size: int,
        lr: float | None = None,
    ) -> None:
        """RU: Обучает автоэнкодер заданное число эпох.

        EN: Train the autoencoder for a number of epochs.
        """
        if self.mean is None or self.std is None:
            self.mean, self.std = fit_scaler(x)

        scaled = apply_scaler(x, self.mean, self.std)
        tensor = self._windows_tensor(scaled)
        loader = DataLoader(
            TensorDataset(tensor),
            batch_size=batch_size,
            shuffle=True,
        )
        target_lr = float(lr if lr is not None else self.lr)
        if self._optimizer is None:
            self._optimizer = torch.optim.Adam(
                self.model.parameters(), lr=target_lr
            )
        else:
            for group in self._optimizer.param_groups:
                group["lr"] = target_lr
        optimizer = self._optimizer
        loss_fn = nn.MSELoss()

        self.model.train()
        for _ in range(epochs):
            epoch_loss = 0.0
            for (batch,) in loader:
                optimizer.zero_grad(set_to_none=True)
                reconstruction = self.model(batch)
                loss = loss_fn(reconstruction, batch)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.detach()) * batch.size(0)
            self.history.loss.append(epoch_loss / len(loader.dataset))

    def set_scaler(self, x: np.ndarray) -> None:
        """RU: Фиксирует scaler по заданному ряду (например, train).

Нужно, когда обучение идёт на одном split'е, а нормализацию требуется
взять с другого (H9: `scratch` обучается на validation, а scaler — с train).
После вызова `_train_epochs` не пересчитывает scaler.

        EN: Fit the scaler on a given series without training.

Useful when training on one split but normalizing with statistics from
another. `_train_epochs` keeps an already-set scaler.
        """
        self.mean, self.std = fit_scaler(x)

    def fit(
        self,
        x_train: np.ndarray,
        epochs: int = 50,
        batch_size: int = 64,
    ) -> None:
        """RU: Обучает агента на нормальных тренировочных данных.

        EN: Fit the agent on normal training data.
        """
        self._optimizer = None
        self._train_epochs(x_train, epochs=epochs, batch_size=batch_size)

    def finetune(
        self,
        x_validation: np.ndarray,
        epochs: int = 20,
        batch_size: int = 64,
        lr: float | None = None,
    ) -> None:
        """RU: Дообучает агента на validation-данных.

        Состояние Adam сохраняется между вызовами (если оно уже есть):
        меняется только learning rate в param_groups. Это продолжение
        оптимизации, а не перезапуск с нулевыми моментами.

        EN: Fine-tune the agent on validation data while preserving the
        existing Adam state (only the learning rate is updated).
        """
        self._train_epochs(
            x_validation,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr if lr is not None else self.lr * 0.1,
        )

    # ------------------------------------------------------------------
    # Инференс
    # ------------------------------------------------------------------
    @torch.no_grad()
    def score_series(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """RU: Считает score и вклады по каждому моменту времени.

score_aggregation="mean" — среднее по покрывающим окнам;
score_aggregation="max" — максимум по покрывающим окнам
(лучше для точечных аномалий, но шумнее).

Возвращает:
- score: (n_steps,), NaN для первых window_size-1 точек;
- contributions: (n_steps, n_channels), NaN там же;
- confidence: (n_steps,), NaN там же.

        EN: Compute per-timestep anomaly scores and channel contributions.
        """

        if self.mean is None or self.std is None:
            raise RuntimeError("Сначала вызовите fit()")

        scaled = apply_scaler(x, self.mean, self.std)
        windows, starts = make_windows(scaled, self.window_size, stride=1)
        tensor = torch.from_numpy(windows).to(self.device)

        self.model.eval()
        reconstruction = self.model(tensor).cpu().numpy()
        errors = (reconstruction - windows) ** 2  # (n_windows, window, channels)
        step_errors = errors.mean(axis=2)  # (n_windows, window)
        channel_errors = errors.mean(axis=1)  # (n_windows, channels)

        n_steps = x.shape[0]
        score = np.full(n_steps, np.nan, dtype=np.float64)
        contributions = np.full(
            (n_steps, self.n_channels),
            np.nan,
            dtype=np.float64,
        )

        if self.score_aggregation == "mean":
            score_sum = np.zeros(n_steps, dtype=np.float64)
            score_count = np.zeros(n_steps, dtype=np.float64)
            contribution_sum = np.zeros(
                (n_steps, self.n_channels),
                dtype=np.float64,
            )

            for row, start in enumerate(starts):
                stop = start + self.window_size
                score_sum[start:stop] += step_errors[row]
                score_count[start:stop] += 1.0
                contribution_sum[start:stop] += channel_errors[row]

            valid = score_count > 0
            score[valid] = score_sum[valid] / score_count[valid]
            contributions[valid] = (
                contribution_sum[valid] / score_count[valid, None]
            )
        else:
            score_max = np.full(n_steps, -np.inf, dtype=np.float64)
            for row, start in enumerate(starts):
                for offset in range(self.window_size):
                    timestamp = start + offset
                    value = step_errors[row, offset]
                    if value > score_max[timestamp]:
                        score_max[timestamp] = value
                        contributions[timestamp] = channel_errors[row]

            valid = np.isfinite(score_max)
            score[valid] = score_max[valid]

        confidence = np.full(n_steps, np.nan, dtype=np.float64)
        confidence[valid] = 1.0 / (1.0 + score[valid])

        return {
            "score": score,
            "contributions": contributions,
            "confidence": confidence,
        }

    def _predict(self, request: AgentRequest) -> AgentResponse:
        """RU: Контракт агента для одного окна.

        EN: Score one window and return an agent response.
        """

        if request.window.ndim != 2:
            raise ValueError("window должен иметь форму (time_steps, n_channels)")
        if request.window.shape[0] != self.window_size:
            raise ValueError(
                f"Ожидалось окно длины {self.window_size}, "
                f"получено {request.window.shape[0]}"
            )

        result = self.score_series(request.window)
        valid = np.isfinite(result["score"])
        if not valid.any():
            return AgentResponse(
                agent=self.name,
                status=AgentStatus.ABSTAIN,
                error="Нет валидных score в окне",
                metadata={
                    "window_size": self.window_size,
                    "score_aggregation": self.score_aggregation,
                },
            )

        score = float(np.nanmax(result["score"]))
        confidence = float(np.nanmean(result["confidence"]))
        argmax = int(np.nanargmax(result["score"]))
        contributions = result["contributions"][argmax]

        return AgentResponse(
            agent=self.name,
            status=AgentStatus.OK,
            score=score,
            confidence=confidence,
            contributions=contributions,
            metadata={
                "window_size": self.window_size,
                "n_channels": self.n_channels,
                "score_aggregation": self.score_aggregation,
                "parameter_count": self.parameter_count(),
            },
        )

    # ------------------------------------------------------------------
    # Утилиты
    # ------------------------------------------------------------------
    def parameter_count(self) -> int:
        """RU: Возвращает число обучаемых параметров.

        EN: Return the number of trainable parameters.
        """
        return sum(
            parameter.numel()
            for parameter in self.model.parameters()
            if parameter.requires_grad
        )

    def save(self, path: str | Path) -> None:
        """RU: Сохраняет модель, scaler и историю обучения.

        EN: Save model, scaler, and training history to disk.
        """
        payload = {
            "config": {
                "n_channels": self.n_channels,
                "window_size": self.window_size,
                "hidden_dim": self.hidden_dim,
                "latent_dim": self.latent_dim,
                "num_layers": self.num_layers,
                "lr": self.lr,
                "seed": self.seed,
                "score_aggregation": self.score_aggregation,
            },
            "state_dict": self.model.state_dict(),
            "mean": None if self.mean is None else self.mean.tolist(),
            "std": None if self.std is None else self.std.tolist(),
            "loss": list(self.history.loss),
            "format_version": 2,
        }
        torch.save(payload, path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: str | None = None,
    ) -> "LSTMAgent":
        """RU: Загружает агента с диска безопасно (`weights_only=True`).

        Чекпоинты содержат только примитивы, списки, скалярные значения и
        `state_dict` тензоров; scaler сериализуется списками. Старые
        чекпоинты со встроенными numpy-массивами этим загрузчиком не
        поддерживаются — их надо пересохранить текущим кодом.

        EN: Load an agent from disk with `weights_only=True`; only tensors
        and primitive containers are stored.
        """
        payload = torch.load(path, map_location=device, weights_only=True)
        if not isinstance(payload, dict) or "config" not in payload:
            raise ValueError(f"Некорректный чекпоинт агента: {path}")
        agent = cls(**payload["config"], device=device)
        agent.model.load_state_dict(payload["state_dict"])
        mean = payload.get("mean")
        std = payload.get("std")
        agent.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        agent.std = None if std is None else np.asarray(std, dtype=np.float32)
        agent.history = TrainHistory(loss=list(payload.get("loss", [])))
        return agent
