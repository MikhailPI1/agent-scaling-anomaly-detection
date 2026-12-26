"""RU: архитектура CCM-TAD (адаптация официального кода).

Оригинал: https://github.com/Secure-and-Intelligent-Systems-Lab/CCM-TAD
(models/CCM_TAD.py, models/CausalLinearLayer.py; MIT).

Изменения: убраны argparse-зависимости, `__Model__` сделан обычным классом,
сохранены кластерное мультивложение, причинные линейные слои, причинный
микшер и голова восстановления последней точки окна.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F, init


class Permute(nn.Module):
    def __init__(self, *dims: int) -> None:
        super().__init__()
        self.dims = dims

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(*self.dims)


class CausalLinearLayer(nn.Module):
    """RU: линейный слой с причинной маской весов (статья, (11)-(13))."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter("bias", None)
        self.register_buffer(
            "mask", self._causal_mask(in_features, out_features)
        )
        self.reset_parameters()

    @staticmethod
    def _causal_mask(rows: int, cols: int) -> torch.Tensor:
        matrix = torch.zeros(rows, cols)
        n = rows
        for j in range(cols, 0, -1):
            matrix[:n, j - 1] = 1.0 / n
            n = max(n - 1, 1)
        return matrix

    def reset_parameters(self) -> None:
        init.xavier_uniform_(self.weight)
        if self.bias is not None:
            init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("Ожидался тензор [batch, rows, in_features]")
        masked_weight = self.weight * self.mask
        return F.linear(x, masked_weight.T, self.bias)


class MultiHeadEmbedding(nn.Module):
    """RU: отдельное вложение на каждый кластер каналов."""

    def __init__(
        self,
        d_model: int,
        channel: int,
        clusterid: Sequence[int],
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.channel = int(channel)
        labels = np.asarray(clusterid, dtype=np.int32)
        if len(labels) != self.channel:
            raise ValueError(
                f"clusterid длины {len(labels)} != channel={self.channel}"
            )
        unique = list(dict.fromkeys(int(v) for v in labels))
        if unique != list(range(len(unique))):
            raise ValueError("clusterid должен быть перенумерован 0..M-1")
        self.nheads = len(unique)
        if self.nheads > self.channel:
            raise ValueError("Число кластеров не может превышать число каналов")

        self.groupidx: list[list[int]] = []
        self.c: list[int] = []
        self.d: list[int] = []
        for label in range(self.nheads):
            indices = np.where(labels == label)[0].tolist()
            self.groupidx.append(indices)
            self.c.append(len(indices))
            self.d.append(int(len(indices) / self.channel * self.d_model))
        self.d[-1] += self.d_model - sum(self.d)
        if any(value < 1 for value in self.d):
            raise ValueError(
                f"Нулевая размерность вложения кластера: d={self.d}"
            )
        self.layers = nn.ModuleList(
            [nn.Linear(self.c[i], self.d[i]) for i in range(self.nheads)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        result = torch.zeros(
            (batch, length, self.d_model), device=x.device, dtype=x.dtype
        )
        start = 0
        for i in range(self.nheads):
            stop = start + self.d[i]
            result[:, :, start:stop] = self.layers[i](
                x[:, :, self.groupidx[i]]
            )
            start = stop
        return result


class TemporalMixer(nn.Module):
    def __init__(
        self,
        input_seq: int,
        out_seq: int,
        d_model: int,
        dropout: float,
        factor: int,
        mixer_type: str,
    ) -> None:
        super().__init__()
        self.dropout_layer = nn.Dropout(dropout)
        if mixer_type == "linear":
            self.layers = nn.Sequential(
                nn.Linear(input_seq, int(out_seq * factor)),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(int(out_seq * factor), out_seq),
            )
        elif mixer_type == "causal":
            self.layers = nn.Sequential(
                CausalLinearLayer(input_seq, int(out_seq * factor)),
                nn.GELU(),
                nn.Dropout(dropout),
                CausalLinearLayer(int(out_seq * factor), out_seq),
            )
        elif mixer_type == "none":
            self.layers = nn.Sequential()
        else:
            raise NotImplementedError(f"Неизвестный mixer_type={mixer_type!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.layers(x)
        return x.transpose(1, 2)


class CausalMixer(nn.Module):
    def __init__(
        self,
        input_seq: int,
        out_seq: int,
        d_model: int,
        dropout: float,
        tfactor: int,
        dfactor: int,
        mixer_type: str,
    ) -> None:
        super().__init__()
        self.temporal_mixer = TemporalMixer(
            input_seq=input_seq,
            out_seq=out_seq,
            d_model=d_model,
            dropout=dropout,
            factor=tfactor,
            mixer_type=mixer_type,
        )
        self.dropout_layer = nn.Dropout(dropout)
        self.norm1 = nn.Sequential(
            Permute(0, -1, 1),
            nn.BatchNorm1d(d_model),
            Permute(0, -1, 1),
        )
        self.norm2 = nn.Sequential(
            Permute(0, -1, 1),
            nn.BatchNorm1d(d_model),
            Permute(0, -1, 1),
        )
        self.embedding_mixer = nn.Sequential(
            nn.Linear(d_model, int(d_model * dfactor)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(d_model * dfactor), d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm1(
            x + self.dropout_layer(self.temporal_mixer(x))
        )
        x = self.norm2(
            residual
            + x
            + self.dropout_layer(self.embedding_mixer(x))
        )
        return x


class Head(nn.Module):
    def __init__(self, d_model: int, channel: int) -> None:
        super().__init__()
        self.head = nn.Linear(d_model, channel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class CCMTAD(nn.Module):
    """RU: CCM-TAD, восстановление последней точки окна (причинный режим)."""

    def __init__(
        self,
        c_in: int,
        seq_len: int,
        d_model: int,
        cluster_ids: Sequence[int],
        *,
        pred_len: int = 1,
        num_mix: int = 1,
        tfactor: int = 1,
        dfactor: int = 1,
        dropout: float = 0.05,
        embedding_dropout: float = 0.05,
        input_dropout: float = 0.0,
        mixer_type: str = "causal",
    ) -> None:
        super().__init__()
        self.c_in = int(c_in)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.d_model = int(d_model)
        self.num_mix = int(num_mix)
        self.cluster_ids = [int(v) for v in cluster_ids]

        self.input_dropout = nn.Dropout(input_dropout)
        self.multi_embedding = MultiHeadEmbedding(
            d_model=d_model,
            channel=c_in,
            clusterid=cluster_ids,
        )
        self.mixers = nn.ModuleList(
            [
                CausalMixer(
                    input_seq=seq_len,
                    out_seq=seq_len,
                    d_model=d_model,
                    dropout=dropout,
                    tfactor=tfactor,
                    dfactor=dfactor,
                    mixer_type=mixer_type,
                )
                for _ in range(num_mix)
            ]
        )
        self.norm = nn.Sequential(
            Permute(0, -1, 1),
            nn.BatchNorm1d(d_model),
            Permute(0, -1, 1),
        )
        self.norm0 = nn.Sequential(
            Permute(0, -1, 1),
            nn.BatchNorm1d(d_model),
            Permute(0, -1, 1),
        )
        self.embedding_dropout_layer = nn.Dropout(embedding_dropout)
        self.mixer_dropout_layer = nn.Dropout(dropout)
        self.head = Head(d_model=d_model, channel=self.c_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        x = self.input_dropout(x)
        x_emb = self.embedding_dropout_layer(self.multi_embedding(x))
        x_emb = self.norm0(x_emb)
        residual = y = x_emb
        for mixer in self.mixers:
            y = mixer(y)
        y = self.norm(residual + self.mixer_dropout_layer(y))
        out = self.head(y)
        return out[:, -self.pred_len :, :]


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def count_state_bytes(model: nn.Module) -> int:
    return int(
        sum(t.numel() * t.element_size() for t in model.state_dict().values())
    )


def parameter_count_formula(
    c_in: int,
    seq_len: int,
    d_model: int,
    cluster_ids: Sequence[int],
    *,
    pred_len: int = 1,
    num_mix: int = 1,
    tfactor: int = 1,
    dfactor: int = 1,
) -> int:
    """RU: точная формула числа обучаемых параметров CCMTAD.

    Используется для подбора d_model под фиксированный бюджет без
    многократного создания модели; проверяется тестом.
    """
    labels = np.asarray(cluster_ids, dtype=np.int32)
    sizes = [int(np.sum(labels == label)) for label in range(labels.max() + 1)]
    d_parts = [int(c / c_in * d_model) for c in sizes]
    d_parts[-1] += d_model - sum(d_parts)
    embedding = sum(c * d for c, d in zip(sizes, d_parts)) + d_model

    temporal = 2 * seq_len * seq_len * tfactor + seq_len * tfactor + seq_len
    embedding_mixer = 2 * dfactor * d_model * d_model + d_model * dfactor + d_model
    mixer_params = temporal + embedding_mixer + 4 * d_model
    batch_norms = 4 * d_model  # norm0 и финальный norm: по 2*d_model
    head = d_model * c_in + c_in
    return int(
        embedding + num_mix * mixer_params + batch_norms + head
    )


__all__ = [
    "CCMTAD",
    "CausalLinearLayer",
    "CausalMixer",
    "MultiHeadEmbedding",
    "count_state_bytes",
    "count_trainable_parameters",
    "parameter_count_formula",
]
