"""RU: корреляционная кластеризация каналов CCM-TAD.

Соответствует разделу 3.2.1 статьи и `detailedProfileBasedClustering` из
официального репозитория. Отличия два:
1) плотное собственное разложение нормированного лапласиана вместо `eigsh`,
   чтобы корректно работать при M, близких к числу каналов (D <= 16);
2) стандартное нормированное спектральное вложение: берутся первые M
   собственных векторов L_n (включая тривиальный), а не M векторов после
   пропуска первого. Официальный вариант на блочно-разреженной матрице
   подхватывает лишний внутриблочный вектор и дробит блок; стандартный
   вариант не ослабляет конкурента и совпадает с Ng--Jordan--Weiss.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.cluster import KMeans


def _relabel(labels: np.ndarray) -> np.ndarray:
    """RU: перенумеровывает кластеры в 0..M-1 без пропусков."""
    unique = list(dict.fromkeys(int(v) for v in labels))
    mapping = {old: new for new, old in enumerate(unique)}
    return np.asarray([mapping[int(v)] for v in labels], dtype=np.int32)


def _spectral_embedding(adjacency: np.ndarray, n_components: int) -> np.ndarray:
    """RU: U = D^{-1/2} V для первых n_components нетривиальных векторов L_n."""
    n = adjacency.shape[0]
    if n_components <= 0 or n_components >= n:
        raise ValueError(
            f"n_components={n_components} должна быть в [1, {n - 1}]"
        )
    degrees = adjacency.sum(axis=1)
    degrees = np.where(degrees > 1e-12, degrees, 1.0)
    inv_sqrt = 1.0 / np.sqrt(degrees)
    normalized = adjacency * inv_sqrt[:, None] * inv_sqrt[None, :]
    laplacian = np.eye(n) - normalized
    laplacian = 0.5 * (laplacian + laplacian.T)
    _, eigenvectors = np.linalg.eigh(laplacian)
    # Стандартное вложение: M первых собственных векторов L_n, включая
    # тривиальный. Это эквивалентно M-1 нетривиальным контрастам и не
    # подхватывает лишний внутриблочный вектор.
    selected = eigenvectors[:, :n_components]
    return selected * inv_sqrt[:, None]


def _profile_spectral_labels(
    connected_abs_corr: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
) -> np.ndarray:
    """RU: спектральная кластеризация профилей корреляций (статья, (6)-(9))."""
    n = connected_abs_corr.shape[0]
    if n_clusters == 1:
        return np.zeros(n, dtype=np.int32)
    if n_clusters == n:
        return np.arange(n, dtype=np.int32)
    if not 1 <= n_clusters <= n:
        raise ValueError(f"n_clusters={n_clusters} вне [1, {n}]")

    norms = np.linalg.norm(connected_abs_corr, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    unit_profiles = connected_abs_corr / norms
    similarity = unit_profiles @ unit_profiles.T
    similarity = np.clip(similarity, 0.0, None)
    np.fill_diagonal(similarity, 0.0)

    embedding = _spectral_embedding(similarity, n_clusters)
    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=20,
    )
    return kmeans.fit_predict(embedding).astype(np.int32)


def cluster_channels(
    x_train: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
) -> np.ndarray:
    """RU: кластеризует каналы по профилям |корреляций|.

    x_train: (n_steps, n_channels), только нормальные обучающие данные.
    Возвращает метки кластеров длины n_channels, нумерация 0..M-1.
    """
    x = np.asarray(x_train, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x_train должен иметь форму (n_steps, n_channels)")
    n_channels = x.shape[1]
    if not 1 <= n_clusters <= n_channels:
        raise ValueError(
            f"n_clusters={n_clusters} вне [1, {n_channels}]"
        )
    if n_clusters == 1:
        return np.zeros(n_channels, dtype=np.int32)
    if n_clusters == n_channels:
        return np.arange(n_channels, dtype=np.int32)

    correlation = np.corrcoef(x, rowvar=False)
    correlation = np.nan_to_num(correlation, nan=0.0, posinf=0.0, neginf=0.0)
    abs_corr = np.abs(correlation)

    # Каналы с нулевым профилем (константные) образуют отдельный кластер,
    # как в официальной реализации.
    disconnected = np.where(np.all(abs_corr < 1e-12, axis=1))[0]
    connected = np.where(~np.all(abs_corr < 1e-12, axis=1))[0]
    if len(connected) == 0:
        return np.zeros(n_channels, dtype=np.int32)

    if len(disconnected) > 0:
        if n_clusters < 2:
            return np.zeros(n_channels, dtype=np.int32)
        if len(connected) < n_clusters - 1:
            return _relabel(np.zeros(n_channels, dtype=np.int32))
        connected_labels = _profile_spectral_labels(
            abs_corr[np.ix_(connected, connected)],
            n_clusters - 1,
            random_state,
        )
        labels = np.zeros(n_channels, dtype=np.int32)
        labels[connected] = connected_labels
        labels[disconnected] = int(connected_labels.max()) + 1
        return _relabel(labels)

    connected_labels = _profile_spectral_labels(
        abs_corr[np.ix_(connected, connected)],
        n_clusters,
        random_state,
    )
    labels = np.zeros(n_channels, dtype=np.int32)
    labels[connected] = connected_labels
    labels = _relabel(labels)
    if len(np.unique(labels)) != n_clusters:
        raise RuntimeError(
            "Кластеризация вернула меньше кластеров, чем запрошено: "
            f"{len(np.unique(labels))} != {n_clusters}"
        )
    return labels


def cluster_sizes(labels: Iterable[int]) -> list[int]:
    """RU: размеры кластеров в порядке меток 0..M-1."""
    values = np.asarray(list(labels), dtype=np.int32)
    return [int(np.sum(values == label)) for label in range(int(values.max()) + 1)]


__all__ = ["cluster_channels", "cluster_sizes"]
