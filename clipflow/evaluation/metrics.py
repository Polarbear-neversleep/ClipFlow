"""Offline evaluation metrics: recall@k, hit-rate@k, NDCG@k, AUC.

All functions are pure and operate on plain python/numpy structures so they
can be unit-tested on tiny hand-checked inputs.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np


def recall_at_k(retrieved: Sequence[int], relevant: Iterable[int], k: int) -> float:
    """Fraction of a user's relevant items that appear in the top-k list.

    recall@k = |top_k(retrieved) ∩ relevant| / |relevant|.
    Returns 0.0 when the user has no relevant items (undefined -> excluded by
    caller convention; here we defensively return 0.0).
    """
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    top_k = set(retrieved[:k])
    return len(top_k & relevant_set) / len(relevant_set)


def hit_rate_at_k(retrieved: Sequence[int], relevant: Iterable[int], k: int) -> float:
    """1.0 if any relevant item is in the top-k, else 0.0."""
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    return 1.0 if set(retrieved[:k]) & relevant_set else 0.0


def dcg_at_k(relevances: Sequence[float], k: int) -> float:
    """Discounted cumulative gain with the log2(rank+1) discount (1-indexed)."""
    rels = np.asarray(relevances[:k], dtype=float)
    if rels.size == 0:
        return 0.0
    discounts = np.log2(np.arange(2, rels.size + 2))
    return float(np.sum(rels / discounts))


# 学习07｜IDCG必须知道本次评价范围内的全部相关项。
# 本函数从传入标签列表推断理想排序；完整曝光池可用，但只传top10就丢失池外正例。
def ndcg_at_k(ranked_relevances: Sequence[float], k: int) -> float:
    """Normalised DCG@k for a single ranked candidate list.

    ``ranked_relevances`` is the relevance of each candidate in *predicted*
    order. IDCG uses the ideal (descending) ordering of the same relevances.
    Returns 0.0 when there is no positive relevance.
    """
    dcg = dcg_at_k(ranked_relevances, k)
    ideal = dcg_at_k(sorted(ranked_relevances, reverse=True), k)
    if ideal == 0.0:
        return 0.0
    return dcg / ideal


def recommendation_ndcg_at_k(retrieved: Sequence[int], relevant: Iterable[int], k: int) -> float:
    """推荐列表指标：IDCG来自完整GT，包括未被召回、目录外的正例。

    与曝光池的ndcg_at_k分开，防止将top-k里仅有的命中当成全部正例。
    重复推荐只给第一次出现计分，避免同一正例重复贡献DCG。
    """
    gt = set(relevant)
    if k <= 0 or not gt:
        return 0.0
    seen = set()
    labels = []
    for item in retrieved[:k]:
        labels.append(float(item in gt and item not in seen))
        seen.add(item)
    return dcg_at_k(labels, k) / dcg_at_k([1.0] * min(k, len(gt)), k)


def mean_recall_at_k(
    per_user_retrieved: dict[int, Sequence[int]],
    per_user_relevant: dict[int, set[int]],
    k: int,
) -> float:
    """Average recall@k across users that have >= 1 relevant item."""
    scores = [
        recall_at_k(per_user_retrieved.get(u, []), rel, k)
        for u, rel in per_user_relevant.items()
        if rel
    ]
    return float(np.mean(scores)) if scores else 0.0


def mean_hit_rate_at_k(
    per_user_retrieved: dict[int, Sequence[int]],
    per_user_relevant: dict[int, set[int]],
    k: int,
) -> float:
    scores = [
        hit_rate_at_k(per_user_retrieved.get(u, []), rel, k)
        for u, rel in per_user_relevant.items()
        if rel
    ]
    return float(np.mean(scores)) if scores else 0.0
