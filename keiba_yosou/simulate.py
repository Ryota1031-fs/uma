"""各馬の1着確率から、レースを何回も走らせて着順の出方を数える。

1回のレースは、確率の高い馬ほど先にゴールしやすい形（Plackett-Luce）で着順を決める。
「予想のぶれ」を入れると、毎回のレースで各馬の調子が少しずつ変わり、人気薄が来やすくなる
（予想そのものが外れている可能性を表す）。ぶれ0なら、買い目の確率の計算と同じ結果に近づく。
"""
from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd


def run(win_prob: dict[int, float], n: int = 10000, noise: float = 0.0, seed: int | None = None) -> np.ndarray:
    """n 回分の着順を返す。各行が1レースで、1着から順に馬番が並ぶ。"""
    nums = np.array(sorted(win_prob))
    p = np.clip(np.array([win_prob[k] for k in nums], dtype=float), 1e-9, None)
    rng = np.random.default_rng(seed)
    score = np.log(p / p.sum())[None, :] + rng.gumbel(size=(n, len(nums)))
    if noise > 0:
        score += rng.normal(scale=noise, size=(n, len(nums)))
    return nums[np.argsort(-score, axis=1)]


def summary(orders: np.ndarray) -> pd.DataFrame:
    """馬ごとの1着・2着・3着・3着以内の割合と平均着順。"""
    n, k = orders.shape
    rows = []
    for num in np.sort(orders[0]):
        pos = np.argmax(orders == num, axis=1) + 1
        rows.append({"num": int(num), "1着": (pos == 1).mean(), "2着": (pos == 2).mean(), "3着": (pos == 3).mean(),
                     "3着以内": (pos <= 3).mean(), "平均着順": pos.mean()})
    return pd.DataFrame(rows).sort_values("1着", ascending=False).reset_index(drop=True)


def top_combos(orders: np.ndarray, ticket: str, k: int = 10) -> list[tuple[str, float]]:
    """3連単・3連複・馬連・馬単で、よく出た組み合わせと割合。組番の書き方は公式の払戻と同じ。"""
    size = 3 if ticket.startswith("3連") else 2
    head = orders[:, :size]
    if ticket in ("3連複", "馬連"):
        head = np.sort(head, axis=1)
    c = Counter("-".join(map(str, r)) for r in head.tolist())
    return [(key, cnt / len(orders)) for key, cnt in c.most_common(k)]
