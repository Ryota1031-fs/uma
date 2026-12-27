"""各馬の1着確率を出し、そこから券種ごとの確率を計算する。

- オッズどおり: 単勝オッズの逆数をレース内で合計1にしたもの（世の中の見立て）
- LightGBM: 過去成績などから、レースの中で1着になる確率（合計1）を学習する。
  オッズありの版はオッズの確率を出発点にして補正だけを学び、オッズなしの版は過去成績だけで出す
券種の確率は Harville 法（1着確率から順に条件付きで掛け合わせる）を、2・3着は人気薄が来やすいよう補正して出す。
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from .features import BASE_FEATURES, ODDS_FEATURES, RACE_KEY

TICKET_TYPES = ["単勝", "複勝", "ワイド", "馬連", "馬単", "3連複", "3連単"]


def normalize_in_race(df: pd.DataFrame, values) -> pd.Series:
    s = pd.Series(np.asarray(values, dtype=float), index=df.index)
    return s / s.groupby(df[RACE_KEY]).transform("sum")


class MarketModel:
    name = "オッズどおり"

    def fit(self, df: pd.DataFrame) -> "MarketModel":
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        p = df["odds_prob"].fillna(df["odds_prob"].min() if df["odds_prob"].notna().any() else 0.01)
        return normalize_in_race(df, p)


def _X(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    return df.reindex(columns=features).apply(pd.to_numeric, errors="coerce").astype(float)


def race_softmax(score, races) -> np.ndarray:
    """レースごとに exp(score) を合計1にする。"""
    s = pd.Series(np.asarray(score, dtype=float))
    s = s - s.groupby(np.asarray(races)).transform("max").to_numpy()
    e = np.exp(s)
    return (e / e.groupby(np.asarray(races)).transform("sum").to_numpy()).to_numpy()


def market_logit(df: pd.DataFrame) -> np.ndarray:
    """オッズの確率の対数。オッズがない馬は小さめの値にする。"""
    o = df["odds_prob"].to_numpy(dtype=float) if "odds_prob" in df else np.full(len(df), np.nan)
    return np.log(np.where(np.isnan(o), 0.01, np.clip(o, 1e-4, 1)))


def _race_softmax_objective(races: np.ndarray):
    """レースの中で1着になる確率（全頭の合計が1）として学ぶための損失。"""
    def objective(preds, data):
        p = race_softmax(preds, races)
        return p - data.get_label(), np.maximum(p * (1 - p), 1e-6)
    return objective


class GBMModel:
    """LightGBM で、レースの中で1着になる確率を学ぶ。

    オッズありの版は、オッズの確率を出発点にして、過去成績などから「オッズのずれ」だけを小さく学ぶ。
    オッズなしの版は、過去成績などだけから確率を出す。
    """
    PARAMS = {
        False: dict(num_boost_round=600, learning_rate=0.03, num_leaves=15, min_data_in_leaf=100),
        True: dict(num_boost_round=300, learning_rate=0.01, num_leaves=7, min_data_in_leaf=200),
    }

    def __init__(self, use_odds: bool = False, features: list[str] | None = None):
        self.features = features or (BASE_FEATURES + (ODDS_FEATURES if use_odds else []))
        self.booster = None

    @property
    def use_odds(self) -> bool:
        return any(f in ODDS_FEATURES for f in self.features)

    @property
    def name(self) -> str:
        return "LightGBM（オッズあり）" if self.use_odds else "LightGBM（オッズなし）"

    def _offset(self, df: pd.DataFrame) -> np.ndarray:
        return market_logit(df) if self.use_odds else np.zeros(len(df))

    def fit(self, df: pd.DataFrame) -> "GBMModel":
        import lightgbm as lgb

        d = df[df["position"].notna()].sort_values(RACE_KEY, kind="stable")
        races = pd.factorize(d[RACE_KEY])[0]
        p = dict(self.PARAMS[self.use_odds])
        rounds = p.pop("num_boost_round")
        data = lgb.Dataset(_X(d, self.features), (d["position"] == 1).astype(float).to_numpy(),
                           init_score=self._offset(d))
        params = dict(objective=_race_softmax_objective(races), bagging_fraction=0.8, bagging_freq=1,
                      feature_fraction=0.8, lambda_l2=10.0, verbose=-1, seed=0, **p)
        self.booster = lgb.train(params, data, num_boost_round=rounds)
        return self

    def predict(self, df: pd.DataFrame) -> pd.Series:
        score = self.booster.predict(_X(df, self.features), raw_score=True) + self._offset(df)
        return pd.Series(race_softmax(score, df[RACE_KEY]), index=df.index)

    def importance(self) -> pd.Series:
        b = self.booster
        return pd.Series(b.feature_importance("gain"), index=b.feature_name()).sort_values(ascending=False)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(path))

    @classmethod
    def load(cls, path: Path) -> "GBMModel":
        import lightgbm as lgb

        booster = lgb.Booster(model_file=str(path))
        m = cls(features=booster.feature_name())
        m.booster = booster
        return m


def _key(nums) -> str:
    return "-".join(str(n) for n in nums)


# 2着・3着を決めるときに1着確率を何乗するか（Harville 法なら1）。1より小さいと、人気薄が2・3着に来やすくなる。
# 2026年5月〜12月の約2,300レースで、実際の2着馬・3着馬に一番よく当てはまった値（1のままより明らかに良い）
LAMBDA_2ND, LAMBDA_3RD = 0.8, 0.68


def ticket_probs(win_prob: dict[int, float], lam2: float = LAMBDA_2ND,
                 lam3: float = LAMBDA_3RD) -> dict[str, dict[str, float]]:
    """馬番→1着確率 から、券種ごとの {組番: 確率} を返す。組番の書き方は公式の払戻と同じ。"""
    nums = sorted(win_prob)
    p = np.array([win_prob[n] for n in nums], dtype=float)
    p = p / p.sum()
    q2 = np.clip(p, 1e-12, None) ** lam2
    q3 = np.clip(p, 1e-12, None) ** lam3
    n = len(nums)
    # P(1着i, 2着j, 3着k) を n×n×n の表にする
    rest1 = np.clip(q2.sum() - q2, 1e-12, None)
    p12 = p[:, None] * q2[None, :] / rest1[:, None]
    np.fill_diagonal(p12, 0)
    rest2 = np.clip(q3.sum() - q3[:, None] - q3[None, :], 1e-12, None)
    p123 = p12[:, :, None] * q3[None, None, :] / rest2[:, :, None]
    idx = np.arange(n)
    p123[idx, :, idx] = 0
    p123[:, idx, idx] = 0
    top3 = p123.sum(axis=(1, 2)) + p123.sum(axis=(0, 2)) + p123.sum(axis=(0, 1))
    out = {t: {} for t in TICKET_TYPES}
    for i in range(n):
        out["単勝"][str(nums[i])] = float(p[i])
        out["複勝"][str(nums[i])] = float(min(top3[i], 1.0))
    for i, j in combinations(range(n), 2):
        a, b = nums[i], nums[j]
        out["馬連"][_key((a, b))] = float(p12[i, j] + p12[j, i])
        out["馬単"][_key((a, b))] = float(p12[i, j])
        out["馬単"][_key((b, a))] = float(p12[j, i])
        # ワイド: 2頭とも3着以内
        w = sum(p123[x, y, :].sum() + p123[x, :, y].sum() + p123[:, x, y].sum() for x, y in ((i, j), (j, i)))
        out["ワイド"][_key((a, b))] = float(w)
    for i, j, k in combinations(range(n), 3):
        tri = [(i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)]
        out["3連複"][_key((nums[i], nums[j], nums[k]))] = float(sum(p123[x] for x in tri))
        for x in tri:
            out["3連単"][_key(nums[c] for c in x)] = float(p123[x])
    return out


def top_tickets(win_prob: dict[int, float], n: int = 5) -> dict[str, list[tuple[str, float]]]:
    return {t: sorted(probs.items(), key=lambda kv: -kv[1])[:n] for t, probs in ticket_probs(win_prob).items()}
