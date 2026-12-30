# 양력계수와 항력계수의 로그를 맞히는 네 모델 M0~M3 와 교차예측 잔차로 정하는 90% 구간
import warnings

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from abstain import FROZEN, splits
from abstain.shape import FEATURES

TARGETS = ("cl", "ln_cd")
_START = {"amplitude": 1.0, "lengths": [3.0] * len(FEATURES), "noise": 1e-3}


def _ridge():
    return RidgeCV(alphas=np.logspace(-6, 3, 19))  # 벌점은 학습 몫 안의 하나 빼기 오차로 고른다


def _fit_gp(start, x, y):
    kernel = ConstantKernel(start["amplitude"], (1e-3, 1e4)) * Matern(
        start["lengths"], (1e-2, 1e4), nu=2.5
    ) + WhiteKernel(start["noise"], (1e-6, 1e1))
    with warnings.catch_warnings():  # 범위 끝에 닿는 것은 정상이다. 범위를 더 넓히면 역행렬이 불안정해진다
        warnings.filterwarnings("ignore", message=".*is close to the specified (upper|lower) bound")
        return GaussianProcessRegressor(kernel).fit(x, y)


class TrendGP:
    """1차 릿지 추세를 뺀 나머지를 가우시안 과정으로 맞힌다. 멀리 가면 추세로 돌아간다."""

    def __init__(self, init=None):
        self.init = init or _START

    def fit(self, x, y):
        self.trend_ = make_pipeline(StandardScaler(), _ridge()).fit(x, y)
        rest = np.asarray(y) - self.trend_.predict(x)
        self.scale_ = rest.std()
        x, rest = self.trend_[0].transform(x), rest / self.scale_
        starts = [self.init] if self.init == _START else [self.init, _START]
        # 한 시작점만 쓰면 튀는 건이 섞일 때 전부 잡음으로 보는 곳에서 멈춘다. 학습 우도가 높은 쪽을 쓴다(사후 수정)
        self.gp_ = max((_fit_gp(s, x, rest) for s in starts), key=lambda g: g.log_marginal_likelihood_value_)
        return self

    def predict(self, x, return_std=False):
        mean, std = self.gp_.predict(self.trend_[0].transform(x), return_std=True)
        mean = self.trend_.predict(x) + self.scale_ * mean
        return (mean, self.scale_ * std) if return_std else mean

    def params(self):
        k = self.gp_.kernel_
        return {"amplitude": float(k.k1.k1.constant_value), "lengths": [float(v) for v in k.k1.k2.length_scale],
                "noise": float(k.k2.noise_level)}


class Model:
    """모델 하나. CL 은 그대로, CD 는 로그로 맞힌다."""

    def __init__(self, kind, init=None):
        self.kind, self.init = kind, init or {}

    def _part(self, target):
        if self.kind == "M0":
            return DummyRegressor()
        if self.kind == "M1":
            return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), StandardScaler(), _ridge())
        if self.kind == "M2":
            return TrendGP(self.init.get(target))
        if self.kind == "M3":
            return LinearRegression()
        raise ValueError(f"없는 모델이다: {self.kind}")

    def _x(self, table, target):
        if self.kind != "M3":
            return table[FEATURES].to_numpy(float)
        return (table[["nf_cl"]] if target == "cl" else np.log(table[["nf_cd"]])).to_numpy(float)

    def fit(self, table):
        y = {"cl": table["cl"].to_numpy(), "ln_cd": np.log(table["cd"].to_numpy())}
        self.parts = {t: self._part(t).fit(self._x(table, t), y[t]) for t in TARGETS}
        return self

    def predict(self, table):
        """cl, cd 예측 표. M2 는 표준편차도 준다. 숫자가 아닌 입력은 빈 값으로 둔다."""
        out = pd.DataFrame(index=table.index)
        for target in TARGETS:
            x = self._x(table, target)
            ok = np.isfinite(x).all(axis=1)
            mean, std = np.full(len(x), np.nan), np.full(len(x), np.nan)
            if ok.any() and self.kind == "M2":
                mean[ok], std[ok] = self.parts[target].predict(x[ok], return_std=True)
                out[f"sd_{target}"] = std
            elif ok.any():
                mean[ok] = self.parts[target].predict(x[ok])
            out["cl" if target == "cl" else "cd"] = mean if target == "cl" else np.exp(mean)
        return out

    def gp_init(self):
        """다음 맞춤의 출발점으로 쓸 M2 하이퍼파라미터."""
        return {t: self.parts[t].params() for t in TARGETS}


def cross_predict(kind, table, seed, init=None):
    """table 안에서만 돌린 교차예측. 행 순서는 table 과 같다."""
    parts = []
    for train, test in splits.kfold(table["name"].tolist(), seed):
        model = Model(kind, init).fit(splits.pick(table, train))
        parts.append(model.predict(splits.blind(splits.pick(table, test))))
    return pd.concat(parts).loc[table.index]


def interval_width(kind, table, init=None):
    """학습 몫 안 교차예측 잔차 절댓값의 90% 지점. CL 과 ln CD 각각이다."""
    pred = cross_predict(kind, table, FROZEN["cv"]["inner_seed"], init)
    level = FROZEN["cv"]["interval_level"]
    return {"cl": float(np.quantile(np.abs(pred["cl"] - table["cl"]), level)),
            "ln_cd": float(np.quantile(np.abs(np.log(pred["cd"] / table["cd"])), level))}
