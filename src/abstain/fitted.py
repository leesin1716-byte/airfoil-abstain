# 1000건으로 미리 맞춘 M2 를 숫자 표(data/model.json)로 옮기고, 그 표만으로 다시 예측하는 모듈
# 웹 화면(web/model.js)도 같은 표와 같은 식을 쓴다. 맞추는 방법 자체는 models.py 에 있다.
import json

import numpy as np
import pandas as pd

from abstain import ROOT
from abstain.shape import FEATURES

PATH = ROOT / "data" / "model.json"


def export(model, limits):
    """맞춘 models.Model("M2") 와 규칙의 문턱 -> JSON 으로 쓸 수 있는 dict."""
    scaler = model.parts["cl"].trend_[0]
    out = {"features": FEATURES, "limits": limits, "mean": scaler.mean_.tolist(), "std": scaler.scale_.tolist(),
           "x": model.parts["cl"].gp_.X_train_.tolist(), "parts": {}}
    for target, part in model.parts.items():
        ridge = part.trend_[1]
        out["parts"][target] = {"coef": ridge.coef_.tolist(), "intercept": float(ridge.intercept_), "scale": float(part.scale_),
                                **part.params(), "weights": part.gp_.alpha_.tolist()}
    return out


class Fitted:
    """저장한 M2. 1차 추세에 Matern 5/2 커널의 가중합을 더한다. 표준편차는 내지 않는다."""

    def __init__(self, data):
        self.data = data
        self.x = np.array(data["x"])

    def _part(self, z, part):
        gap = (z[:, None, :] - self.x[None, :, :]) / np.array(part["lengths"])
        d = np.sqrt(5 * (gap**2).sum(axis=2))
        kernel = part["amplitude"] * (1 + d + d**2 / 3) * np.exp(-d)
        return z @ np.array(part["coef"]) + part["intercept"] + part["scale"] * (kernel @ np.array(part["weights"]))

    def predict(self, table):
        """cl, cd 예측 표. 숫자가 아닌 입력은 빈 값으로 둔다."""
        z = (table[FEATURES].to_numpy(float) - self.data["mean"]) / self.data["std"]
        ok = np.isfinite(z).all(axis=1)
        out = np.full((len(z), 2), np.nan)
        for start in range(0, len(z), 500):  # 한꺼번에 계산하면 긴 후보 파일에서 메모리가 모자란다
            rows = np.flatnonzero(ok[start:start + 500]) + start
            out[rows, 0] = self._part(z[rows], self.data["parts"]["cl"])
            out[rows, 1] = np.exp(self._part(z[rows], self.data["parts"]["ln_cd"]))
        return pd.DataFrame(out, columns=["cl", "cd"], index=table.index)


def load():
    data = json.loads(PATH.read_text(encoding="utf-8"))
    return Fitted(data), data["limits"]
