# 공개 멈춤 규칙. 범위 밖, 앞전 하중, 물리 하한 중 하나면 멈추고 이유를 문장으로 말하는 모듈
import numpy as np
import pandas as pd

from abstain import FROZEN
from abstain.shape import leading_edge_load

RULE = FROZEN["rule"]


def fit_limits(train):
    """학습 몫에서 정하는 범위와 J 문턱. 정답은 쓰지 않는다. 캠버 위치 범위는 캠버가 있는 건만 본다."""
    limits = {}
    for name in RULE["range_features"]:
        values = train.loc[train["camber"] > 0, name] if name == "camber_x" else train[name]
        limits[name] = [float(values.min()), float(values.max())]
    limits["j"] = float(np.quantile(leading_edge_load(train), RULE["j_quantile"]))
    return limits


def laminar_floor(ln_re):
    """층류 평판 양면 마찰계수. 예측 CD 가 이보다 작으면 물리적으로 믿을 수 없다."""
    return 2 * RULE["laminar_floor"] / np.sqrt(np.exp(ln_re))


def _describe(name, value, low, high):
    if name == "alpha":
        return f"받음각 {value:.2f}도가 학습 범위 {low:.2f}~{high:.2f}도 밖이다."
    if name == "ln_re":
        value, low, high = (np.exp(v) / 1e6 for v in (value, low, high))
        return f"Re {value:.3g}백만이 학습 범위 {low:.3g}~{high:.3g}백만 밖이다."
    word = {"t": "두께", "camber": "최대 캠버", "camber_x": "최대 캠버 위치"}[name]
    return f"{word} {100 * value:.2f}%가 학습 범위 {100 * low:.2f}~{100 * high:.2f}% 밖이다."


def decide(features, cd_pred, limits, box=True):
    """행마다 세 조건과 멈춤 여부, 이유. box=False 면 범위 밖을 표시만 하고 멈추지 않는다."""
    rows = []
    for f, cd in zip(features.to_dict("records"), np.asarray(cd_pred, float)):
        reasons = []
        names = [n for n in RULE["range_features"] if n != "camber_x" or f["camber"] > 0]
        invalid = not np.isfinite([f[n] for n in names]).all() or f["t"] <= 0
        if invalid:
            reasons.append("입력에 숫자가 아닌 값이나 0 이하인 두께가 있다.")
        far = [n for n in names if not limits[n][0] <= f[n] <= limits[n][1]]
        if not invalid:
            reasons += [_describe(n, f[n], *limits[n]) for n in far]
        j = np.nan if invalid else float(leading_edge_load(f))
        heavy = j > limits["j"]
        if heavy:
            reasons.append(f"앞전 하중 J {j:.2f}가 문턱 {limits['j']:.2f}보다 크다. 두께에 비해 받음각이 크다.")
        floor = laminar_floor(f["ln_re"])
        low = not cd >= floor
        if low and not invalid:
            reasons.append(f"예측 항력 {cd:.5f}가 물리 하한 {floor:.5f} 이상이 아니다.")
        outside = invalid or bool(far)
        rows.append({
            "out_of_range": outside, "leading_edge": heavy, "below_floor": low, "j": j,
            "stop": invalid or heavy or low or (box and outside), "reason": " ".join(reasons),
        })
    return pd.DataFrame(rows, index=features.index)
