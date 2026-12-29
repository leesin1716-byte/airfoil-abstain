# 공개 규칙과 견줄 멈춤 신호들. 값이 클수록 먼저 멈춘다. 정답은 쓰지 않는다
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from abstain import FROZEN
from abstain.shape import FEATURES, leading_edge_load

S = FROZEN["signals"]
NAMES = ["s_alpha", "s_j", "s_distance", "s_gp", "s_nf_gap", "s_nf_conf"]


def compute(train, test, main, m2, m3):
    """바깥 겹 하나의 신호표. main, m2, m3 는 test 에 대한 예측 표."""
    scaler = StandardScaler().fit(train[FEATURES].to_numpy())
    near = NearestNeighbors(n_neighbors=S["neighbors"]).fit(scaler.transform(train[FEATURES].to_numpy()))
    return pd.DataFrame({
        "s_alpha": test["alpha"].abs(),
        "s_j": leading_edge_load(test),
        "s_distance": near.kneighbors(scaler.transform(test[FEATURES].to_numpy()))[0].mean(axis=1),
        "s_gp": np.maximum(m2["sd_ln_cd"] / S["scale_ln_cd"], m2["sd_cl"] / S["scale_cl"]),
        "s_nf_gap": np.maximum(np.abs(np.log(main["cd"] / m3["cd"])) / S["scale_ln_cd"],
                               np.abs(main["cl"] - m3["cl"]) / S["scale_cl"]),
        "s_nf_conf": 1 - test["nf_conf"],
    }, index=test.index)
