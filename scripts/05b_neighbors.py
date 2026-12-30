# 앞전이 박리한 2건을 학습에서 뺐을 때 다른 건의 항력 오차가 사라지는지 보는 사후 탐색 스크립트
"""주 시험(시드 0)의 다섯 겹을 세 가지로 다시 맞춘다. 규칙, 기준, 모델은 바꾸지 않고 판정에도 쓰지 않는다.

  asis     학습 몫 그대로. 저장된 사후 결과와 같아야 한다
  without  학습 몫에 든 박리 건을 모두 뺌
  control  대신 박리 건마다 특징이 가장 비슷한 다른 1건을 뺌. 「아무거나 빼도 달라지는가」를 가른다

  python -X utf8 scripts/05b_neighbors.py      results/탐색_박리한2건/ 에 쓴다
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from abstain import FROZEN, ROOT, judge, models, splits
from abstain.shape import FEATURES

SEPARATED = ["airFoil2D_SST_50.077_-4.416_2.834_4.029_1.0_5.156", "airFoil2D_SST_37.191_-4.384_1.742_3.249_0.0_5.697"]
POSTHOC = ROOT / "results" / "posthoc_두_시작점" / "predictions.csv"
OUT = ROOT / "results" / "탐색_박리한2건"


def one_fold(k):
    table = splits.load_table()
    train_names, test_names = splits.kfold(table["name"].tolist(), 0)[k]
    train, test = splits.pick(table, train_names), splits.pick(table, test_names)
    inside = [n for n in SEPARATED if n in train_names]

    # 특징을 표준화한 거리. 비교 신호의 「거리」와 같은 잣대다
    scaler = StandardScaler().fit(train[FEATURES].to_numpy())
    z, z_test = (scaler.transform(t[FEATURES].to_numpy()) for t in (train, test))
    names = train["name"].to_numpy()
    gap, twins = [], []
    for n in inside:
        d = np.linalg.norm(z - z[names == n], axis=1)
        d[np.isin(names, SEPARATED + twins)] = np.inf
        twins.append(names[d.argmin()])
        gap.append(np.linalg.norm(z_test - z[names == n], axis=1))

    out = test[["name", "cl", "cd"]].assign(fold=k, gap=np.min(gap, axis=0))
    info = {"fold": k, "separated_in_train": inside, "separated_in_test": [n for n in SEPARATED if n in test_names], "control": twins}
    for kind, drop in (("asis", []), ("without", inside), ("control", twins)):
        model = models.Model("M2", FROZEN["m2_init"]).fit(train[~train["name"].isin(drop)])
        p = model.predict(splits.blind(test))
        out[f"cl_{kind}"], out[f"cd_{kind}"] = p["cl"], p["cd"]
        info[f"gp_ln_cd_{kind}"] = model.gp_init()["ln_cd"]
    return out, info


def summarize(df, kind):
    """박리한 2건을 뺀 998건의 성적. near 는 두 건에 가까운 50건이다."""
    rest = df[~df["name"].isin(SEPARATED)]
    d = rest.assign(cl_pred=rest[f"cl_{kind}"], cd_pred=rest[f"cd_{kind}"])
    err, near = judge.errors(d)[0], d["gap"].rank(method="first") <= 50
    return {"failures": int(judge.failed(d).sum()), "failures_near": int(judge.failed(d)[near].sum()),
            "over_10pct_high": int((d["cd_pred"] / d["cd"] > 1.1).sum()), "over_10pct_low": int((d["cd_pred"] / d["cd"] < 0.9).sum()),
            "cd_rel_median": float(err.median()), "cd_rel_p95": float(err.quantile(0.95)), "cd_rel_max": float(err.max())}


if __name__ == "__main__":
    with ProcessPoolExecutor(3) as pool:
        parts, folds = zip(*pool.map(one_fold, range(5)))
    df = pd.concat(parts).sort_values("name", ignore_index=True)
    saved = pd.read_csv(POSTHOC).query("layer == 'main'").sort_values("name", ignore_index=True)
    assert (df["name"] == saved["name"]).all() and np.allclose(df["cd_asis"], saved["cd_pred"], rtol=1e-6), "저장된 사후 결과가 재현되지 않는다"
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / "predictions.csv", index=False, float_format="%.10g", lineterminator="\n")
    out = {"설명": "사후 탐색. 판정에 쓰지 않는다", "folds": folds, "rest_998": {k: summarize(df, k) for k in ("asis", "without", "control")}}
    (OUT / "report.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out["rest_998"], ensure_ascii=False, indent=1))
