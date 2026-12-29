# 계수표와 공식 분할을 읽고, 교차검증·범위 밖 분할을 만들고, 시험 몫의 정답을 가리는 모듈
import json

import numpy as np
import pandas as pd

from abstain import FROZEN, ROOT, shape

TABLE_PATH = ROOT / "data" / "coefficients.csv"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
INPUTS = ["name", *shape.FEATURES, "nf_cl", "nf_cd", "nf_conf"]  # 예측할 때 볼 수 있는 열


def load_table(path=TABLE_PATH):
    """계수표에 이름에서 계산한 특징을 붙여 이름 순으로 돌려준다."""
    raw = pd.read_csv(path)
    if raw["name"].duplicated().any():
        raise ValueError("계수표에 같은 이름이 두 번 있다")
    f = shape.feature_table(raw["name"])
    if not (np.allclose(raw["alpha"], f["alpha"]) and np.allclose(np.log(raw["re"]), f["ln_re"])):
        raise ValueError("계수표의 받음각이나 Re 가 이름과 다르다")
    table = pd.concat([raw.drop(columns="alpha"), f], axis=1)
    if not np.isfinite(table[[*INPUTS[1:], "cl", "cd"]]).all(axis=None) or (table[["cd", "nf_cd"]] <= 0).any(axis=None):
        raise ValueError("계수표에 빈 값이나 0 이하인 항력이 있다")
    return table.sort_values("name", ignore_index=True)


def load_manifest(path=MANIFEST_PATH):
    return json.loads(path.read_text(encoding="utf-8"))


def pick(table, names):
    """이름에 든 행만 표의 순서대로 고른다."""
    part = table[table["name"].isin(set(names))]
    if len(part) != len(names):
        raise ValueError("계수표에 없는 이름이 있다")
    return part


def blind(table):
    """정답과 정답 쪽 정보를 모두 뺀 표. 모델, 신호, 규칙에는 이것만 넘긴다."""
    return table[INPUTS]


def is_target(table):
    """선행이 실패를 보고한 조건. 얇고 음의 받음각인 13건."""
    case = FROZEN["target_cases"]
    return (table["t"] < case["t_below"]) & (table["alpha"] < case["alpha_below"])


def dev_names(manifest):
    """세 공식 학습 묶음에 모두 든 건. 어느 공식 시험과도 겹치지 않는다."""
    return sorted(set(manifest["full_train"]) & set(manifest["reynolds_train"]) & set(manifest["aoa_train"]))


def kfold(names, seed, folds=FROZEN["cv"]["folds"]):
    """이름 순으로 세운 뒤 시드로 섞어 나눈 (학습 이름, 시험 이름) 목록."""
    shuffled = np.random.default_rng(seed).permutation(sorted(names)).tolist()
    tests = [shuffled[k::folds] for k in range(folds)]
    return [(sorted(set(names) - set(test)), sorted(test)) for test in tests]


def shifts(manifest):
    """범위 밖 네 방향의 (이름, 학습 이름, 시험 이름)."""
    out = []
    for task, column in (("reynolds", "ln_re"), ("aoa", "alpha")):
        train, test = manifest[f"{task}_train"], manifest[f"{task}_test"]
        middle = shape.feature_table(train)[column].median()
        low = (shape.feature_table(test)[column] < middle).to_numpy()
        short = "re" if task == "reynolds" else "aoa"
        out += [(f"{short}_low", train, np.array(test)[low].tolist()), (f"{short}_high", train, np.array(test)[~low].tolist())]
    return out
