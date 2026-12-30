# 대역 모델로 predict_split 의 열, 신호, 구간을 손계산과 견주고 실제 30개 분할에서 자기 행을 배우지 않는지 보는 시험
import numpy as np
import pandas as pd
import pytest
from conftest import load_script

from abstain import FROZEN, models, rule, splits

run = load_script("04_run.py")
SHIFT = {"M0": 0.4, "M1": 0.1, "M2": 0.0, "M3": 0.2}


@pytest.fixture
def stub(monkeypatch):
    """맞추는 대신 어떤 이름을 배우고 어떤 이름을 예측했는지 적는 대역. 예측은 NeuralFoil 값에 모델마다 다른 값을 더한 것이다."""
    log = []

    class Stub:
        def __init__(self, kind, init=None):
            self.kind, self.init = kind, init

        def fit(self, table):
            self.seen = table["name"].tolist()
            return self

        def predict(self, x):
            assert not {"cl", "cd", "u_max", "cd_ptp2000"} & set(x.columns), "정답이 예측에 넘어갔다"
            log.append((self.kind, self.init, self.seen, x["name"].tolist()))
            out = pd.DataFrame({"cl": x["nf_cl"] + SHIFT[self.kind], "cd": x["nf_cd"] * (1 + SHIFT[self.kind])})
            return out.assign(sd_cl=0.01 * x["t"], sd_ln_cd=0.001 * x["alpha"].abs()) if self.kind == "M2" else out

    monkeypatch.setattr(models, "Model", Stub)
    return log


@pytest.fixture
def halves(table):
    train, test = splits.kfold(table["name"].tolist(), 0)[0]
    return splits.pick(table, train), splits.pick(table, test)


def load(f):
    return np.radians((f["alpha"] - f["alpha_i"]).abs()) / f["t"]


@pytest.mark.parametrize("main", ["M1", "M2"])
def test_columns_by_hand(stub, halves, main):
    train, test = halves
    got = run.predict_split(train, test, main, "출발점")
    for kind, s in SHIFT.items():
        assert np.allclose(got[f"cl_{kind}"], test["nf_cl"] + s) and np.allclose(got[f"cd_{kind}"], test["nf_cd"] * (1 + s))
    assert (got["cl_pred"] == got[f"cl_{main}"]).all() and (got["cd_pred"] == got[f"cd_{main}"]).all()
    assert all(init == ("출발점" if kind == "M2" else None) for kind, init, *_ in stub)

    # 구간. 학습 몫 잔차 절댓값의 90% 지점
    w_cl = np.quantile((train["nf_cl"] + SHIFT[main] - train["cl"]).abs(), 0.9)
    w_cd = np.quantile(np.log(train["nf_cd"] * (1 + SHIFT[main]) / train["cd"]).abs(), 0.9)
    want = {"width_cl": w_cl, "width_ln_cd": w_cd, "cl_low": got["cl_pred"] - w_cl, "cl_high": got["cl_pred"] + w_cl,
            "cd_low": got["cd_pred"] / np.exp(w_cd), "cd_high": got["cd_pred"] * np.exp(w_cd),
            # 학습 몫에서 정한 문턱
            "j_limit": np.quantile(load(train), 0.8), "alpha_q": np.quantile(train["alpha"].abs(), 0.8),
            # 신호. 모두 클수록 먼저 멈춘다
            "s_alpha": test["alpha"].abs(), "s_j": load(test), "s_nf_conf": 1 - test["nf_conf"],
            "s_gp": np.maximum(0.001 * test["alpha"].abs() / 0.05, 0.01 * test["t"] / 0.03),
            "s_nf_gap": max(np.log(1.2 / (1 + SHIFT[main])) / 0.05, (0.2 - SHIFT[main]) / 0.03)}
    a, b = (part[FROZEN["features"]].to_numpy() for part in (train, test))
    apart = np.linalg.norm(((b - a.mean(0)) / a.std(0))[:, None] - (a - a.mean(0)) / a.std(0), axis=2)
    want["s_distance"] = np.sort(apart, axis=1)[:, :5].mean(axis=1)
    for column, value in want.items():
        assert np.allclose(got[column], value, rtol=1e-12, atol=1e-13), column


def test_stop_columns_by_hand(stub, halves):
    train, test = halves
    test = test.copy()
    test.loc[test.index[0], "ln_re"] = np.log(9e6)  # 상자만 벗어난 건
    test.loc[test.index[0], ["alpha", "alpha_i"]] = 1.0
    test.loc[test.index[1], "nf_cd"] = 1e-4  # 층류 하한보다 작은 예측
    got = run.predict_split(train, test, "M2")
    names = ["alpha", "ln_re", "t", "camber"]
    out = ((test[names] < train[names].min()) | (test[names] > train[names].max())).any(axis=1)
    bent = train.loc[train["camber"] > 0, "camber_x"]
    out |= (test["camber"] > 0) & ~test["camber_x"].between(bent.min(), bent.max())
    heavy = load(test) > np.quantile(load(train), 0.8)
    floor = got["cd_pred"] < 2 * 1.328 / np.sqrt(np.exp(test["ln_re"]))
    assert out.iloc[0] and not heavy.iloc[0] and floor.iloc[1] and heavy.any()
    assert (got["out_of_range"] == out).all() and (got["leading_edge"] == heavy).all() and (got["below_floor"] == floor).all()
    assert (got["stop"] == (out | heavy | floor)).all() and (got["stop_no_box"] == (heavy | floor)).all()


def test_limits_when_the_sign_or_a_symmetric_airfoil_matters(stub, halves):
    """받음각이 거의 음수인 학습 몫과, 캠버 위치가 모두 0.4 보다 뒤인 학습 몫. 실제 자료에서는 두 실수가 값에 드러나지 않는다."""
    train, test = halves
    train = train.assign(alpha=-train["alpha"].abs(), camber_x=np.where(train["camber"] > 0, 0.5, 0.4))
    got = run.predict_split(train, test, "M1")
    assert np.allclose(got["alpha_q"], np.quantile(-train["alpha"], 0.8))
    assert (train["camber"] == 0).any() and rule.fit_limits(train)["camber_x"] == [0.5, 0.5]


# 실제 분할 ------------------------------------------------------------------

@pytest.fixture(scope="module")
def real():
    table = splits.load_table()
    return table, run.split_list(table, splits.load_manifest())


def test_30_splits_do_not_overlap(real):
    table, jobs = real
    assert [j[:3] for j in jobs] == [
        *(("main", 0, k) for k in range(5)), *(("repeat", s, k) for s in (1, 2, 3, 4) for k in range(5)),
        ("full", 0, 0), ("re_low", 0, 0), ("re_high", 0, 0), ("aoa_low", 0, 0), ("aoa_high", 0, 0)]
    for *_, train, test in jobs:
        assert not set(train) & set(test) and len(set(train)) == len(train) and len(set(test)) == len(test)
    assert [(len(j[3]), len(j[4])) for j in jobs[25:]] == [(800, 200), (504, 254), (504, 242), (804, 111), (804, 85)]
    for s in range(5):  # 시드마다 1000건을 한 번씩 시험한다
        assert sorted(n for j in jobs[5 * s:5 * s + 5] for n in j[4]) == sorted(table["name"])
    # 이름만 다른 같은 익형·조건도 없어야 한다
    assert not table.duplicated(FROZEN["features"]).any()


def test_no_split_ever_learns_the_rows_it_predicts(real, stub):
    table, jobs = real
    for *_, train, test in jobs:
        stub.clear()
        run.predict_split(splits.pick(table, train), splits.pick(table, test), "M2")
        outer, inner = stub[:4], stub[4:]
        assert [kind for kind, *_ in outer] == ["M0", "M1", "M2", "M3"]
        assert all(sorted(seen) == sorted(train) and sorted(asked) == sorted(test) for _, _, seen, asked in outer)
        # 구간 폭을 정하는 안쪽 5겹. 바깥 시험 행도, 자기가 예측할 행도 배우지 않는다
        assert [kind for kind, *_ in inner] == ["M2"] * 5
        assert all(not set(seen) & set(asked) and sorted(seen + asked) == sorted(train) for _, _, seen, asked in inner)
        assert sorted(n for *_, asked in inner for n in asked) == sorted(train)
