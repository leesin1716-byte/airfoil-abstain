# 공개 멈춤 규칙(범위, 앞전 하중, 물리 하한)과 이유 문장을 확인하는 시험
import numpy as np
import pandas as pd
import pytest

from abstain import rule, shape


@pytest.fixture(scope="module")
def limits(table):
    return rule.fit_limits(table)


def one(limits, alpha=4, re=4e6, digits=(2, 4, 12), cd=0.01, **kw):
    f = pd.DataFrame([shape.features(digits, alpha, re)])
    return rule.decide(f, [cd], limits, **kw).iloc[0]


def test_limits_come_from_training(table, limits):
    assert limits["alpha"] == [table["alpha"].min(), table["alpha"].max()]
    cambered = table[table["camber"] > 0]
    assert limits["camber_x"] == [cambered["camber_x"].min(), cambered["camber_x"].max()]
    j = shape.leading_edge_load(table)
    assert limits["j"] == pytest.approx(np.quantile(j, 0.8))


def test_ordinary_case_is_answered(limits):
    got = one(limits)
    assert not got["stop"] and got["reason"] == ""


def test_j_only_moves_answer_to_stop(limits):
    stops = [one(limits, alpha=a, digits=(0, 0, 8))["stop"] for a in np.linspace(0, 14, 57)]
    assert stops == sorted(stops) and stops[0] == False and stops[-1] == True  # noqa: E712
    f = pd.DataFrame([shape.features((0, 0, 10), 5, 4e6)])
    j = float(shape.leading_edge_load(f).iloc[0])
    assert not rule.decide(f, [0.01], {**limits, "j": j}).iloc[0]["stop"]  # 문턱과 같으면 답한다
    assert rule.decide(f, [0.01], {**limits, "j": j - 1e-9}).iloc[0]["leading_edge"]


@pytest.mark.parametrize("change", [
    {"alpha": np.nan}, {"alpha": np.inf}, {"alpha": -np.inf}, {"alpha": 40}, {"re": np.nan}, {"re": 1e5}, {"re": 1e8},
    {"digits": (2, 4, 0)}, {"digits": (2, 4, 30)}, {"digits": (9, 4, 12)}, {"digits": (2, 9.5, 12)},
])
def test_bad_or_far_inputs_stop_with_reason(limits, change):
    got = one(limits, **change)
    assert got["stop"] and got["out_of_range"] and got["reason"]


def test_symmetric_ignores_camber_position(limits):
    f = pd.DataFrame([shape.features((0, 0, 12), 3, 4e6)])
    got = rule.decide(f, [0.01], {**limits, "camber_x": [0.5, 0.6]}).iloc[0]
    assert not got["stop"]


def test_physical_floor(limits):
    floor = 2 * 1.328 / np.sqrt(4e6)
    assert not one(limits, cd=floor * 1.001)["below_floor"]
    for cd in (floor * 0.999, -1, np.nan):
        got = one(limits, cd=cd)
        assert got["stop"] and got["below_floor"] and "항력" in got["reason"]


def test_box_off(limits):
    assert not one(limits, re=1e8, cd=0.01, box=False)["stop"]
    assert one(limits, re=1e8, cd=0.01, box=False)["out_of_range"]  # 표시는 남는다
    assert one(limits, alpha=np.nan, box=False)["stop"]
    assert one(limits, digits=(2, 4, 0), box=False)["stop"]
    assert one(limits, alpha=14, digits=(0, 0, 6), box=False)["stop"]


def test_reasons_name_every_cause(limits):
    text = one(limits, alpha=40, re=1e8, cd=1e-5)["reason"]
    assert all(w in text for w in ("받음각", "Re", "앞전 하중", "항력"))
