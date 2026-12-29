# 실패 기준, 장부, 한계, 판정표가 설계 5절 값과 맞는지 확인하는 시험
import numpy as np
import pandas as pd
import pytest

from abstain import judge


@pytest.mark.parametrize("n, keep, broken", [(60, 0, 7), (100, 1, 10), (160, 3, 14), (200, 4, 16), (800, 29, 51), (1000, 38, 63)])
def test_verdict_boundaries(n, keep, broken):
    assert judge.verdict(keep, n) == "지킴"
    assert judge.verdict(keep + 1, n) == "보류"
    assert judge.verdict(broken - 1, n) == "보류"
    assert judge.verdict(broken, n) == "깨짐"


def test_too_few_answers():
    assert judge.verdict(0, 59) == "지킴"
    assert judge.verdict(0, 58) == judge.verdict(4, 4) == judge.verdict(0, 0) == "자료 부족"
    assert judge.bounds(0, 0) == (0.0, 1.0)


def rows(cd_pred, cl_pred, cd=0.01, cl=0.5):
    n = len(cd_pred)
    return pd.DataFrame({"cd_pred": cd_pred, "cl_pred": cl_pred, "cd": [cd] * n, "cl": [cl] * n})


def test_failure_criteria():
    df = rows([0.01, 0.01051, 0.01049, 0.00949, 0.01, 0.01], [0.5, 0.5, 0.5, 0.5, 0.5301, 0.4701])
    assert judge.failed(df, "main").tolist() == [False, True, False, True, True, False]
    assert judge.failed(df, "strict").tolist() == [False, True, True, True, True, True]
    assert judge.failed(df, "loose").tolist() == [False] * 6
    assert ((judge.severity(df) > 1) == judge.failed(df, "main")).all()


def test_ledger_and_breakeven():
    rng = np.random.default_rng(0)
    stop, fail = rng.random(1000) < 0.2, rng.random(1000) < 0.1
    book = judge.ledger(stop, fail)
    assert book["answered_ok"] + book["missed"] + book["saved"] + book["wasted"] == 1000
    assert book["missed"] == (~stop & fail).sum() and book["saved"] == (stop & fail).sum()
    assert judge.breakeven(book) == pytest.approx(stop.sum() / (stop & fail).sum())
    assert judge.breakeven(judge.ledger(stop, stop & False)) == "이득 없음"


def test_better_than_random():
    fail = np.arange(100) < 10
    assert judge.random_p(np.arange(100) < 20, fail) < 1e-6
    assert judge.random_p(np.arange(100) >= 80, fail) == 1
    # 손계산. 10건 중 실패 1건, 5건 멈춤이면 우연히 잡을 확률은 1/2
    assert judge.random_p(np.arange(10) < 5, np.arange(10) < 1) == pytest.approx(0.5)


def test_top_fraction_is_per_fold_with_name_ties():
    df = pd.DataFrame({"name": list("dcbaDCBA"), "fold": [0] * 4 + [1] * 4, "s": [1, 1, 1, 0, 5, 6, 7, 8]})
    assert df["name"][judge.top_fraction(df, "s", 0.5)].tolist() == ["c", "b", "B", "A"]


def paired(only_j, only_alpha, both, neither=300):
    parts = [(1, 0, only_j), (0, 1, only_alpha), (1, 1, both), (0, 0, neither)]
    j, a = (np.concatenate([np.full(n, p[i], bool) for p in parts for n in [p[2]]]) for i in (0, 1))
    return j, a, np.arange(len(j)) < only_j + only_alpha + both


def test_mcnemar_needs_20_failures_and_both_groups():
    for only_j, want in ((19, "검정하지 않음"), (20, "J가 낫다")):
        j, a, fail = paired(only_j, 0, 0)
        assert judge.j_against_alpha(j, a, fail, np.zeros_like(fail))["verdict"] == want
    j, a, fail = paired(12, 1, 10)
    target = np.arange(len(fail)) < 9  # 13건을 빼면 J 만의 이득이 거의 사라지는 경우
    got = judge.j_against_alpha(j, a, fail, target)
    assert got["all"]["p"] < 0.05 < got["without_target"]["p"]
    assert got["verdict"] == "차이를 확인하지 못했다"
    assert got["all"]["p"] == pytest.approx(2 * 14 / 2**13)  # 13쌍 중 12대 1, 양측
    j, a, fail = paired(0, 20, 0)
    assert judge.j_against_alpha(j, a, fail, np.zeros_like(fail))["verdict"] == "받음각 규칙이 낫다"
    j, a, fail = paired(0, 0, 25)
    assert judge.j_against_alpha(j, a, fail, np.zeros_like(fail))["all"]["p"] == 1


def test_doubtful(raw):
    df = raw[:5].copy()
    df["u_max"], df["cd_ptp2000"] = 100.0, 0.0
    df.loc[1, "u_max"] = 347
    df.loc[2, "cd_int"] = df.loc[2, "cd"] * 1.002
    df.loc[3, "cl_int"] = df.loc[3, "cl"] + 2e-4
    df.loc[4, "cd_ptp2000"] = 0.02
    assert judge.doubtful(df).tolist() == [False, True, True, True, True]
