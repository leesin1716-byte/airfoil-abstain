# 답을 손으로 정한 작은 표로 장부, 네 줄 묶음, 판정 1~5, 조용한 실패, 최대 오차, 신호 비교를 견주는 시험
import numpy as np
import pandas as pd
import pytest
from conftest import load_script

from abstain import judge

run = load_script("04_run.py")
SIGNALS = ["s_alpha", "s_j", "s_distance", "s_gp", "s_nf_gap", "s_nf_conf"]


def make(rows):
    """적지 않은 칸은 「정답을 맞혔고, 범위 안이고, 답한 건」으로 채운 표."""
    base = {
        "layer": "main", "seed": 0, "fold": 0, "alpha": 0.0, "alpha_q": 10.0, "t": 0.12, "ln_re": np.log(1e6),
        "cl": 0.0, "cd": 0.01, "cl_pred": 0.0, "cd_pred": 0.01, "cl_low": -0.1, "cl_high": 0.1, "cd_low": 0.009, "cd_high": 0.011,
        "out_of_range": False, "stop": False, "stop_no_box": False, "cd_ptp2000": 0.0, "u_max": 100.0,
        **{f"{c}_{m}": v for m in ("M0", "M1", "M2", "M3") for c, v in (("cl", 0.0), ("cd", 0.01))}, **dict.fromkeys(SIGNALS, 0.0),
    }
    df = pd.DataFrame([{**base, "name": f"n{i:04d}", **r} for i, r in enumerate(rows)])
    return df.assign(cl_int=df.get("cl_int", df["cl"]), cd_int=df.get("cd_int", df["cd"]))


# 이름, 겹, 나머지. 정답은 모두 CD 0.01, CL 0 이다
TEN = [
    dict(name="a"),
    dict(name="b", cd_pred=0.0106, alpha=1.0),                                                    # 놓침, 조용함
    dict(name="c", cl_pred=0.2, alpha=-4.0, t=0.05, stop=True, stop_no_box=True),                 # 막음, 조용함, 겨냥한 조건
    dict(name="d", out_of_range=True, stop=True),                                                 # 헛걸음. 상자를 끄면 답한다
    dict(name="e", cl_pred=-0.035, alpha=10.0),                                                   # 놓침, 받음각이 문턱과 같으므로 조용함
    dict(name="f", fold=1, cd_pred=0.015, alpha=12.0, stop=True, stop_no_box=True),               # 막음
    dict(name="g", fold=1, cd_pred=0.013, alpha=2.0, out_of_range=True, stop=True),               # 막음. 상자를 끄면 놓침
    dict(name="h", fold=1, cd_pred=0.0103),                                                       # 2% 기준에서만 틀림
    dict(name="i", fold=1, cd_pred=0.0088, alpha=-11.0),                                          # 놓침, 받음각이 커서 조용하지 않음
    dict(name="j", fold=1, u_max=400.0),                                                          # 의심 정답
]


@pytest.fixture
def ten():
    return make(TEN)


def book(ok, missed, saved, wasted):
    return {"answered_ok": ok, "missed": missed, "saved": saved, "wasted": wasted}


def test_summary_by_hand(ten):
    s = judge.summary(ten)
    assert (s["n"], s["answered_share"]) == (10, 0.6)
    assert (s["answer_all"]["n"], s["answer_all"]["failures"], s["answer_all"]["rate"]) == (10, 6, 0.6)
    assert (s["answered"]["n"], s["answered"]["failures"], s["answered"]["rate"]) == (6, 3, 0.5)
    assert s["ledger"] == book(3, 3, 3, 1)
    assert s["breakeven"] == pytest.approx(4 / 3)
    assert s["random_p"] == pytest.approx((20 * 4 + 15) / 210)  # 10건 중 실패 6, 멈춤 4 에서 3건 이상 잡을 확률
    assert s["beats_random"] is False
    # 멈춘 건의 더 큰 오차(c 의 CL 0.2, f 의 CD 50%)는 답한 건의 최댓값에 들어가지 않는다
    assert s["max_cd_rel_answered"] == pytest.approx(0.12)
    assert s["max_cl_abs_answered"] == pytest.approx(0.035)
    assert (s["quiet_failures"], s["quiet_failures_saved"]) == (3, 1)
    assert s["other_criteria"]["strict"]["ledger"] == book(2, 4, 3, 1)
    assert s["other_criteria"]["loose"]["ledger"] == book(5, 1, 3, 1)
    assert s["other_criteria"]["strict"]["answered"]["failures"] == 4
    assert s["other_criteria"]["loose"]["answer_all"]["failures"] == 4
    assert s["below_turbulent_flat_plate"] == 1  # Re 백만에서 0.91/6^2.58 = 0.00894. i 만 그보다 작다


def test_summary_without_box(ten):
    s = judge.summary(ten, "stop_no_box")
    assert s["ledger"] == book(4, 4, 2, 0)
    assert s["max_cd_rel_answered"] == pytest.approx(0.3)


def test_summary_edges(ten):
    assert judge.summary(ten[:0]) == {"n": 0}
    s = judge.summary(ten.assign(stop=True))
    assert s["answered"]["n"] == 0 and s["answered"]["rate"] is None and s["answered"]["verdict"] == "자료 부족"
    assert s["max_cd_rel_answered"] is None and s["max_cl_abs_answered"] is None


def test_thresholds_are_exclusive():
    df = make([dict(cl_pred=0.03), dict(cl_pred=np.nextafter(0.03, 1)), dict(u_max=346.0), dict(u_max=346.1),
               dict(cd_ptp2000=0.01), dict(cd_ptp2000=0.0101), dict(cd_int=0.010009), dict(cd_int=0.010011),
               dict(cl_int=1e-4), dict(cl_int=-1.1e-4), dict(cd_ptp2000=np.nan, u_max=np.nan)])
    assert judge.failed(df).tolist() == [False, True] + [False] * 9
    assert judge.doubtful(df).tolist() == [False] * 3 + [True, False] * 4


def test_four_rows_by_hand(ten):
    dev = ["a", "b"]
    got = {k: "".join(ten["name"][keep]) for k, keep in judge.groups(ten, dev).items()}
    assert got == {"all": "abcdefghij", "without_target": "abdefghij", "outside_dev": "cdefghij", "without_doubtful": "abcdefghi"}
    rows = judge.report(ten, dev)["rows"]
    assert {k: r["ledger"] for k, r in rows.items()} == {
        "all": book(3, 3, 3, 1), "without_target": book(3, 3, 2, 1),
        "outside_dev": book(2, 2, 3, 1), "without_doubtful": book(2, 3, 3, 1)}


def test_accuracy_and_interval_by_hand():
    df = make([dict(cl_low=-0.1, cl_high=0.0), dict(cl_low=0.01, cl_high=0.05), dict(cd_low=0.0101, cd_high=0.0141), dict(cl=0.2, cd=0.0115)])
    got = judge.coverage(df)
    assert got["cl_covered"] == 0.5 and got["cd_covered"] == 0.5
    assert got["cl_width"] == pytest.approx((0.1 + 0.04 + 0.2 + 0.2) / 4)
    assert got["cd_width"] == pytest.approx((0.002 * 3 + 0.004) / 4) and got["cd_width_rel"] == pytest.approx(0.25)
    # 모델마다 오차를 다르게 주면 이름표가 뒤바뀌거나 중앙값과 95% 지점이 섞일 때 걸린다
    df = make([{f"{c}_M{k}": v for k in range(4) for c, v in (("cl", (k + 1) * i / 100), ("cd", 0.01 * (1 - (k + 1) * i / 100)))}
               for i in range(5)])
    for k, a in enumerate(judge.summary(df)["accuracy"].values()):
        assert a == pytest.approx({"cd_rel_median": 0.02 * (k + 1), "cd_rel_p95": 0.038 * (k + 1),
                                   "cl_abs_median": 0.02 * (k + 1), "cl_abs_p95": 0.038 * (k + 1)})


# 겹마다 5건 중 1건을 멈춘다. 신호마다 가장 큰 값을 줄 건과 막은 실패 수
TOP = {"s_alpha": ("ah", 0), "s_j": ("ci", 2), "s_distance": ("bj", 1), "s_gp": ("ef", 2), "s_nf_gap": ("dg", 1), "s_nf_conf": ("aj", 0)}


@pytest.fixture
def signalled(ten):
    for name, (top, _) in TOP.items():
        ten[name] = np.where(ten["name"].isin(list(top)), 2.0, 1.0)
    return ten


def test_signal_rows_by_hand(signalled):
    out = judge.signal_rows(signalled, pd.Series(True, signalled.index))
    assert {k: v["saved"] for k, v in out.items() if k in TOP} == {k: saved for k, (_, saved) in TOP.items()}
    assert all(v["stopped"] == 2 and v["failures"] == 6 for v in out.values())
    assert out["oracle"]["saved"] == 2
    assert out["random"]["saved"] == pytest.approx(1.2)  # 2건 멈춤 x 실패율 0.6
    assert out["random"]["saved_95"] == [0, 2]
    # 정확 구간. 6건 중 0건이면 상한은 (1-p)^6 = 0.025 인 p 다
    assert out["s_alpha"]["saved_share_95"] == pytest.approx([0, 1 - 0.025 ** (1 / 6)])
    # 묶음은 이미 정한 멈춤에서 행만 뺀다. 다시 뽑지 않는다
    part = judge.signal_rows(signalled, signalled["name"] != "c")
    assert (part["s_j"]["stopped"], part["s_j"]["saved"], part["s_j"]["failures"]) == (1, 1, 5)


def test_curves_by_hand(signalled):
    out = judge.curves(signalled, [0, 0.2])
    assert out["fraction"] == [0, 0.2] and out["random"] == [0.6, 0.6]
    for name, (_, saved) in TOP.items():
        assert out[name] == pytest.approx([0.6, (6 - saved) / 8]), name
    assert out["oracle"] == pytest.approx([0.6, 4 / 8])


def layer(n, failures, stop=(), stop_no_box=(), j=(), alpha=(), target=(), **same):
    """앞에서부터 failures 건이 틀린 표. 나머지는 켤 행 번호다."""
    return make([dict(same, cd_pred=0.02 if i < failures else 0.01, stop=i in stop, stop_no_box=i in stop_no_box,
                      s_j=float(i in j), s_alpha=float(i in alpha),
                      **(dict(t=0.05, alpha=-4.0) if i in target else {})) for i in range(n)])


@pytest.mark.parametrize("j, alpha, target, want", [
    (range(20), range(80, 100), (), "J가 낫다"),
    (range(80, 100), range(20), (), "받음각 규칙이 낫다"),
    (range(20), range(80, 100), range(18), "차이를 확인하지 못했다"),
])
def test_verdict_4_uses_the_right_columns(j, alpha, target, want):
    got = judge.report(layer(100, 20, j=j, alpha=alpha, target=target), [])["j_against_alpha"]
    assert got["verdict"] == want


def whole(main):
    side = {"re_low": (100, 10), "re_high": (100, 1), "aoa_low": (100, 5), "aoa_high": (58, 0)}
    return pd.concat([
        main,
        *(layer(200, s, layer="repeat", seed=s) for s in (1, 2, 3, 4)),
        layer(200, 9, layer="full"),
        *(layer(n + 7, k, stop=range(n + 7), stop_no_box=range(n, n + 7), layer=d) for d, (n, k) in side.items()),
    ], ignore_index=True)


def test_make_report_verdicts():
    # 1000건 중 60건 실패(보류). 200건을 멈춰 40건을 막으면 800건 중 20건 실패(지킴)
    got = run.make_report(whole(layer(1000, 60, stop=range(20, 220), j=range(200), alpha=range(800, 1000))),
                          [f"n{i:04d}" for i in range(60)])  # 틀린 60건이 모두 개발 묶음이어도 판정은 전체로 한다
    assert got["verdicts"] == {
        "1": "보류", "2": "지킴", "3": "무작위보다 낫다", "4": "J가 낫다",
        "5": {"re_low": "깨짐", "re_high": "지킴", "aoa_low": "보류", "aoa_high": "자료 부족"}}
    assert got["main"]["rows"]["all"]["ledger"] == book(780, 20, 40, 160)
    assert {k: v["answer_all"]["failures"] for k, v in got["repeats"].items()} == {"1": 1, "2": 2, "3": 3, "4": 4}
    assert got["full"]["rows"]["all"]["answer_all"]["failures"] == 9
    assert got["curves"]["random"][0] == 0.06
    for d, k in (("re_low", 10), ("re_high", 1), ("aoa_low", 5), ("aoa_high", 0)):
        side = got["shifts"][d]
        assert side["box_off"]["all"]["answered"]["failures"] == k
        assert side["box_on"]["all"]["answered"]["n"] == 0 and side["box_on"]["all"]["ledger"]["saved"] == k


def test_make_report_when_stopping_is_useless(monkeypatch):
    monkeypatch.setattr(judge, "curves", lambda df: {})  # 느린 곡선은 위에서 이미 봤다
    # 멈춘 200건에 실패가 하나도 없으면 답한 800건 중 60건 실패(깨짐)이고 무작위보다 낫지 않다
    got = run.make_report(whole(layer(1000, 60, stop=range(800, 1000))), [])["verdicts"]
    assert (got["1"], got["2"], got["3"]) == ("보류", "깨짐", "무작위보다 낫다고 확인하지 못했다")


def test_make_report_passes_dev_names_everywhere(monkeypatch):
    monkeypatch.setattr(judge, "curves", lambda df: {})
    df = whole(layer(100, 5))
    got = run.make_report(df, ["n0000", "n0001"])
    assert got["main"]["rows"]["outside_dev"]["n"] == 98 and got["full"]["rows"]["outside_dev"]["n"] == 198
    assert got["shifts"]["re_low"]["box_off"]["outside_dev"]["n"] == 105


def test_symmetry_by_hand():
    class Tilted:
        def predict(self, x):
            return pd.DataFrame({"cl": 0.1 * x["alpha"] + 0.01, "cd": 0.01 + 0.001 * x["alpha"]})

    assert run.symmetry(Tilted()) == pytest.approx({"cl_zero": 0.01, "cl_odd": 0.02, "cd_even_rel": 0.014 / 0.006 - 1})
