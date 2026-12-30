# 저장된 두 결과(첫 결과와 사후 결과)를 predictions.csv 와 coefficients.csv 에서 다시 계산해 견주는 시험
import hashlib
import json

import numpy as np
import pandas as pd
import pytest
from conftest import load_script
from scipy.stats import binom

from abstain import FROZEN, FROZEN_PATH, ROOT, models, splits

run = load_script("04_run.py")
FIRST, POSTHOC = ROOT / "results", ROOT / "results" / "posthoc_두_시작점"


@pytest.fixture(scope="module", params=[FIRST, POSTHOC], ids=["first", "posthoc"])
def saved(request):
    folder = request.param
    return folder, run.read_predictions(folder / "predictions.csv"), json.loads((folder / "report.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def data():
    return splits.load_table(), splits.load_manifest()


def same(a, b, where=""):
    """두 결과 묶음을 끝까지 내려가 견준다. 소수는 상대차 1e-9 안이다."""
    if isinstance(a, dict):
        assert list(a) == list(b), where
        for k in a:
            same(a[k], b[k], f"{where}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), where
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{where}/{i}")
    elif isinstance(a, float):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12), where
    else:
        assert a == b, where


def test_report_comes_from_predictions(saved, data):
    _, df, report = saved
    again = json.loads(json.dumps(run.make_report(df, splits.dev_names(data[1])), ensure_ascii=False))
    same(again, {k: v for k, v in report.items() if k != "symmetry"})


def count(df, stop="stop", cd=0.05, cl=0.03):
    """judge 를 쓰지 않고 센 장부. 설계 5-1 의 숫자를 그대로 적었다."""
    fail = ((df["cd_pred"] - df["cd"]).abs() > cd * df["cd"]) | ((df["cl_pred"] - df["cl"]).abs() > cl)
    return {"answered_ok": int((~df[stop] & ~fail).sum()), "missed": int((~df[stop] & fail).sum()),
            "saved": int((df[stop] & fail).sum()), "wasted": int((df[stop] & ~fail).sum())}


def verdict(k, n):
    """베타 분포 대신 이항분포로 다시 쓴 5-2 판정. 실패율이 5% 일 때 이보다 적거나 많을 확률을 본다."""
    if n < 59:
        return "자료 부족"
    return "지킴" if binom.cdf(k, n, 0.05) <= 0.05 else "깨짐" if binom.sf(k - 1, n, 0.05) < 0.05 else "보류"


def test_ledgers_and_verdicts_counted_again(saved, data):
    _, df, report = saved
    dev = set(data[0]["name"]) & set(data[1]["full_train"]) & set(data[1]["reynolds_train"]) & set(data[1]["aoa_train"])
    doubt = (df["cd_ptp2000"] > 0.01) | (df["u_max"] > 346) | ((df["cd_int"] - df["cd"]).abs() > 0.001 * df["cd"]) | ((df["cl_int"] - df["cl"]).abs() > 1e-4)
    keep = {"all": df["t"] > 0, "without_target": ~((df["t"] < 0.065) & (df["alpha"] < -3.5)), "outside_dev": ~df["name"].isin(dev), "without_doubtful": ~doubt}
    sections = [("main", report["main"]["rows"], "stop"), ("full", report["full"]["rows"], "stop")]
    sections += [(d, s[box], stop) for d, s in report["shifts"].items() for box, stop in (("box_off", "stop_no_box"), ("box_on", "stop"))]
    for layer, rows, stop in sections:
        assert list(rows) == list(keep)
        for k, row in rows.items():
            part = df[(df["layer"] == layer) & keep[k]]
            assert row["n"] == len(part)
            for got, limits in ((row, {}), (row["other_criteria"]["strict"], dict(cd=0.02, cl=0.01)), (row["other_criteria"]["loose"], dict(cd=0.1, cl=0.05))):
                book = count(part, stop, **limits)
                assert got["ledger"] == book, (layer, k)
                answered, failures = book["answered_ok"] + book["missed"], book["missed"] + book["saved"]
                assert (got["answered"]["n"], got["answered"]["failures"]) == (answered, book["missed"])
                assert got["answered"]["verdict"] == verdict(book["missed"], answered), (layer, k)
                assert got["answer_all"]["verdict"] == verdict(failures, len(part)), (layer, k)
    v, main = report["verdicts"], report["main"]["rows"]["all"]
    assert (v["1"], v["2"]) == (main["answer_all"]["verdict"], main["answered"]["verdict"])
    assert v["5"] == {d: s["box_off"]["all"]["answered"]["verdict"] for d, s in report["shifts"].items()}


@pytest.mark.parametrize("folder, book, verdicts", [
    (FIRST, (197, 587, 175, 41), ("깨짐", "깨짐", "깨짐", "깨짐", "지킴", "자료 부족")),
    (POSTHOC, (767, 17, 19, 197), ("지킴", "지킴", "깨짐", "보류", "지킴", "자료 부족")),
])
def test_published_numbers_are_kept(folder, book, verdicts):
    """본문에 옮겨 적은 장부와 판정. 결과 파일을 통째로 바꿔도 걸리게 숫자를 직접 적는다."""
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    assert tuple(report["main"]["rows"]["all"]["ledger"].values()) == book
    v = report["verdicts"]
    assert (v["1"], v["2"], *v["5"].values()) == verdicts
    assert (v["3"], v["4"]) == ("무작위보다 낫다", "차이를 확인하지 못했다")


def test_run_used_the_files_in_this_repository(saved):
    info = json.loads((saved[0] / "run.json").read_text(encoding="utf-8"))
    for key, path in (("frozen", FROZEN_PATH), ("coefficients", splits.TABLE_PATH), ("manifest", splits.MANIFEST_PATH)):
        assert info["sha256"][key] == hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest(), key
    assert info["versions"] == FROZEN["versions"]
    assert info["posthoc"] == (None if saved[0] == FIRST else "두_시작점")


def test_everything_but_m2_is_rebuilt_from_the_table(saved, data):
    """30개 분할에서 M0·M1·M3 예측, 문턱, 멈춤, 구간 끝을 계수표만으로 다시 만든다."""
    _, df, _ = saved
    table, manifest = data
    jobs = run.split_list(table, manifest)
    parts = dict(list(df.groupby(["layer", "seed", "fold"])))
    assert set(parts) == {j[:3] for j in jobs}
    for *key, train, test in jobs:
        got = parts[tuple(key)].set_index("name")
        learn, ask = splits.pick(table, train), splits.pick(table, test).set_index("name")
        assert sorted(got.index) == sorted(test)
        ask = ask.loc[got.index]
        for c in [*FROZEN["features"], "nf_cl", "nf_cd", "nf_conf", "cl", "cd", "cl_int", "cd_int", "cd_ptp2000", "u_max"]:
            assert np.allclose(got[c], ask[c], rtol=1e-9, atol=1e-12, equal_nan=True), (key, c)
        for kind in ("M0", "M1", "M3"):
            pred = models.Model(kind).fit(learn).predict(ask)
            assert np.allclose(got[f"cl_{kind}"], pred["cl"], rtol=1e-6, atol=1e-8) and np.allclose(got[f"cd_{kind}"], pred["cd"], rtol=1e-6), (key, kind)
        j_train, j = (np.radians((f["alpha"] - f["alpha_i"]).abs()) / f["t"] for f in (learn, ask))
        assert np.allclose(got["j_limit"], np.quantile(j_train, 0.8)) and np.allclose(got["alpha_q"], learn["alpha"].abs().quantile(0.8))
        names = ["alpha", "ln_re", "t", "camber"]
        out = ((ask[names] < learn[names].min()) | (ask[names] > learn[names].max())).any(axis=1)
        bent = learn.loc[learn["camber"] > 0, "camber_x"]
        out |= (ask["camber"] > 0) & ~ask["camber_x"].between(bent.min(), bent.max())
        off = (j > np.quantile(j_train, 0.8)) | (got["cd_pred"] < 2.656 / np.sqrt(np.exp(ask["ln_re"])))
        assert (got["stop_no_box"] == off).all() and (got["stop"] == (off | out)).all(), key
    assert (df["cl_pred"] == df["cl_M2"]).all() and (df["cd_pred"] == df["cd_M2"]).all()
    assert np.allclose(df["cl_high"] - df["cl_pred"], df["width_cl"]) and np.allclose(df["cl_pred"] - df["cl_low"], df["width_cl"])
    assert np.allclose(np.log(df["cd_high"] / df["cd_pred"]), df["width_ln_cd"]) and np.allclose(np.log(df["cd_pred"] / df["cd_low"]), df["width_ln_cd"])


def test_posthoc_m2_is_refitted_for_reynolds(data):
    """시간이 걸리는 M2 는 가장 작은 학습 몫(Re 504건) 하나만 다시 맞춘다. 첫 결과의 M2 는 고치기 전 코드라 여기서 다시 만들 수 없다."""
    table, manifest = data
    df = pd.read_csv(POSTHOC / "predictions.csv")
    got = df[df["layer"].isin(["re_low", "re_high"])].set_index("name")
    pred = models.Model("M2", FROZEN["m2_init"]).fit(splits.pick(table, manifest["reynolds_train"])).predict(table.set_index("name").loc[got.index])
    assert np.allclose(got["cl_M2"], pred["cl"], atol=1e-4) and np.allclose(got["cd_M2"], pred["cd"], rtol=1e-3)
