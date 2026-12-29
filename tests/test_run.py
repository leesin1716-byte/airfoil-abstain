# 정답 누출, 네 층 실행, 장부 합, 커밋 확인, 주 모델 고르기를 가짜 자료로 확인하는 시험
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from conftest import load_script

from abstain import FROZEN, judge, splits

run = load_script("04_run.py")
develop = load_script("03_develop.py")
ANSWERS = ["cl", "cd", "cl_int", "cd_int", "cd_ptp2000", "u_max", "cp_min"]


@pytest.fixture(scope="module", params=["M1", "M2"])
def case(request, table):
    train, test = splits.kfold(table["name"].tolist(), 0)[0]
    train, test = splits.pick(table, train), splits.pick(table, test)
    return request.param, train, test, run.predict_split(train, test, request.param)


def test_answers_of_test_rows_are_never_used(case):
    main, train, test, before = case
    noisy = test.copy()
    noisy[ANSWERS] = np.random.default_rng(9).uniform(0.01, 9, (len(test), len(ANSWERS)))
    pd.testing.assert_frame_equal(run.predict_split(train, noisy, main), before, check_exact=True)


def test_test_inputs_do_not_change_normalisation_or_limits(case):
    main, train, test, before = case
    moved = test.copy()
    moved.loc[moved.index[1:], ["alpha", "ln_re", "t", "nf_cl"]] *= 1.3
    after = run.predict_split(train, moved, main)
    pd.testing.assert_series_equal(after.iloc[0], before.iloc[0], check_exact=False, rtol=1e-9)
    for column in ("j_limit", "alpha_q", "width_cl", "width_ln_cd"):
        assert after[column].nunique() == 1 and after[column].iloc[0] == before[column].iloc[0]


@pytest.fixture(scope="module")
def results(table, manifest, tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    run.run(table, manifest, "M1", None, out, out / "cache", workers=1)
    return out


def test_every_layer_is_present(results, table, manifest):
    df = run.read_predictions(results / "predictions.csv")
    assert df.groupby("layer").size().to_dict() == {
        "main": 160, "repeat": 640, "full": len(manifest["full_test"]),
        **{d: len(test) for d, _, test in splits.shifts(manifest)},
    }
    for _, part in df[df["layer"].isin(["main", "repeat"])].groupby("seed"):
        assert sorted(part["name"]) == sorted(table["name"])


def test_report_ledger_and_verdicts(results):
    r = json.loads((results / "report.json").read_text(encoding="utf-8"))
    assert list(r["main"]["rows"]) == ["all", "without_target", "outside_dev", "without_doubtful"]
    for row in r["main"]["rows"].values():
        assert sum(row["ledger"].values()) == row["n"]
    assert r["main"]["rows"]["all"]["n"] == 160
    oracle = r["main"]["signals"]["all"]["oracle"]["saved"]
    assert all(v["saved"] <= oracle for v in r["main"]["signals"]["all"].values())
    assert set(r["shifts"]) == {"re_low", "re_high", "aoa_low", "aoa_high"}
    for side in r["shifts"].values():
        assert side["box_on"]["all"]["answered"]["n"] == 0  # 상자를 켜면 범위 밖은 모두 멈춘다
        assert side["box_on"]["all"]["answered"]["verdict"] == "자료 부족"
    assert set(r["verdicts"]) == {"1", "2", "3", "4", "5"}
    assert len(r["repeats"]) == 4


def test_report_is_reproducible_from_table(results, table, manifest, tmp_path):
    run.run(table.sample(frac=1, random_state=3), manifest, "M1", None, tmp_path, tmp_path / "cache", workers=1)
    a, b = (run.read_predictions(p / "predictions.csv") for p in (results, tmp_path))
    pd.testing.assert_frame_equal(a, b, rtol=1e-7)


def test_finished_splits_are_reused(results, table, manifest, tmp_path, monkeypatch):
    monkeypatch.setattr(run, "predict_split", lambda *a: pytest.fail("끝난 몫을 다시 계산했다"))
    run.run(table, manifest, "M1", None, tmp_path, results / "cache", workers=1)
    assert (tmp_path / "report.json").read_bytes() == (results / "report.json").read_bytes()


def test_uncommitted_changes_stop_the_run(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    (tmp_path / "a.txt").write_text("1")
    with pytest.raises(SystemExit):
        run.clean_commit(tmp_path)
    git("add", "a.txt")
    git("commit", "-m", "x")
    assert len(run.clean_commit(tmp_path)) == 40
    (tmp_path / "a.txt").write_text("2")
    with pytest.raises(SystemExit):
        run.clean_commit(tmp_path)


def test_severity_orders_failures_first(results):
    df = run.read_predictions(results / "predictions.csv")
    assert ((judge.severity(df) > 1) == judge.failed(df)).all()


def test_develop_picks_m2_only_with_ten_percent_gain(table):
    assert develop.choose(1.0, 0.90) == "M2"
    assert develop.choose(1.0, 0.901) == "M1"
    assert develop.choose(1.0, 1.5) == "M1"
    got = develop.develop(table[:60])
    assert got["main_model"] == develop.choose(got["develop"]["M1"], got["develop"]["M2"])
    assert set(got["m2_init"]) == {"cl", "ln_cd"}
    assert set(got) <= set(FROZEN)
