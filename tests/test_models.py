# M0~M3 와 90% 구간이 뜻대로 맞춰지는지 가짜 자료로 확인하는 시험
import numpy as np
import pytest

from abstain import models, splits


def error(kind, train, test):
    pred = models.Model(kind).fit(train).predict(splits.blind(test))
    return np.abs(np.log(pred["cd"]) - np.log(test["cd"])).mean(), np.abs(pred["cl"] - test["cl"]).mean()


def test_m0_is_training_mean(table):
    train, test = table[:120], table[120:]
    pred = models.Model("M0").fit(train).predict(splits.blind(test))
    assert np.allclose(pred["cl"], train["cl"].mean())
    assert np.allclose(np.log(pred["cd"]), np.log(train["cd"]).mean())


def test_all_models_beat_the_mean(table):
    train, test = table[:120], table[120:]
    floor = error("M0", train, test)
    for kind in ("M1", "M2", "M3"):
        assert all(e < 0.5 * f for e, f in zip(error(kind, train, test), floor)), kind


def test_m3_is_a_line_on_neuralfoil(table):
    model = models.Model("M3").fit(table)
    slope, cut = np.polyfit(np.log(table["nf_cd"]), np.log(table["cd"]), 1)
    pred = model.predict(splits.blind(table))
    assert np.allclose(np.log(pred["cd"]), cut + slope * np.log(table["nf_cd"]))


def test_m2_std_and_init(table):
    train = table[:80]
    model = models.Model("M2").fit(train)
    pred = model.predict(splits.blind(table))
    assert (pred["sd_cl"] > 0).all() and (pred["sd_ln_cd"] > 0).all()
    init = model.gp_init()
    assert set(init) == {"cl", "ln_cd"} and len(init["cl"]["lengths"]) == 7
    again = models.Model("M2", init).fit(train).predict(splits.blind(table))
    assert np.allclose(again["cl"], pred["cl"], atol=1e-3)


def test_m2_returns_to_trend_far_away():
    # 학습 범위에서 멀어지면 평균이 아니라 1차 추세를 따라간다
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, (80, 7))
    y = 5 + 2 * x[:, 1] + np.sin(8 * x[:, 1]) + rng.normal(0, 0.05, 80)
    model = models.TrendGP().fit(x, y)
    far = np.zeros((1, 7))
    far[0, 1] = 1e4
    assert model.predict(far)[0] == pytest.approx(model.trend_.predict(far)[0], abs=1e-3)
    assert abs(model.predict(far)[0]) > 1e4
    assert model.predict(far, return_std=True)[1][0] > 5 * model.predict(x, return_std=True)[1].mean()


def test_interval_quantile(table):
    q = models.interval_width("M1", table)
    pred = models.Model("M1").fit(table[:120]).predict(splits.blind(table[120:]))
    assert set(q) == {"cl", "ln_cd"} and all(v > 0 for v in q.values())
    covered = (np.abs(pred["cl"] - table["cl"][120:]) <= q["cl"]).mean()
    assert covered > 0.6


def test_nonfinite_rows_give_nan(table):
    model = models.Model("M1").fit(table)
    x = splits.blind(table[:3]).copy()
    x.loc[x.index[1], "alpha"] = np.nan
    pred = model.predict(x)
    assert pred["cd"].isna().tolist() == [False, True, False]


def test_m2_escapes_all_noise_fit():
    """매끈한 값에 튀는 건 둘이 섞이고 시작점이 잡음 하한에 붙어 있어도 전부 잡음으로 보는 맞춤에 머물지 않는다."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(150, 7))
    y = np.sin(x[:, 0]) + 0.3 * x[:, 1] ** 2
    y[[3, 40]] += 1.5
    start = {"amplitude": 1e4, "lengths": [13, 411, 13, 50, 2754, 81, 90], "noise": 1e-6}
    gp = models.TrendGP(start).fit(x, y).gp_
    all_noise = -0.5 * len(y) * (1 + np.log(2 * np.pi))
    assert gp.log_marginal_likelihood_value_ > all_noise + 50
