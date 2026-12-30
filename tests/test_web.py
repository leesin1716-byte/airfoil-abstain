# 화면의 JS 계산이 Python 과 같은지, 화면 자료가 결과 파일과 같은지, 저장한 모델이 계수표와 맞는지 확인하는 시험
import hashlib
import json
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from abstain import FROZEN_PATH, ROOT, __main__ as cli, fitted, judge, models, rule, shape, splits

WEB = ROOT / "web"


def node(code, stdin=""):
    if not shutil.which("node"):
        pytest.skip("node 가 없다")
    run = subprocess.run(["node", "-e", code], cwd=WEB, input=stdin, capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)


@pytest.fixture(scope="module")
def page():
    return node('console.log(JSON.stringify(require("./data.js")))')


def conditions():
    """고정 조건 200개. 화면 슬라이더의 끝과 학습 범위 밖을 포함한다."""
    rng = np.random.default_rng(20261230)
    m, p, t = rng.integers(0, 10, 200), rng.integers(1, 10, 200), rng.integers(4, 25, 200)
    alpha, re = np.round(rng.uniform(-8, 18, 200), 1), np.round(rng.uniform(1, 8, 200), 1)
    m[:120], p[:120], t[:120] = m[:120] % 7, 2 + p[:120] % 5, 6 + t[:120] % 14  # 앞의 120개는 학습 범위 안쪽
    alpha[:120], re[:120] = np.round(rng.uniform(-4.9, 11, 120), 1), np.round(rng.uniform(2.1, 5.9, 120), 1)
    m[195:], p[195:], t[195:] = [0, 9, 0, 9, 2], [1, 9, 1, 1, 4], [4, 24, 24, 4, 12]
    alpha[195:], re[195:] = [-8, 18, 0, 18, 4], [1, 8, 4, 8, 4]
    return pd.DataFrame({"m": m, "p": p, "t": t, "alpha": alpha, "re": re * 1e6})


def test_js_matches_python():
    c = conditions()
    code = ('const A=require("./model.js"),D=require("./data.js");const c=JSON.parse(require("fs").readFileSync(0,"utf8"));'
            'console.log(JSON.stringify(c.map(r=>A.judge(D.model,...r))))')
    js = pd.DataFrame(node(code, json.dumps(c.values.tolist())))
    names = [f"{m}{p if m else 0}{t:02d}" for m, p, t in zip(c["m"], c["p"], c["t"])]
    py = cli.judge_rows(pd.DataFrame({"naca": names, "alpha": c["alpha"], "re": c["re"]}))
    x = pd.DataFrame([shape.features((m, p if m else 0, t), a, r) for m, p, t, a, r in c.itertuples(index=False)])
    pred = cli.prepare()[0].predict(x)
    for col in ("cl", "cd"):
        assert np.abs(js[col] / pred[col] - 1).max() < 1e-6
    np.testing.assert_allclose(js["j"], py["J"], rtol=1e-9, atol=1e-12)
    assert (js["stop"] == (py["판정"] == "멈춤")).all() and 50 < js["stop"].sum() < 150
    assert js["reason"].tolist() == py["이유"].tolist()


def test_fitted_matches_sklearn(table):
    """표로 옮긴 모델이 원래 sklearn 모델과 같은 값을 낸다."""
    model = models.Model("M2").fit(table)
    data = json.loads(json.dumps(fitted.export(model, rule.fit_limits(table))))
    x = table.assign(alpha=table["alpha"] + 0.7)
    got, want = fitted.Fitted(data).predict(x), model.predict(x)
    np.testing.assert_allclose(got, want[["cl", "cd"]], rtol=1e-6)
    x.loc[0, "alpha"] = np.nan
    assert fitted.Fitted(data).predict(x).loc[0].isna().all()


def test_saved_model_is_current(page):
    """저장한 모델이 지금의 계수표와 고정 설정에서 나온 것이고, 가중치가 1000건의 방정식을 푼다."""
    data = json.loads(fitted.PATH.read_text(encoding="utf-8"))
    assert page["model"] == data
    for key, path in (("frozen", FROZEN_PATH), ("coefficients", splits.TABLE_PATH)):
        assert data["sha256"][key] == hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
    table = splits.load_table()
    assert data["limits"] == rule.fit_limits(table)
    pred = fitted.Fitted(data).predict(table)
    for target, truth, got in (("cl", table["cl"], pred["cl"]), ("ln_cd", np.log(table["cd"]), np.log(pred["cd"]))):
        part = data["parts"][target]  # 학습점에서 정답과의 차이는 잡음 x 가중치여야 한다
        np.testing.assert_allclose(truth - got, part["scale"] * part["noise"] * np.array(part["weights"]), atol=1e-6)


def test_page_cases_match_results(page):
    df = pd.read_csv(ROOT / "results" / "posthoc_두_시작점" / "predictions.csv")
    df = df[df["layer"] == "main"].reset_index(drop=True)
    got = pd.DataFrame(page["cases"]["rows"], columns=page["cases"]["columns"])
    assert (got["name"] == df["name"].str.removeprefix("airFoil2D_SST_")).all()
    for c in ("alpha", "t", "cl", "cd", "cl_pred", "cd_pred", "nf_cl", "nf_cd", "j", "j_limit"):
        np.testing.assert_allclose(got[c], df[c], rtol=1e-6)
    assert (got["fail"] == judge.failed(df)).all() and (got["stop"] == df["stop"]).all()
    assert (got["reason"] != "").tolist() == df["stop"].tolist()
    book = judge.ledger(df["stop"], judge.failed(df))
    assert {k: page["facts"][k] for k in book} == book and page["facts"]["n"] == 1000


def test_page_text():
    text = "".join((WEB / f).read_text(encoding="utf-8") for f in ("index.html", "app.js", "style.css"))
    for word in ("최초", "보장", "실속 감지", "봉인", "보다 정확", "반사 캠버"):
        assert word not in text
    assert "사후" in text and "ODbL" in text
    for tag in ('<script src="http', '<link rel="stylesheet" href="http', "@import"):
        assert tag not in text
