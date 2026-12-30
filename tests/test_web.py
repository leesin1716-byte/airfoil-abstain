# 화면의 JS 계산이 Python 과 같은지, 화면 자료가 결과 파일과 같은지, 저장한 모델이 계수표와 맞는지 확인하는 시험
import hashlib
import json
import re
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


SENTENCE = {
    "alpha": "받음각 {value}도가 학습 범위 {range}도 밖이다.", "ln_re": "Re {value}백만이 학습 범위 {range}백만 밖이다.",
    "t": "두께 {value}%가 학습 범위 {range}% 밖이다.", "camber": "최대 캠버 {value}%가 학습 범위 {range}% 밖이다.",
    "camber_x": "최대 캠버 위치 {value}%가 학습 범위 {range}% 밖이다.",
}


def sentence(got, cd, limit):
    """화면이 표로 보여 주는 보류 사유(이름, 값, 범위)를 rule.py 의 문장으로 되돌린다."""
    text = [SENTENCE[o["name"]].format(**o) for o in got["out"]]
    if got["heavy"]:
        digits = 4 if f"{got['j']:.2f}" == f"{limit:.2f}" else 2
        text.append(f"앞전 하중 J({got['j']:.{digits}f})가 문턱({limit:.{digits}f})보다 크다. 두께에 비해 받음각이 이상 받음각에서 멀다.")
    if got["low"]:
        text.append(f"예측 항력({cd:.5f})이 물리 하한({got['floor']:.5f}) 이상이 아니다.")
    return " ".join(text)


def test_js_matches_python():
    c = conditions()
    code = ('const A=require("./model.js"),D=require("./data.js");const c=JSON.parse(require("fs").readFileSync(0,"utf8"));'
            'console.log(JSON.stringify(c.map(r=>{const g=A.judge(D.model,...r);return {...g,...A.arrows(g.cl,g.cd,100)}})))')
    raw = node(code, json.dumps(c.values.tolist()))
    js = pd.DataFrame(raw)
    names = [f"{m}{p if m else 0}{t:02d}" for m, p, t in zip(c["m"], c["p"], c["t"])]
    py = cli.judge_rows(pd.DataFrame({"naca": names, "alpha": c["alpha"], "re": c["re"]}))
    x = pd.DataFrame([shape.features((m, p if m else 0, t), a, r) for m, p, t, a, r in c.itertuples(index=False)])
    model, limits = cli.prepare()
    pred = model.predict(x)
    for col in ("cl", "cd"):
        assert np.abs(js[col] / pred[col] - 1).max() < 1e-6
    np.testing.assert_allclose(js["j"], py["J"], rtol=1e-9, atol=1e-12)
    assert (js["stop"] == (py["판정"] == "예측 보류")).all() and 50 < js["stop"].sum() < 150
    want = rule.decide(x, pred["cd"], limits)["reason"]
    assert [sentence(g, g["cd"], limits["j"]) for g in raw] == want.tolist()
    np.testing.assert_allclose(js["lift"], 100 * js["cl"])  # 화살표 길이는 계수에 비례하고, 항력만 이름표에 적은 20배로 늘린다
    np.testing.assert_allclose(js["drag"], 20 * 100 * js["cd"])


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
    facts = page["facts"]
    assert facts["ledger"] == judge.ledger(df["stop"], judge.failed(df))
    first, post = (json.loads((ROOT / "results" / p / "report.json").read_text(encoding="utf-8"))["main"]["rows"] for p in ("", "posthoc_두_시작점"))
    assert [facts[k] for k in ("answer_all", "answered", "fresh", "first")] == [
        post["all"]["answer_all"], post["all"]["answered"], post["outside_dev"]["answer_all"], first["all"]["answered"]]


def test_page_reasons_match_rule(page):
    """1,000건의 판정과 보류 사유를 화면의 계산으로 다시 만들면 rule.py 가 묶음마다 낸 것과 같다."""
    code = ('const A=require("./model.js"),{columns,limits,rows}=require("./data.js").cases;console.log(JSON.stringify(rows.map(r=>{'
            'const c=Object.fromEntries(columns.map((n,i)=>[n,r[i]]));'
            'return A.decide({...limits[c.fold],j:c.j_limit},{...c,ln_re:Math.log(c.re)},c.cd_pred,c.j)})))')
    js, table = node(code), splits.load_table()
    df = pd.read_csv(ROOT / "results" / "posthoc_두_시작점" / "predictions.csv").query("layer == 'main'").reset_index(drop=True)
    for fold, part in df.groupby("fold"):
        limits = rule.fit_limits(table[~table["name"].isin(part["name"])])
        assert page["cases"]["limits"][fold] == limits
        want = rule.decide(part, part["cd_pred"], limits)
        assert [js[i]["stop"] for i in part.index] == want["stop"].tolist() == part["stop"].tolist()
        assert [sentence(js[i], df.loc[i, "cd_pred"], limits["j"]) for i in part.index] == want["reason"].tolist()


def test_page_text():
    text = "".join((WEB / f).read_text(encoding="utf-8") for f in ("index.html", "app.js", "style.css"))
    first = re.search(r"<body>(.*?)1,000건 시험 결과", (WEB / "index.html").read_text(encoding="utf-8"), re.S)[1]
    assert re.sub(r"<[^>]+>", " ", first).count("다.") == 1  # 첫 화면의 문장은 제목 아래 하나뿐이다
    sizes = [float(v) * (1 if unit == "px" else 16) for v, unit in re.findall(r"font(?:-size)?: ([\d.]+)(px|rem)", text)]
    assert len(sizes) > 10 and min(sizes) >= 14
    for word in ("최초", "보장", "실속 감지", "봉인", "보다 정확", "반사 캠버"):
        assert word not in text
    assert "재실험 결과" in text and "ODbL" in text
    for tag in ('<script src="http', '<link rel="stylesheet" href="http', "@import"):
        assert tag not in text
