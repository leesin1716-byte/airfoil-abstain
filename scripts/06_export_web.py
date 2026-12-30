# 1000건 전부로 주 모델을 맞춰 data/model.json 에, 화면이 읽는 모델과 교차검증 사례를 web/data.js 에 쓰는 스크립트
"""python -X utf8 scripts/06_export_web.py

위쪽 손잡이와 명령줄은 1000건을 모두 학습한 모델을 쓰고, 아래쪽 1000건은 재실험의 교차검증 예측을 그대로 옮긴다.
모델 학습에 2분쯤 걸리므로, 저장한 모델이 지금의 계수표와 고정 설정에서 나온 것이면 다시 학습하지 않는다.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from abstain import FROZEN, FROZEN_PATH, ROOT, fitted, judge, models, rule, shape, splits

FIRST = ROOT / "results"
POSTHOC = FIRST / "posthoc_두_시작점"
NOTICE = ("Contains information from AirfRANS, which is made available here under the Open Database License (ODbL). "
          "https://opendatacommons.org/licenses/odbl/1-0/")
COLUMNS = ["name", "alpha", "re", "t", "camber", "camber_x", "cl", "cd", "cl_pred", "cd_pred", "nf_cl", "nf_cd",
           "j", "j_limit", "stop", "fail", "fold"]


def digest(path):
    return hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def fit_model():
    source = {"frozen": digest(FROZEN_PATH), "coefficients": digest(splits.TABLE_PATH)}
    if fitted.PATH.exists() and (saved := json.loads(fitted.PATH.read_text(encoding="utf-8")))["sha256"] == source:
        return saved
    table = splits.load_table()
    model, limits = models.Model(FROZEN["main_model"], FROZEN["m2_init"]).fit(table), rule.fit_limits(table)
    data = {"notice": NOTICE, "sha256": source, **fitted.export(model, limits)}
    x = shape.feature_table(table["name"])
    gap = np.abs(fitted.Fitted(data).predict(x) / model.predict(x)[["cl", "cd"]] - 1).to_numpy().max()
    if gap > 1e-6:
        sys.exit(f"옮긴 모델이 원래 모델과 다르다. 상대차 {gap:.1e}")
    return data


def cases():
    """재실험의 교차검증 1000건. 열 이름과 줄 목록으로 줄여 쓰고, 묶음마다 다른 학습 범위를 함께 싣는다."""
    df = pd.read_csv(POSTHOC / "predictions.csv")
    df = df[df["layer"] == "main"].reset_index(drop=True)
    table, limits = splits.load_table(), []
    for _, part in df.groupby("fold"):
        limits.append(rule.fit_limits(table[~table["name"].isin(part["name"])]))
        assert (rule.decide(part, part["cd_pred"], limits[-1])["stop"] == part["stop"]).all()
    df = df.assign(name=df["name"].str.removeprefix("airFoil2D_SST_"), re=np.exp(df["ln_re"]), fail=judge.failed(df))
    for c in df[COLUMNS].select_dtypes("float"):
        df[c] = [float(f"{v:.7g}") for v in df[c]]
    return {"columns": COLUMNS, "limits": limits, "rows": df[COLUMNS].values.tolist()}


def facts():
    """화면의 두 표에 넣는 숫자. 모두 결과 파일에서 읽는다."""
    first, post = (json.loads((p / "report.json").read_text(encoding="utf-8"))["main"]["rows"] for p in (FIRST, POSTHOC))
    return {"ledger": post["all"]["ledger"], "answer_all": post["all"]["answer_all"], "answered": post["all"]["answered"],
            "fresh": post["outside_dev"]["answer_all"], "first": first["all"]["answered"]}


if __name__ == "__main__":
    model = fit_model()
    fitted.PATH.write_text(json.dumps(model, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    data = {"model": model, "cases": cases(), "facts": facts()}
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    (ROOT / "web" / "data.js").write_text(
        f"// scripts/06_export_web.py 가 만든 모델과 1000건 자료. 손으로 고치지 않는다\n// {NOTICE}\nvar DATA = {text};\n"
        'if (typeof module !== "undefined") module.exports = DATA;\n', encoding="utf-8", newline="\n")
    print("data/model.json, web/data.js 를 썼다")
