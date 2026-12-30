# 명령줄 predict 와 screen 이 답함·멈춤과 이유를 제대로 내는지 확인하는 시험
import pandas as pd
import pytest

from abstain import __main__ as cli
from abstain import models, rule


@pytest.fixture(autouse=True)
def prepared(table, monkeypatch):
    fitted = models.Model("M1").fit(table), rule.fit_limits(table)
    monkeypatch.setattr(cli, "prepare", lambda: fitted)


def test_predict(capsys):
    cli.main(["predict", "--naca", "2412", "--alpha", "4", "--re", "4e6"])
    out = capsys.readouterr().out
    assert out.startswith("답함") and "CL" in out and "CD" in out
    cli.main(["predict", "--naca", "2412", "--alpha", "40", "--re", "4e6"])
    out = capsys.readouterr().out
    assert out.startswith("멈춤") and "받음각" in out and "CD " not in out


def test_screen(tmp_path, capsys):
    lines = ["naca,alpha,re,memo", "0012,3,4e6,a", "2412,,4e6,b", "2412,4,-1,c", "24,4,4e6,d", "23112,4,4e6,e",
             "2012,4,4e6,f", "2412,4,abc,g", "24012,4,4e6,h", "2400,4,4e6,i", ",4,4e6,j", "0005,-4.9,4e6,k"]
    (tmp_path / "in.csv").write_text("\n".join(lines), encoding="utf-8")
    cli.main(["screen", str(tmp_path / "in.csv"), "-o", str(tmp_path / "out.csv")])
    out = pd.read_csv(tmp_path / "out.csv", dtype={"naca": str}, encoding="utf-8-sig").set_index("memo")
    answered = out["판정"] == "답함"
    assert answered[answered].index.tolist() == ["a", "h"]
    assert out.loc["a", "naca"] == "0012"
    assert out.loc[answered, ["cl", "cd"]].notna().all(axis=None) and out.loc[answered, "이유"].isna().all()
    assert out.loc[~answered, ["cl", "cd"]].isna().all(axis=None) and out.loc[~answered, "이유"].notna().all()
    assert "셋째 숫자" in out.loc["e", "이유"]
    assert "답함 2건, 멈춤 9건" in capsys.readouterr().out


def test_screen_needs_columns(tmp_path):
    (tmp_path / "in.csv").write_text("naca,alpha\n0012,3\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.main(["screen", str(tmp_path / "in.csv"), "-o", str(tmp_path / "out.csv")])
