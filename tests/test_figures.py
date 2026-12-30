# 요약.json 과 문서의 표가 저장된 결과와 같은지, 문서에 쓰지 않기로 한 말이 없는지 확인하는 시험
import json
import re

import pandas as pd
import pytest

from conftest import load_script

from abstain import ROOT

figures = load_script("05_figures.py")
DOCS = [ROOT / "docs" / "결과.md", ROOT / "docs" / "놓친사례.md"]


@pytest.fixture(scope="module")
def fresh():
    return figures.summary()


def rounded(text):
    return json.loads(text, parse_float=lambda v: round(float(v), 9))


def test_summary_file_matches_results(fresh):
    assert rounded(json.dumps(fresh)) == rounded(figures.SUMMARY.read_text(encoding="utf-8"))


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_tables_match_results(fresh, path):
    text = path.read_text(encoding="utf-8")
    assert text.count("<!-- 표 ") == text.count("<!-- /표 -->") > 0
    assert figures.fill(path, figures.make_tables(fresh)) == text


def test_big_errors_counted_again(fresh):
    """우리에게 불리한 NeuralFoil 비교. 본문에 적은 건수를 예측표에서 바로 다시 센다."""
    df = pd.read_csv(figures.RESULTS["posthoc"] / "predictions.csv").query("layer == 'main'")
    for key, part, want in (("all", df, [(36, 15, 3), (19, 5, 410)]), ("answered", df[~df["stop"]], [(17, 4, 0), (8, 0, 249)])):
        for m, numbers in zip(("M2", "M3"), want):
            gap, lift = (part[f"cd_{m}"] - part["cd"]).abs(), (part[f"cl_{m}"] - part["cl"]).abs()
            assert ((gap > 0.05 * part["cd"]).sum(), (gap > 0.1 * part["cd"]).sum(), (lift > 0.03).sum()) == numbers
            assert tuple(fresh["posthoc"]["big_errors"][key][m][k] for k in ("cd_over_5pct", "cd_over_10pct", "cl_over_003")) == numbers


def test_explore_asis_equals_posthoc(fresh):
    """탐색의 「그대로」는 사후 결과의 실패에서 박리한 2건을 뺀 수와 같다."""
    assert fresh["explore"]["rest_998"]["asis"]["failures"] == fresh["posthoc"]["rows"]["all"]["answer_all"]["failures"] - 2
    assert len(fresh["posthoc"]["missed"]) == fresh["posthoc"]["rows"]["all"]["ledger"]["missed"]


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_banned_words_and_links(path):
    text = path.read_text(encoding="utf-8")
    assert not re.findall("최초|보장|실속|봉인|반사 캠버|NeuralFoil보다 정확|논문보다", text)
    assert not re.search(r"[가-힣]:\s*$", text, re.M)
    for link in re.findall(r"\]\(([^)]+)\)", text):
        assert (path.parent / link).exists(), link
