# README 의 모든 숫자가 results/요약.json 과 고정 설정에서 나온 값인지, 예시 명령과 링크가 맞는지 확인하는 시험
"""숫자가 든 구절을 결과에서 다시 만들어 README 에서 하나씩 지운다. 남은 숫자가 있으면 근거 없는 숫자다."""
import json
import re

import pytest

from abstain import FROZEN, ROOT, __main__ as cli, splits

README = (ROOT / "README.md").read_text(encoding="utf-8")
S = json.loads((ROOT / "results" / "요약.json").read_text(encoding="utf-8"))


def pct(v, digits=1):
    return f"{100 * v:.{digits}f}%"


def row(label, *cells):
    return f"| {label} | " + " | ".join(str(c) for c in cells) + " |"


VERDICT = {"지킴": "충족", "깨짐": "초과", "보류": "판단 보류"}
POST = S["posthoc"]
FIRST_ALL, ALL, NO_TARGET, FRESH = S["first"]["rows"]["all"], POST["rows"]["all"], POST["rows"]["without_target"], POST["rows"]["outside_dev"]
BOOK, STOPPED = ALL["ledger"], ALL["ledger"]["saved"] + ALL["ledger"]["wasted"]
TOTAL = f"{S['truth']['n']:,}"
MAIN, FOLDS, LIMIT = FROZEN["failure"]["main"], FROZEN["cv"]["folds"], pct(FROZEN["judge"]["max_failure_rate"], 0)


def table_rows(total, answered):
    """1차 실험과 재실험의 분류표. README 와 보고서에 같은 값이 든다. total, answered 는 실패율 두 줄의 이름이다."""
    rows = (FIRST_ALL, ALL, NO_TARGET, FRESH)
    rates = lambda which: [f"{pct(r[which]['rate'])}({pct(r[which]['high'])}) {VERDICT[r[which]['verdict']]}" for r in rows]
    return [f"1차 실험 {TOTAL}건 | 재실험 {TOTAL}건 | 재실험, 실패 보고 조건 제외 {NO_TARGET['n']}건 | 재실험, 모델 선택에 쓰지 않은 {FRESH['n']}건",
            *(row(label, *(r["ledger"][k] for r in rows)) for label, k in (("정상 제공(건)", "answered_ok"), ("미검출 오류(건)", "missed"), ("사전 차단(건)", "saved"), ("불필요한 보류(건)", "wasted"))),
            row("차단 1건당 보류(건)", *(f"{r['breakeven']:.1f}" for r in rows)), row(total, *rates("answer_all")), row(answered, *rates("answered"))]


def n_target():
    table, target = splits.load_table(), FROZEN["target_cases"]
    return ((table["t"] < target["t_below"]) & (table["alpha"] < target["alpha_below"])).sum()


def readme_phrases():
    everything, big, accuracy, j = ALL["answer_all"], POST["big_errors"]["all"], ALL["accuracy"], POST["j_against_alpha"]
    low_re = POST["shifts"]["re_low"]["box_off"]["answered"]
    assert [POST["verdicts"][k] for k in "12"] == ["지킴", "지킴"] and j["verdict"] == "차이를 확인하지 못했다" and FRESH["answer_all"]["verdict"] == "보류"
    return [
        f"해석 자료 {TOTAL}건을", f"유동 해석 {TOTAL}건을 {FOLDS}겹 교차검증", f"허용 오차(항력계수 {pct(MAIN['cd_rel'], 0)}, 양력계수 {MAIN['cl_abs']})를 벗어난 예측 {everything['failures']}건 가운데 {BOOK['saved']}건을 정답을",
        f"커밋 `{S['first']['commit'][:7]}`로 고정", f"실패율은 기준 {LIMIT}를 충족", f"{TOTAL}건의 실패율은 {pct(everything['rate'])}, {pct(FROZEN['judge']['confidence'], 0)} 신뢰 상한은 {pct(everything['high'])}였으며",
        f"쓰지 않은 {FRESH['n']}건에서는 상한이 {pct(FRESH['answer_all']['high'])}로 판단 보류", f"중앙값은 {pct(accuracy['M2']['cd_rel_median'], 2)}로 직선으로 보정한 NeuralFoil({pct(accuracy['M3']['cd_rel_median'], 2)})보다 작았으나",
        f"오차가 {pct(MAIN['cd_rel'], 0)}를 넘은 조건은 {big['M2']['cd_over_5pct']}건으로 NeuralFoil({big['M3']['cd_over_5pct']}건)보다 많았다", f"오류 {everything['failures']}건 가운데 {BOOK['saved']}건을 사전에 차단",
        f"예측을 보류한 {STOPPED}건에서", f"기댓값 {STOPPED * everything['rate']:.1f}건보다 많았다", f"반면 {BOOK['wasted']}건은", f"오류 1건을 차단하는 데 {ALL['breakeven']:.1f}건을",
        f"실패율이 {pct(low_re['rate'])}로 높아졌다", f"{low_re['n']}건 가운데 {low_re['failures']}건이 허용", *table_rows("전체 실패율(신뢰 상한)", "예측 제공 조건의 실패율(신뢰 상한)"),
        "1차 실험에서는", f"예측을 제공한 {FIRST_ALL['answered']['n']}건 가운데 {FIRST_ALL['ledger']['missed']}건이 허용", "2차원 비압축", "NACA 4자리와 5자리",
        f"지수만 차단한 오류는 {j['all']['only_j']}건, 받음각만 차단한 오류는 {j['all']['only_alpha']}건", f"조건 {n_target()}건을 제외하면 {j['without_target']['only_j']}건 대 {j['without_target']['only_alpha']}건으로",
        "Python 3.11에서", "약 1.1GB가", "uns-haider96]", "ODbL 1.0",
    ]


def check_numbers(text, phrases):
    """구절을 하나씩 지운 뒤 숫자가 남으면 근거를 못 찾은 숫자다."""
    for phrase in phrases:
        assert phrase in text, phrase
        text = text.replace(phrase, "", 1)
    left = [line for line in text.splitlines() if re.search(r"\d", line)]
    assert not left, "근거를 못 찾은 숫자\n" + "\n".join(left)


def test_every_number_has_a_source():
    text = re.sub(r"\]\([^)]*\)", "]", README)  # 링크 주소
    text = re.sub(r"```.*?```|<!--.*?-->", "", text, flags=re.S)  # 명령은 아래 시험이 본다
    check_numbers(text.replace("<br>", " "), readme_phrases())


def test_example_outputs(capsys):
    examples = re.findall(r"^\$ python -m abstain (.+)\n(.+)$", README, re.M)
    assert [out[:5] for _, out in examples] == ["예측 제공", "예측 보류"]
    for args, out in examples:
        cli.main(args.split())
        assert capsys.readouterr().out.strip() == out


@pytest.mark.parametrize("name", ["README.md", "AI_LOG.md"])
def test_banned_words_and_links(name):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert not re.findall("최초|보장|실속|봉인|반사 캠버|NeuralFoil보다 정확|논문보다", text)
    assert not re.search(r"[가-힣]:\s*$", text, re.M)
    for link in re.findall(r"\]\(([^)]+)\)", text):
        assert link.startswith("https://") or (ROOT / link).exists(), link
