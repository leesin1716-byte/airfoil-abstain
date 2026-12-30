# README 의 모든 숫자가 results/요약.json 과 고정 설정에서 나온 값인지, 예시 명령과 링크가 맞는지 확인하는 시험
"""숫자가 든 구절을 결과에서 다시 만들어 README 에서 하나씩 지운다. 남은 숫자가 있으면 근거 없는 숫자다."""
import json
import re

import numpy as np
import pandas as pd
import pytest

from abstain import FROZEN, ROOT, __main__ as cli, splits

README = (ROOT / "README.md").read_text(encoding="utf-8")
S = json.loads((ROOT / "results" / "요약.json").read_text(encoding="utf-8"))


def pct(v, digits=1):
    return f"{100 * v:.{digits}f}%"


def row(label, *cells):
    return f"| {label} | " + " | ".join(str(c) for c in cells) + " |"


def result_phrases():
    first, post = S["first"], S["posthoc"]
    a, b, c = first["rows"]["all"], post["rows"]["all"], post["rows"]["outside_dev"]
    d = post["rows"]["without_target"]
    big, why = post["big_errors"]["all"], post["stop_reasons"]
    book, everything, answered = b["ledger"], b["answer_all"], b["answered"]
    stopped = book["saved"] + book["wasted"]
    acc, first_acc = b["accuracy"], a["accuracy"]
    j, signals, target = post["j_against_alpha"], post["signals"]["all"], post["target_13"]
    low_re, explore = post["shifts"]["re_low"]["box_off"]["answered"], S["explore"]["rest_998"]
    strict = b["other_criteria"]["strict"]["answered"]
    assert target["failures"] == target["failures_stopped"]
    assert j["verdict"] == "차이를 확인하지 못했다" and explore["asis"]["failures"] == explore["control"]["failures"]
    assert [post["verdicts"][k] for k in "12"] == ["지킴", "지킴"] and everything["high"] < FROZEN["judge"]["max_failure_rate"]

    def rates(which):
        return [f"{pct(r[which]['rate'])} ({pct(r[which]['high'])}) {r[which]['verdict']}" for r in (a, b, d, c)]

    out = [
        f"커밋 `{first['commit'][:7]}`에 고정",
        f"답한 {a['answered']['n']}건 중 {a['ledger']['missed']}건을 틀렸다",
        f"답한 {answered['n']}건 중 틀린 건은 {book['missed']}건, {pct(answered['rate'])}다",
        f"실패율은 {pct(everything['rate'])}, 참고 상한은 {pct(everything['high'])}다",
        f"{stopped}건을 멈춰 실패 {book['saved']}건을 막았다. 무작위로 멈추면 {stopped * everything['rate']:.1f}건쯤",
        f"13건을 빼면 막은 것은 {d['ledger']['saved']}건이다", f"13건을 빼면 {d['breakeven']:.1f}건이다",
        f"멈춘 건 중 {book['wasted']}건은 맞았을 것이다. 실수 한 건을 막는 데 해석 {b['breakeven']:.1f}건",
        f"중앙값은 {pct(acc['M2']['cd_rel_median'], 2)}다",
        f"놓친 {book['missed']}건 중 가장 큰 항력 오차는 {pct(b['max_cd_rel_answered'], 0)}",
        f"실패 {target['failures_stopped']}건을 모두 막았다. 앞전 하중 J로 {target['failures_stopped_by_j']}건, 범위 밖으로 {target['failures'] - target['failures_stopped_by_j']}건",
        f"J가 {why['leading_edge']}건, 범위 밖이 {why['out_of_range']}건을 멈췄고({why['leading_edge'] + why['out_of_range'] - stopped}건은 둘 다)",
        f"겨냥한 13건 제외 ({d['n']}건) |", f"개발에 안 쓴 {c['n']}건 |",
        *(row(label, *(r["ledger"][k] for r in (a, b, d, c))) for label, k in (
            ("답함, 맞음", "answered_ok"), ("답함, 틀림 (놓침)", "missed"), ("멈춤, 틀렸을 것 (막음)", "saved"), ("멈춤, 맞았을 것 (헛걸음)", "wasted"))),
        row("막은 실수 1건당 멈춤", *(f"{r['breakeven']:.1f}" for r in (a, b, d, c))),
        row("전부 답하면 실패율 (참고 상한)", *rates("answer_all")),
        row("답한 건의 실패율 (참고 상한)", *rates("answered")),
        f"J만 잡은 실패는 {j['all']['only_j']}건, 받음각만 잡은 실패는 {j['all']['only_alpha']}건",
        f"빼면 {j['without_target']['only_j']}건 대 {j['without_target']['only_alpha']}건이라 차이를",
        f"중앙값이 {pct(first_acc['M2']['cd_rel_median'], 2)}로, 단순한 2차식 회귀의 {pct(first_acc['M1']['cd_rel_median'], 2)}보다",
        f"90% 구간은 정답을 {pct(a['interval']['cd_covered'])} 포함",
        f"폭이 예측값의 {pct(a['interval']['cd_width_rel'], 0)}라 쓸모가 없었다(사후 {pct(b['interval']['cd_width_rel'])})",
        f"나머지 {S['truth']['n'] - 2}건의 실패가 {explore['asis']['failures']}건에서 {explore['without']['failures']}건으로",
        f"뺀 대조는 {explore['control']['failures']}건 그대로",
        f"놓친 {len(post['missed'])}건 전부는",
        f"답한 {low_re['n']}건 중 {low_re['failures']}건을 틀렸다",
        f"실패율이 {pct(strict['rate'])}로 오르고 판정은 {strict['verdict']}",
        f"우리가 작지만({pct(acc['M2']['cd_rel_median'], 2)}, 직선으로 보정한 NeuralFoil은 {pct(acc['M3']['cd_rel_median'], 2)})",
        f"5% 넘게 틀린 건은 우리가 {big['M2']['cd_over_5pct']}건, NeuralFoil이 {big['M3']['cd_over_5pct']}건으로 우리가 더 많다",
        f"양력이 0.03 넘게 틀린 건은 우리가 {big['M2']['cl_over_003']}건, NeuralFoil이 {big['M3']['cl_over_003']}건이다",
        f"신호 하나만으로 {signals['s_j']['stopped']}건을 멈췄을 때의 값이고, 위의 {book['saved']}건은",
        f"On the {c['n']} cases not used for model selection, this verdict is inconclusive (upper bound {pct(c['answer_all']['high'])})",
        f"more drag errors above 5% than a linearly corrected NeuralFoil ({big['M2']['cd_over_5pct']} vs {big['M3']['cd_over_5pct']})",
        f"불확실도는 {signals['s_gp']['saved']}건, NeuralFoil과의 차이는 {signals['s_nf_gap']['saved']}건, J는 {signals['s_j']['saved']}건을",
        f"{a['ledger']['missed']} of {a['answered']['n']} answered cases were wrong",
        f"answered {answered['n']} cases and missed {book['missed']}, stopped {book['saved']} failures, and stopped {book['wasted']} cases",
        f"({pct(everything['rate'])}, upper bound {pct(everything['high'])})",
    ]
    for m in post["missed"][:3]:
        error = m["cd_pred"] / m["cd"] - 1
        out.append(row(f"두께 {pct(m['t'])}, 받음각 {m['alpha']:.1f}도, Re {np.exp(m['ln_re']) / 1e6:.1f}백만",
                       f"{m['cd']:.5f}", f"{m['cd_pred']:.5f}", f"{100 * error:+.0f}%"))
    return out


def fixed_phrases():
    """성적이 아니라 고정 설정과 자료에서 정해지는 숫자."""
    main, strict = FROZEN["failure"]["main"], FROZEN["failure"]["strict"]
    limit = pct(FROZEN["judge"]["max_failure_rate"], 0)
    target, dev = FROZEN["target_cases"], FROZEN["develop"]["n"]
    table = splits.load_table()
    n_target = ((table["t"] < target["t_below"]) & (table["alpha"] < target["alpha_below"])).sum()
    n_seen = len(pd.read_csv(ROOT / "data" / "seen_before.csv"))
    n, stop = len(table), pct(FROZEN["signals"]["stop_fraction"], 0)
    assert stop == pct(1 - FROZEN["rule"]["j_quantile"], 0) and n == S["truth"]["n"]
    return [
        f"RANS 해석 {n}건을", f"{FROZEN['cv']['folds']}겹 교차검증", "5%는 AirfRANS 논문이 자주 쓰는 기준이고 0.03은 우리가", "한계는 95% 단측", "CL 0.03 실패 기준도", f"CD가 {pct(main['cd_rel'], 0)} 또는 CL이 {main['cl_abs']} 넘게", f"기준 {limit} 안이라",
        f"겨냥한 얇은 익형 {n_target}건", f"그 {n_target}건을 빼면", f"겨냥한 {n_target}건을 ", f"상위 {stop}에", f"똑같이 {stop}를", f"같은 {stop}에서",
        f"| {n}건의 장부 |", f"상한이 {limit} 이하면 지킴, 하한이 {limit}를 넘으면", f"모델을 고를 때 쓴 {dev}건",
        f"{n_seen}건은 고정 전에", f"CD {pct(strict['cd_rel'], 0)}, CL {strict['cl_abs']}로 조이면",
        "크게 틀린 3건", "크게 뛴 2건이", "이 2건을 빼고", "이 2건이 틀린", "2차원 비압축", "NACA 4자리와 5자리",
        "Python 3.11에서", "원본 10GB는", "약 1.1GB를", f"{n}건을 한 건씩", "ODbL 1.0", "uns-haider96/", "binggao1230/",
        f"{FROZEN['cv']['folds']}-fold cross-validation on {n} AirfRANS", f"the {limit} average failure target", f"once {n_target} pre-targeted", "2D RANS",
    ]


def test_every_number_has_a_source():
    text = re.sub(r"\]\([^)]*\)", "]", README)  # 링크 주소
    text = re.sub(r"```.*?```|<!--.*?-->|^\d\. ", "", text, flags=re.S | re.M)  # 명령은 아래 시험이 본다. 목록 번호는 뺀다
    for phrase in result_phrases() + fixed_phrases():
        assert phrase in text, phrase
        text = text.replace(phrase, "", 1)
    left = [line for line in text.splitlines() if re.search(r"\d", line)]
    assert not left, "근거를 못 찾은 숫자\n" + "\n".join(left)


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
