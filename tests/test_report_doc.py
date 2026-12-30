# 결과보고서 원본의 모든 숫자가 저장된 결과와 고정 설정에서 나온 값인지, 인쇄본의 쪽수가 맞는지 확인하는 시험
import html
import re

import numpy as np
import pandas as pd

from abstain import FROZEN, ROOT, judge, splits
from test_readme import ALL, BOOK, FIRST_ALL, FOLDS, FRESH, LIMIT, MAIN, POST, S, STOPPED, TOTAL, VERDICT, check_numbers, n_target, pct, table_rows

SOURCE = (ROOT / "docs" / "보고서.html").read_text(encoding="utf-8")


def plain():
    """꼬리표를 떼고 표의 행은 「| 칸 | 칸 |」 한 줄로 바꾼 글. 제목 번호, 표와 그림 번호, 목표와 참고문헌의 번호는 뺀다."""
    text = SOURCE[SOURCE.index("<body>"):SOURCE.index("<h2>참고문헌</h2>")]
    text = re.sub(r"</t[dh]>\s*<t[dh][^>]*>", " | ", text.replace("<br>", " "))
    text = re.sub(r"</t[dh]></tr>", " |", re.sub(r"<tr><t[dh][^>]*>", "| ", text))
    text = html.unescape(re.sub(r"<[^>]+>", "", text))
    return re.sub(r"<(표|그림) \d>|^\d\. |표 2의", "", text, flags=re.M)


def report_phrases():
    everything, answered, accuracy, big = ALL["answer_all"], ALL["answered"], ALL["accuracy"], POST["big_errors"]["all"]
    j, signals, some, why = POST["j_against_alpha"], POST["signals"]["all"], POST["signals"]["without_target"], POST["stop_reasons"]
    off = {k: v["box_off"]["answered"] for k, v in POST["shifts"].items()}
    explore, strict, strict_rate = S["explore"]["rest_998"], FROZEN["failure"]["strict"], ALL["other_criteria"]["strict"]["answered"]
    fresh, target, stop = FRESH["answer_all"], n_target(), FROZEN["signals"]["stop_fraction"]
    table = splits.load_table()
    df = pd.read_csv(ROOT / "results" / "posthoc_두_시작점" / "predictions.csv")
    main = df[df["layer"] == "main"]
    error = (main["cd_pred"] / main["cd"] - 1).abs()
    five = table["name"].str.count("_") == 7  # 5자리 익형은 이름의 숫자가 하나 더 많다
    integral = (table["cd_int"] / table["cd"] - 1).abs().max()
    manifest = splits.load_manifest()
    learned = np.exp(table.loc[table["name"].isin(manifest["reynolds_train"]), "ln_re"]) / 1e6
    re_, alpha, t = np.exp(table["ln_re"]) / 1e6, table["alpha"], 100 * table["t"]
    left_side = sum(m["alpha"] < m["alpha_i"] for m in POST["missed"])
    n_seen = len(pd.read_csv(ROOT / "data" / "seen_before.csv"))
    over = {k: v["over_10pct_high"] + v["over_10pct_low"] for k, v in explore.items()}
    level = pct(FROZEN["judge"]["confidence"], 0)

    assert integral < 0.0003 and judge.failed(main).sum() == (error > MAIN["cd_rel"]).sum() == everything["failures"]
    assert ALL["random_p"] < 0.0001 and ALL["beats_random"] and why["below_floor"] == 0
    assert j["verdict"] == "차이를 확인하지 못했다" and [round(learned.min()), round(learned.max())] == [3, 5]
    assert explore["asis"]["failures"] == explore["control"]["failures"] and off["aoa_low"]["failures"] == 0
    assert VERDICT[fresh["verdict"]] == VERDICT[off["re_high"]["verdict"]] == VERDICT[strict_rate["verdict"]] == "판단 보류"
    return [
        f"해석 자료 {TOTAL}건을 이용한", f"실패율이 허용 기준 {LIMIT}를 충족하는지",
        # 요약
        f"2차원 익형 해석 {TOTAL}건으로", f"{FOLDS}겹 교차검증(", f"허용 오차(항력계수 {pct(MAIN['cd_rel'], 0)}, 양력계수 {MAIN['cl_abs']})를",
        f"실패율은 {pct(everything['rate'])}({TOTAL}건 중 {everything['failures']}건), {level} 신뢰 상한은 {pct(everything['high'])}로 허용 기준 {LIMIT}를 충족",
        f"보류 규칙은 {STOPPED}건을 보류하여 오류 {everything['failures']}건 가운데 {BOOK['saved']}건을 사전에", f"기댓값 {STOPPED * everything['rate']:.1f}건보다 많았다",
        f"({signals['s_j']['saved']}건 대 {signals['s_alpha']['saved']}건), 실패가 이미 보고된 조건 {target}건을", f"실패율이 {pct(off['re_low']['rate'])}({off['re_low']['n']}건 중 {off['re_low']['failures']}건)로", "이상은 1차 실험의",
        # 배경과 방법
        "NACA 4자리와 5자리 익형 주위의", "2차원 정상 RANS", "uns-haider96)", "binggao1230,", "1차 추세와 가우시안 과정을 결합한 모델과", f"양력계수 {MAIN['cl_abs']}의 실패 기준도",
        f"AirfRANS {TOTAL}건(NACA 4자리 {(~five).sum()}건, 5자리 {five.sum()}건), 레이놀즈수 {re_.min():.1f}~{re_.max():.1f}백만, 받음각 {alpha.min():.1f}~{alpha.max():.1f}도, 두께 {t.min():.1f}~{t.max():.1f}%",
        "1차 추세와 가우시안 과정을 결합한 모델.", "2차식 회귀", "예측값과 90% 예측구간", f"지수 상위 {pct(1 - FROZEN['rule']['j_quantile'], 0)}",
        f"{FOLDS}겹 교차검증 {TOTAL}건, 분할을 바꾼 반복 {len(POST['repeats'])}회, 공식 시험 분할 {POST['full']['n']}건", f"실패율과 {level} 단측",
        f"{level} 신뢰 상한이 {LIMIT} 이하이면 충족, 하한이 {LIMIT}를 넘으면 초과", f"커밋 {S['first']['commit'][:7]}로 고정",
        "1차 실험의 학습 실패와", "1차 실험에서는 항력", f"제공한 {FIRST_ALL['answered']['n']}건 가운데 {FIRST_ALL['ledger']['missed']}건이 허용",
        f"중앙값은 {pct(FIRST_ALL['accuracy']['M2']['cd_rel_median'], 2)}에서 {pct(accuracy['M2']['cd_rel_median'], 2)}로 줄었고", f"1차 실험과 재실험의 분류 결과(괄호 안은 실패율의 {level} 신뢰 상한)",
        *table_rows("전체 실패율", "예측 제공 조건의 실패율"),
        # 결과 1
        f"실패율은 기준 {LIMIT}를 충족하였다", f"실패율(오른쪽). 세로선은 {level} 단측", f"{TOTAL}건 가운데 {(error <= 0.01).sum()}건은 항력 오차가 1% 이하였고, {pct(MAIN['cd_rel'], 0)}를 넘은 조건은 {(error > MAIN['cd_rel']).sum()}건",
        f"전체 실패율은 {pct(everything['rate'])}로 신뢰 상한({pct(everything['high'])})까지 기준 {LIMIT} 안에", f"쓰지 않은 {FRESH['n']}건에서는 실패율 {pct(fresh['rate'])}, 신뢰 상한 {pct(fresh['high'])}로",
        f"중앙값은 {pct(accuracy['M2']['cd_rel_median'], 2)}로 NeuralFoil({pct(accuracy['M3']['cd_rel_median'], 2)})보다 작았지만, 오차가 {pct(MAIN['cd_rel'], 0)}를 넘은 조건은 {big['M2']['cd_over_5pct']}건으로 NeuralFoil({big['M3']['cd_over_5pct']}건)보다 많았다",
        # 결과 2
        f"보류 규칙은 오류 {everything['failures']}건 가운데 {BOOK['saved']}건을 사전에", f"보류 규칙은 {TOTAL}건 가운데 {STOPPED}건의 예측을", f"이 가운데 {BOOK['saved']}건은 실제로", f"{BOOK['wasted']}건은 예측을 제공하여도",
        f"기댓값은 {STOPPED * everything['rate']:.1f}건으로 규칙의 효과는 유의하였지만(p 0.0001 미만), 오류 1건을 차단할 때마다 평균 {ALL['breakeven']:.1f}건의",
        f"초과가 {why['leading_edge']}건, 학습 범위의 이탈이 {why['out_of_range']}건이었다({why['leading_edge'] + why['out_of_range'] - STOPPED}건 중복)", f"제공한 {answered['n']}건의 실패율은 {pct(answered['rate'])}로",
        f"차단하지 못한 {BOOK['missed']}건의 최대 항력 오차는 {pct(ALL['max_cd_rel_answered'], 0)}였다", f"이 가운데 {left_side}건은 받음각이",
        # 결과 3
        f"차이는 실패 보고 조건 {target}건에 좌우되었다",
        f"신호 하나로 {signals['s_j']['stopped']}건을", f"신호 하나만으로 {signals['s_j']['stopped']}건({pct(stop, 0)})을 보류하였을 때 앞전 하중 지수는 오류 {signals['s_j']['saved']}건, 받음각은 {signals['s_alpha']['saved']}건을",
        f"한쪽만 차단한 오류는 {j['all']['only_j']}건 대 {j['all']['only_alpha']}건이었다(p {j['all']['p']:.3f})", f"조건 {target}건을 제외하면 {some['s_j']['saved']}건 대 {some['s_alpha']['saved']}건으로",
        f"오류도 {j['without_target']['only_j']}건 대 {j['without_target']['only_alpha']}건에 그쳐(p {j['without_target']['p']:.2f})", f"표준편차)는 {signals['s_gp']['saved']}건, NeuralFoil과의 차이는 {signals['s_nf_gap']['saved']}건을",
        # 결과 4
        f"낮으면 실패율이 {pct(off['re_low']['rate'])}로 높아졌다", f"제공 조건의 실패율. 세로선은 {level} 단측", "레이놀즈수 3~5백만의 조건으로 학습한 모델을 3백만보다",
        f"제공한 {off['re_low']['n']}건 가운데 {off['re_low']['failures']}건이", f"최대 항력 오차는 {pct(POST['shifts']['re_low']['box_off']['max_cd_rel_answered'], 0)}였다", f"{off['aoa_low']['n']}건이 모두",
        f"실패율 {pct(off['re_high']['rate'])}, 신뢰 상한 {pct(off['re_high']['high'])}로 판단 보류", f"조건이 {off['aoa_high']['n']}건에 그쳐",
        # 결과 5
        "학습 자료 2건이 오류의", f"박리 조건 2건을 제외하였을 때의 변화(나머지 {S['truth']['n'] - 2}건)", f"증가한 2건을 학습 자료에서 제외하자 나머지 {S['truth']['n'] - 2}건의 오류는 {explore['asis']['failures']}건에서 {explore['without']['failures']}건으로",
        f"10%를 넘은 조건은 {over['asis']}건에서 {over['without']}건으로", f"제외하면 오류는 {explore['control']['failures']}건으로 같았다", "2건은 수렴 기준을",
        # 결론부터 끝까지
        f"절반({everything['failures']}건 중 {BOOK['saved']}건)", f"안에 드는 {BOOK['wasted']}건도", "정답이 2차원 해석값", f"오류 1건을 차단하는 데 {ALL['breakeven']:.1f}건을 보류한다는", f"익형 해석 {TOTAL}건의 솔버 기록을",
        "0.03% 이내에서", "1차 실험과 재실험의 결과를 저장소에", "10GB의 원자료", "2차원 비압축 RANS", "NACA 4자리와 5자리로", f"고를 때 {FROZEN['develop']['n']}건을", f"전에 {n_seen}건의 정답",
        f"쓰지 않은 {FRESH['n']}건의 전체", f"항력계수 {pct(strict['cd_rel'], 0)}, 양력계수 {strict['cl_abs']}로 강화하면", f"실패율은 {pct(strict_rate['rate'])}로 높아지고",
    ]


def test_every_number_has_a_source():
    check_numbers(plain(), report_phrases())


def test_words_links_and_length():
    assert not re.findall("최초|보장|실속|봉인|반사 캠버|NeuralFoil보다 정확|논문보다|문턱|헛걸음|장부", SOURCE)
    for image in re.findall(r'<img src="([^"]+)"', SOURCE):
        assert (ROOT / "docs" / image).exists(), image
    pages = re.findall(rb"/Type /Page\b", (ROOT / "docs" / "보고서.pdf").read_bytes())
    assert 5 <= len(pages) <= 7
