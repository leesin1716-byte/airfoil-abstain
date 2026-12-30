# 저장된 1차 실험과 재실험 결과에서 results/요약.json, 세부 문서의 표, docs/그림/ 의 그림을 만드는 스크립트
"""모델을 다시 학습하지 않는다. 문서의 표는 <!-- 표 이름 --> 과 <!-- /표 --> 사이만 갈아 끼운다.

  python -X utf8 scripts/05_figures.py      미검출 오류 사례의 표면 압력은 원자료(data_raw/Dataset.zip)가 있을 때만 그린다
"""
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from abstain import FROZEN, ROOT, judge, signals, splits

RESULTS = {"first": ROOT / "results", "posthoc": ROOT / "results" / "posthoc_두_시작점"}
EXPLORE = ROOT / "results" / "탐색_박리한2건"
SUMMARY = ROOT / "results" / "요약.json"
FIGURES = ROOT / "docs" / "그림"
ZIP = ROOT / "data_raw" / "Dataset.zip"

SAVED_LABEL = {"first": "첫 결과", "posthoc": "사후 결과"}  # 요약.json 에 저장된 이름이라 바꾸지 않는다
LABEL = {"first": "1차 실험", "posthoc": "재실험"}
VERDICT = {"지킴": "충족", "깨짐": "초과", "보류": "판단 보류", "자료 부족": "자료 부족", "무작위보다 낫다": "무작위 기준보다 우수", "차이를 확인하지 못했다": "차이 미확인"}
GROUP = {"all": "전체", "without_target": "실패 보고 조건 13건 제외", "outside_dev": "모델 선택에 쓰지 않은 673건", "without_doubtful": "정답 신뢰도가 낮은 7건 제외"}
BOTH = ("all", "without_target")  # 넓은 표에는 이 두 줄만 싣는다. 네 줄은 report.json 에 있다
SIGNAL = {"random": "무작위 기준", "s_alpha": "받음각", "s_j": "앞전 하중 지수", "s_distance": "학습 자료와의 거리", "s_gp": "모델 불확실도",
          "s_nf_gap": "NeuralFoil과의 차이", "s_nf_conf": "NeuralFoil 자체 신뢰도", "oracle": "이상적 기준(정답을 알 때)"}
MODEL = {"M0": "M0 학습 자료 평균", "M1": "M1 2차식 회귀", "M2": "M2 1차 추세와 가우시안 과정(주 모델)", "M3": "M3 NeuralFoil 직선 보정"}
SHIFT = {"re_low": "Re 낮음", "re_high": "Re 높음", "aoa_low": "받음각 낮음", "aoa_high": "받음각 높음"}
# 색은 화면(web/style.css)과 같다. 막대와 선은 파랑이고 본문에서 말하는 값만 주황이다
BLUE, ORANGE, INK, SOFT, EDGE, GRID = "#2a78d6", "#eb6834", "#1f2529", "#4f565b", "#c4c5c2", "#dfdedb"


# 요약 ----------------------------------------------------------------------

def load(kind):
    """주 시험 1000건의 예측에 오차와 실패 여부를 붙인 표."""
    df = pd.read_csv(RESULTS[kind] / "predictions.csv").query("layer == 'main'").reset_index(drop=True)
    cd, cl = judge.errors(df)
    return df.assign(cd_err=df["cd_pred"] / df["cd"] - 1, cl_err=cl, fail=judge.failed(df), severity=judge.severity(df),
                     target=splits.is_target(df))


def missed_cases(df):
    """예측을 제공하였으나 허용 오차를 벗어난 조건. 오차가 큰 순서다. *_stop 은 그 신호로 20%를 보류하였을 때 보류되는지다."""
    for name in signals.NAMES:
        df[f"{name}_stop"] = judge.top_fraction(df, name, FROZEN["signals"]["stop_fraction"])
    part = df[df["fail"] & ~df["stop"]].sort_values("severity", ascending=False)
    keep = ["name", "fold", "alpha", "ln_re", "t", "camber", "alpha_i", "cd", "cd_pred", "cd_low", "cd_high", "cd_M3", "cd_err",
            "cl", "cl_pred", "cl_low", "cl_high", "cl_M3", "cl_err", "severity", "j", "j_limit", *signals.NAMES, *(f"{n}_stop" for n in signals.NAMES)]
    return json.loads(part[keep].to_json(orient="records", double_precision=10))


def big_errors(df):
    """큰 오차의 건수. 결과를 본 뒤에 세기로 한 값이라 판정에는 쓰지 않는다. M3 는 직선으로 보정한 NeuralFoil 이다."""
    out = {}
    for key, part in (("all", df), ("without_target", df[~df["target"]]), ("answered", df[~df["stop"]])):
        out[key] = {}
        for m in MODEL:
            cd, cl = (part[f"cd_{m}"] / part["cd"] - 1).abs(), (part[f"cl_{m}"] - part["cl"]).abs()
            out[key][m] = {"cd_over_5pct": int((cd > 0.05).sum()), "cd_over_10pct": int((cd > 0.1).sum()), "cd_max": float(cd.max()), "cl_over_003": int((cl > 0.03).sum())}
    return out


def summarize(kind):
    report = json.loads((RESULTS[kind] / "report.json").read_text(encoding="utf-8"))
    info = json.loads((RESULTS[kind] / "run.json").read_text(encoding="utf-8"))
    df, main = load(kind), report["main"]
    out = {
        "label": SAVED_LABEL[kind], "commit": info["commit"], "finished": info["finished"], "verdicts": report["verdicts"],
        "rows": main["rows"], "signals": main["signals"], "j_against_alpha": main["j_against_alpha"],
        "stop_reasons": {k: int(df[k].sum()) for k in ("leading_edge", "out_of_range", "below_floor")},
        "target_13": {"stopped": int((df["target"] & df["stop"]).sum()), "failures": int((df["target"] & df["fail"]).sum()),
                      "failures_stopped": int((df["target"] & df["fail"] & df["stop"]).sum()),
                      "failures_stopped_by_j": int((df["target"] & df["fail"] & df["leading_edge"]).sum())},
        "big_errors": big_errors(df),
        "repeats": report["repeats"], "full": report["full"]["rows"]["all"], "full_j_against_alpha": report["full"]["j_against_alpha"],
        "shifts": {d: {box: report["shifts"][d][box]["all"] for box in ("box_off", "box_on")} for d in SHIFT},
        "symmetry": report["symmetry"],
    }
    if kind == "posthoc":
        out["missed"] = missed_cases(df)
    return out


def summary():
    raw = splits.load_table()
    gap = {c: {"cd_rel_median": float((raw[f"{k}_cd"] / raw["cd"] - 1).abs().median()), "cl_abs_median": float((raw[f"{k}_cl"] - raw["cl"]).abs().median())}
           for c, k in (("n_crit_0", "nf"), ("n_crit_9", "nf9"))}
    return {
        "설명": "README 와 화면이 쓰는 숫자의 단일 원본. scripts/05_figures.py 가 저장된 결과에서 만든다. 비율은 0~1, 각도는 도다",
        "first": summarize("first"), "posthoc": summarize("posthoc"),
        "explore": json.loads((EXPLORE / "report.json").read_text(encoding="utf-8")),
        "truth": {"n": len(raw), "unsteady": int(raw["flags"].eq("unsteady").sum()), "supersonic": int(raw["flags"].eq("supersonic").sum()),
                  "doubtful": int(judge.doubtful(raw).sum())},
        "neuralfoil_raw": gap,
    }


# 표 ------------------------------------------------------------------------

def pct(v, digits=1):
    return "-" if v is None else f"{100 * v:.{digits}f}%"


def p_text(p):
    return f"{p:.2g}" if p >= 0.0001 else "0.0001 미만"


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def rate_text(r):
    return f"{r['failures']}/{r['n']} = {pct(r['rate'])} ({pct(r['low'])}~{pct(r['high'])})" if r["n"] else "예측 제공 0건"


def verdict_rows(s):
    row, j, verdict = s["rows"]["all"], s["j_against_alpha"], {k: v if k == "5" else VERDICT[v] for k, v in s["verdicts"].items()}
    shift = [f"{SHIFT[d]} {v['box_off']['answered']['failures']}/{v['box_off']['answered']['n']} {VERDICT[verdict['5'][d]]}" for d, v in s["shifts"].items()]
    pair = [f"{name} {j[k]['only_j']}건 대 {j[k]['only_alpha']}건(p {p_text(j[k]['p'])})" for k, name in (("all", "전체"), ("without_target", "13건 제외"))]
    book = row["ledger"]
    return [f"**{verdict['1']}**. {rate_text(row['answer_all'])}", f"**{verdict['2']}**. {rate_text(row['answered'])}, 예측 제공 비율 {pct(row['answered_share'])}",
            f"**{verdict['3']}**. {book['saved'] + book['wasted']}건 보류, {book['saved']}건 차단, p {p_text(row['random_p'])}",
            f"**{verdict['4']}**. " + ", ".join(pair), "<br>".join(shift)]


def ledger_table(s):
    rows = []
    for k, r in s["rows"].items():
        b = r["ledger"]
        rows.append([GROUP[k], r["n"], b["answered_ok"], b["missed"], b["saved"], b["wasted"], pct(r["answered_share"]),
                     f"{pct(r['answer_all']['rate'])} {VERDICT[r['answer_all']['verdict']]}", f"{pct(r['answered']['rate'])} {VERDICT[r['answered']['verdict']]}",
                     f"{r['breakeven']:.1f}", p_text(r["random_p"])])
    return table(["조건 집합", "건수", "정상 제공", "미검출 오류", "사전 차단", "불필요한 보류", "예측 제공 비율", "전체 실패율",
                  "예측 제공 조건의 실패율", "차단 1건당 보류", "무작위 기준 대비 p"], rows)


def make_tables(s):
    first, post = s["first"], s["posthoc"]
    ask = ["① 모든 조건에 예측을 제공할 때의 실패율", "② 보류 규칙을 적용할 때의 실패율", "③ 보류 규칙과 무작위 기준의 비교", "④ 앞전 하중 지수와 받음각의 비교(한쪽만 차단한 오류)",
           "⑤ 학습 범위 밖의 실패율(범위 검사 해제)"]

    def acc(g, m, kind):
        a, big = s[kind]["rows"][g]["accuracy"][m], s[kind]["big_errors"][g][m]
        return [GROUP[g], MODEL[m] + (f", {LABEL[kind]}" if m == "M2" else ""), pct(a["cd_rel_median"], 2), pct(a["cd_rel_p95"]), big["cd_over_5pct"], big["cd_over_10pct"],
                f"{a['cl_abs_median']:.4f}", f"{a['cl_abs_p95']:.3f}", big["cl_over_003"]]

    sig = []
    for k, name in SIGNAL.items():
        cells = [f"{r[k]['saved']:.1f}/{r[k]['failures']}" if k == "random" else f"{r[k]['saved']}/{r[k]['failures']}" for r in post["signals"].values()]
        r = post["signals"]["all"][k]
        span = "{}~{}건".format(*r["saved_95"]) if k == "random" else "{}~{}".format(*(pct(v, 0) for v in r["saved_share_95"]))
        f = first["signals"]["all"][k]
        sig.append([name, cells[0], span, *cells[1:], f"{f['saved']:.0f}/{f['failures']}" + (" *" if k == "s_gp" else "")])
    layers = []
    for name, r in [("주 시험(분할 0)", post["rows"]["all"]), *((f"분할 반복 {k}", v) for k, v in post["repeats"].items()), ("공식 시험 분할", post["full"]),
                    *((f"{SHIFT[d]}, 범위 검사 해제", v["box_off"]) for d, v in post["shifts"].items()), *((f"{SHIFT[d]}, 범위 검사 적용", v["box_on"]) for d, v in post["shifts"].items())]:
        a, b = r["answered"], r["ledger"]
        n = sum(b.values())
        layers.append([name, n, pct(a["n"] / n), rate_text(r["answer_all"]), rate_text(a), VERDICT[a["verdict"]] if a["n"] else "전부 보류", b["saved"], b["missed"]])
    crit = []
    for k in ("strict", "main", "loose"):
        lim = FROZEN["failure"][k]
        for kind, g in ((kind, g) for kind in LABEL for g in BOTH):
            r = s[kind]["rows"][g]
            r = r if k == "main" else r["other_criteria"][k]
            crit.append([f"{ {'strict': '엄격', 'main': '주 기준', 'loose': '완화'}[k]}(CD {pct(lim['cd_rel'], 0)}, CL {lim['cl_abs']})", LABEL[kind], GROUP[g],
                         f"{rate_text(r['answer_all'])} {VERDICT[r['answer_all']['verdict']]}", f"{rate_text(r['answered'])} {VERDICT[r['answered']['verdict']]}", r["ledger"]["saved"], r["ledger"]["missed"]])
    miss = [[i, f"`{m['name'][14:]}`", f"{100 * m['t']:.1f}", f"{m['alpha']:.1f}", f"{np.exp(m['ln_re']) / 1e6:.1f}", f"{m['cd']:.5f}", f"{m['cd_pred']:.5f}",
             f"{100 * m['cd_err']:+.1f}%", f"{m['cl_err']:.4f}", f"{m['j']:.2f}", ", ".join(SIGNAL[n] for n in signals.NAMES if m[f"{n}_stop"]) or "-"]
            for i, m in enumerate(post["missed"], 1)]
    ex = [[name, r["failures"], r["failures_near"], r["over_10pct_high"], r["over_10pct_low"], pct(r["cd_rel_median"], 2), pct(r["cd_rel_p95"]), pct(r["cd_rel_max"])]
          for name, r in zip(("전체 학습 자료", "박리 조건 2건 제외", "대조(유사한 다른 조건을 같은 수만큼 제외)"), s["explore"]["rest_998"].values())]
    short = lambda names: ", ".join(f"`{n[14:20]}`" for n in names) or "-"
    return {
        "판정": table(["확인 항목", "1차 실험", "재실험"], zip(ask, verdict_rows(first), verdict_rows(post))),
        "분류 재실험": ledger_table(post), "분류 1차 실험": ledger_table(first),
        "신호": table(["보류 신호", "전체", "차단 비율 95% 구간", "실패 보고 조건 13건 제외", "모델 선택에 쓰지 않은 673건", "정답 신뢰도가 낮은 7건 제외", "1차 실험 전체"], sig),
        "시험": table(["시험", "건수", "예측 제공 비율", "전체 실패율", "예측 제공 조건의 실패율", "판정", "사전 차단", "미검출 오류"], layers),
        "실패 기준": table(["실패 기준", "실험", "조건 집합", "전체 실패율", "예측 제공 조건의 실패율", "사전 차단", "미검출 오류"], crit),
        "정확도": table(["조건 집합", "모델", "CD 상대오차 중앙값", "CD 상대오차 95백분위", "CD 5% 초과(건)", "CD 10% 초과(건)", "CL 절대오차 중앙값", "CL 절대오차 95백분위", "CL 0.03 초과(건)"],
                     [acc(g, m, kind) for g in BOTH for m in MODEL for kind in (LABEL if m == "M2" else ("posthoc",))]),
        "구간": table(["실험", "조건 집합", "CD 포함률", "CD 평균 폭(예측값 대비)", "CL 포함률", "CL 평균 폭"],
                    [[LABEL[k], GROUP[g], pct(i["cd_covered"]), pct(i["cd_width_rel"]), pct(i["cl_covered"]), f"{i['cl_width']:.4f}"] for k in LABEL for g in BOTH for i in [s[k]["rows"][g]["interval"]]]),
        "미검출 오류": table(["번호", "이름", "두께(%)", "받음각(도)", "Re(백만)", "RANS CD", "예측 CD", "CD 오차", "CL 절대오차", "앞전 하중 지수", "20% 보류 시 차단하는 신호"], miss),
        "박리 탐색": table(["학습 자료", "오류", "가까운 50건 중 오류", "CD를 10% 넘게 높게 예측", "CD를 10% 넘게 낮게 예측", "CD 오차 중앙값", "95백분위", "최대"], ex),
        "묶음": table(["묶음", "학습에 포함된 박리 조건", "시험에 포함된 박리 조건", "대조로 제외한 조건"],
                    [[f["fold"], short(f["separated_in_train"]), short(f["separated_in_test"]), short(f["control"])] for f in s["explore"]["folds"]]),
    }


def fill(path, tables):
    """문서에 있는 표 자리를 모두 새 표로 바꾼 글."""
    return re.sub(r"(<!-- 표 (.+?) -->\n).*?(<!-- /표 -->)", lambda m: f"{m[1]}\n{tables[m[2]]}\n\n{m[3]}", path.read_text(encoding="utf-8"), flags=re.S)


# 그림 ----------------------------------------------------------------------

def save(fig, name, source="AirfRANS 해석 1,000건, 재실험 5겹 교차검증 결과"):
    fig.get_layout_engine().set(rect=(0, 0.3 / fig.get_figheight(), 1, 1 - 0.3 / fig.get_figheight()))
    fig.text(0.008, 0.08 / fig.get_figheight(), f"자료 : {source}", fontsize=8.5, color=SOFT)
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=200, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def panel(ax, title, lines="y"):
    ax.set_title(title, loc="left", fontsize=11, pad=9)
    ax.grid(axis=lines, color=GRID, lw=0.8)


def bars(ax, names, values, hot, labels, tops=None):
    """hot 에 든 막대만 주황이다. 이름표는 막대나 신뢰한계 선의 위에 둔다."""
    ax.bar(range(len(names)), values, width=0.66, color=[ORANGE if i in hot else BLUE for i in range(len(names))], zorder=2)
    for x, (top, text) in enumerate(zip(values if tops is None else tops, labels)):
        ax.annotate(text, (x, top), xytext=(0, 4), textcoords="offset points", ha="center", color=INK, bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})
    ax.set_xticks(range(len(names)), names)


def rates(ax, sets, hot, top, room=0.7):
    """실패율 막대와 95% 단측 신뢰한계, 판정 기준 5%. room 은 기준 이름표를 두는 오른쪽 여백이다."""
    low, rate, high = ([100 * r[k] for _, r in sets] for k in ("low", "rate", "high"))
    line = 100 * FROZEN["judge"]["max_failure_rate"]
    clear = [line if h < line < h + 0.08 * top else h for h in high]  # 값이 기준선과 겹치면 선 위로 올린다
    bars(ax, [name for name, _ in sets], rate, hot, [f"{v:.1f}" for v in rate], clear)
    ax.vlines(range(len(sets)), low, high, color=INK, lw=1.3, zorder=3)
    ax.axhline(line, color=INK, lw=1, ls=(0, (5, 3)), zorder=1)
    ax.annotate(f"기준 {line:.0f}%", (1, line), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points", ha="right", color=INK)
    ax.set(ylim=(0, top), xlim=(-0.6, len(sets) - 1 + room))


def fig_errors(df, s):
    r = s["posthoc"]["rows"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.6, 3.0), layout="constrained")
    n = pd.cut(100 * df["cd_err"].abs(), [0, 0.5, 1, 2, 5, 10, np.inf], include_lowest=True).value_counts(sort=False).tolist()
    bars(left, ["0.5 이하", "0.5~1", "1~2", "2~5", "5~10", "10 초과"], n, (4, 5), n)
    left.set(ylim=(0, 760), xlabel="항력 예측 오차(%)")
    panel(left, "① 항력 예측 오차별 조건 수(건)")
    rates(right, [("전체\n1,000건", r["all"]["answer_all"]), (f"실패 보고\n조건 제외\n{r['without_target']['n']}건", r["without_target"]["answer_all"]),
                  (f"모델 선택에\n쓰지 않은\n{r['outside_dev']['n']}건", r["outside_dev"]["answer_all"]), (f"예측을\n제공한\n{r['all']['answered']['n']}건", r["all"]["answered"])], (2,), 7.4)
    panel(right, "② 조건 집합별 실패율(%)")
    save(fig, "1_예측오차와_실패율")


def fig_map(df):
    """화면과 같은 표시를 쓴다. 채움은 예측 제공, 빈 표시는 예측 보류, 마름모는 허용 오차 초과다."""
    fig, ax = plt.subplots(figsize=(7.6, 3.7), layout="constrained")
    x, y, limit = df["alpha"] - df["alpha_i"], 100 * df["t"], df["j_limit"].median()
    look = [(~df["stop"] & ~df["fail"], "정상 제공", {"s": 15, "color": BLUE, "alpha": 0.4, "lw": 0}), (df["stop"] & ~df["fail"], "불필요한 보류", {"s": 17, "facecolor": "none", "edgecolor": ORANGE, "alpha": 0.7, "lw": 0.9}),
            (df["stop"] & df["fail"], "사전 차단", {"s": 44, "marker": "D", "facecolor": "white", "edgecolor": ORANGE, "lw": 1.8}), (~df["stop"] & df["fail"], "미검출 오류", {"s": 44, "marker": "D", "color": BLUE, "edgecolor": "white", "lw": 0.9})]
    for order, (keep, name, style) in enumerate(look, 2):
        ax.scatter(x[keep], y[keep], zorder=order, label=f"{name} {keep.sum()}건", **style)
    t = np.array([4.4, 20.6])
    for sign in (-1, 1):
        ax.plot(sign * np.degrees(limit * t / 100), t, color=INK, ls=(0, (5, 3)), lw=1.3, label=f"앞전 하중 지수\n임계값 {limit:.2f}" if sign > 0 else None)
    ax.set(xlim=(-10.5, 16.5), ylim=(4.4, 20.6), xticks=range(-10, 16, 5), xlabel="받음각과 이상 받음각의 차이(도)", ylabel="두께(%)")
    panel(ax, "두께와 받음각에 따른 예측 제공과 보류")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, labelspacing=0.9, handletextpad=0.5)
    save(fig, "2_보류규칙_지도")


def fig_signals(s):
    order = ["s_gp", "s_nf_gap", "s_distance", "s_j", "s_alpha", "s_nf_conf"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), layout="constrained", sharey=True)
    for ax, key, title in zip(axes, BOTH, ("① 전체 1,000건(오류 {}건)", "② 실패 보고 조건 제외(오류 {}건)")):
        r = s["posthoc"]["signals"][key]
        ax.barh(range(6), [r[k]["saved"] for k in order], height=0.62, color=[ORANGE if k == "s_j" else BLUE for k in order], zorder=2)
        for i, k in enumerate(order):
            ax.annotate(r[k]["saved"], (r[k]["saved"], i), xytext=(4, 0), textcoords="offset points", va="center", color=INK)
        ax.axvline(r["random"]["saved"], color=INK, lw=1, ls=(0, (5, 3)), zorder=3)
        ax.annotate(f"무작위 기준 {r['random']['saved']:.1f}", (r["random"]["saved"], 5.62), xytext=(4, 0), textcoords="offset points", va="center", color=INK)
        ax.set(xlim=(0, 28), ylim=(5.95, -0.55), xlabel="사전 차단한 오류(건)")
        panel(ax, title.format(r["random"]["failures"]), "x")
    axes[0].set_yticks(range(6), [SIGNAL[k] for k in order])
    save(fig, "3_보류신호_비교")


def fig_tests(s):
    p = s["posthoc"]
    fig, ax = plt.subplots(figsize=(6.4, 3.0), layout="constrained")
    off = {d: v["box_off"]["answered"] for d, v in p["shifts"].items()}
    sets = [("주 시험\n(5겹 교차검증)", p["rows"]["all"]["answered"]), ("공식\n시험 분할", p["full"]["answered"]), ("받음각\n낮음", off["aoa_low"]), ("레이놀즈수\n높음", off["re_high"]), ("레이놀즈수\n낮음", off["re_low"])]
    rates(ax, [(f"{name}\n{r['n']}건", r) for name, r in sets], (4,), 42, 1.05)
    panel(ax, "예측을 제공한 조건의 실패율(%)")
    save(fig, "4_시험조건별_실패율", "AirfRANS 해석 1,000건, 재실험 결과. 받음각과 레이놀즈수 시험은 범위 검사를 해제한 값")


def fig_separated(s):
    rest = list(s["explore"]["rest_998"].values())
    names = ["전체\n학습 자료", "박리 조건\n2건 제외", "유사한 다른\n조건 제외"]
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.7), layout="constrained")
    for ax, title, values, top in ((axes[0], "① 오류(건)", [r["failures"] for r in rest], 41), (axes[1], "② 항력 오차 10% 초과(건)", [r["over_10pct_high"] + r["over_10pct_low"] for r in rest], 17)):
        bars(ax, names, values, (1,), values)
        ax.set(ylim=(0, top), xlim=(-0.6, 2.6))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4, integer=True))
        panel(ax, title)
    save(fig, "5_박리조건_영향", "AirfRANS 해석 1,000건 중 박리 조건 2건을 제외한 998건, 재실험 이후의 추가 분석")


def fig_curves(s):
    c = json.loads((RESULTS["posthoc"] / "report.json").read_text(encoding="utf-8"))["curves"]
    keep = np.array(c["fraction"]) <= 0.601
    x = 100 * np.array(c["fraction"])[keep]
    fig, ax = plt.subplots(figsize=(7.6, 4.2), layout="constrained")
    ends = {}
    for k in ("random", "s_alpha", "s_distance", "s_gp", "s_nf_gap", "s_nf_conf", "oracle", "s_j"):
        y = 100 * np.array(c[k])[keep]
        ax.plot(x, y, color=ORANGE if k == "s_j" else BLUE, lw=2.4 if k == "s_j" else 1.4, ls=(0, (5, 3)) if k in ("random", "oracle") else "-")
        ends[k] = y[-1]
    last = -1  # 이름표는 끝값 순서로 놓되 서로 0.27 이상 띄우고, 실제 끝점과는 가는 선으로 잇는다
    for k in sorted(ends, key=ends.get):
        last = max(ends[k], last + 0.27)
        ax.annotate(SIGNAL[k].replace("(정답을 알 때)", ""), (60, ends[k]), xytext=(62.5, last), va="center", color=INK, annotation_clip=False,
                    arrowprops={"arrowstyle": "-", "color": EDGE, "lw": 0.8, "shrinkA": 0, "shrinkB": 0, "relpos": (0, 0.5)})
    ax.axvline(20, color=INK, lw=1, ls=(0, (5, 3)), zorder=1)
    ax.annotate("비교 기준 20%", (20, 4.55), xytext=(5, 0), textcoords="offset points", color=INK)
    ax.set(xlim=(0, 60), ylim=(0, 4.8), xlabel="예측을 보류한 비율(%)")
    panel(ax, "예측을 제공한 조건의 실패율(%)")
    save(fig, "6_보류비율과_실패율")


def fig_cards(s):
    """오차가 가장 큰 미검출 오류 3건의 항력 비교와 표면 압력."""
    from abstain import forces
    without = pd.read_csv(EXPLORE / "predictions.csv").set_index("name")["cd_without"]
    raw = splits.load_table().set_index("name")
    for i, m in enumerate(s["posthoc"]["missed"][:3], 1):
        fig, (left, right) = plt.subplots(1, 2, figsize=(7.6, 3.2), layout="constrained")
        values = [1e4 * v for v in (m["cd"], m["cd_pred"], m["cd_M3"], without[m["name"]])]
        bars(left, ["RANS\n해석", "AI\n예측", "NeuralFoil\n직선 보정", "박리 조건\n제외 학습"], values, (1,), [f"{v:.1f}" for v in values])
        left.set(ylim=(0, 160), xlim=(-0.6, 3.6))
        panel(left, "① 항력계수(1만분의 1)")
        r = raw.loc[m["name"]]
        with zipfile.ZipFile(ZIP) as z, tempfile.TemporaryDirectory() as tmp:
            xy, pc, uc, _, _ = forces.wall_data(*forces.read_case(z, m["name"], Path(tmp)))
        cp, mid = pc / (0.5 * r["u"] ** 2), (xy[1:, 0] + xy[:-1, 0]) / 2
        stop, _ = forces.stagnation(xy, pc, uc)
        right.plot(mid[:stop], cp[:stop], color=BLUE, lw=2, label="윗면")
        right.plot(mid[stop:], cp[stop:], color=ORANGE, lw=2, label="아랫면")
        right.invert_yaxis()
        right.set(xlabel="코드 방향 위치(앞전 0, 뒷전 1)", xlim=(-0.01, 1.01))
        right.legend(frameon=False)
        panel(right, "② 표면 압력계수(위쪽이 음압)")
        save(fig, f"사례_{i}", "AirfRANS 해석, 재실험 5겹 교차검증 결과, 재실험 이후의 추가 분석")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": EDGE, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.axisbelow": True,
                         "text.hinting": "none"})  # 힌팅을 켜면 받침이 있는 글자의 획이 어긋난다
    s = summary()
    SUMMARY.write_text(json.dumps(s, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    for doc in ("결과.md", "놓친사례.md"):
        path = ROOT / "docs" / doc
        path.write_text(fill(path, make_tables(s)), encoding="utf-8", newline="\n")
    post = load("posthoc")
    fig_errors(post, s)
    fig_map(post)
    fig_signals(s)
    fig_tests(s)
    fig_separated(s)
    fig_curves(s)
    if ZIP.exists():
        fig_cards(s)
    print("끝")
