# 저장된 두 결과에서 results/요약.json, docs/결과.md 와 docs/놓친사례.md 의 표, docs/그림/ 을 만드는 스크립트
"""모델을 다시 맞추지 않는다. 문서의 표는 <!-- 표 이름 --> 과 <!-- /표 --> 사이만 갈아 끼운다.

  python -X utf8 scripts/05_figures.py      사례 카드의 표면 압력은 원자료(data_raw/Dataset.zip)가 있을 때만 그린다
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

LABEL = {"first": "첫 결과", "posthoc": "사후 결과"}
GROUP = {"all": "전체", "without_target": "겨냥한 13건 제외", "outside_dev": "개발에 안 쓴 673건", "without_doubtful": "의심 정답 제외"}
BOTH = ("all", "without_target")  # 넓은 표에는 이 두 줄만 싣는다. 네 줄은 report.json 에 있다
SIGNAL = {"random": "무작위(기댓값)", "s_alpha": "받음각", "s_j": "앞전 하중 J", "s_distance": "학습 자료와의 거리", "s_gp": "GP 불확실도",
          "s_nf_gap": "NeuralFoil 과의 차이", "s_nf_conf": "NeuralFoil 자체 신뢰도", "oracle": "오라클(정답을 알 때)"}
MODEL = {"M0": "M0 학습 평균", "M1": "M1 2차식 릿지", "M2": "M2 추세+가우시안 과정(주 모델)", "M3": "M3 NeuralFoil 직선 보정"}
SHIFT = {"re_low": "Re 저", "re_high": "Re 고", "aoa_low": "받음각 저", "aoa_high": "받음각 고"}
# 화면(web/style.css)과 같은 약속이다. 파랑 채움은 답함, 주황 빈 표시는 멈춤, 마름모는 틀림이다
BLUE, ORANGE, INK, SOFT, GRAY, GRID = "#1d5c9e", "#b8500a", "#191919", "#666666", "#9a9a9a", "#e7e7e7"


# 요약 ----------------------------------------------------------------------

def load(kind):
    """주 시험 1000건의 예측에 오차와 실패 여부를 붙인 표."""
    df = pd.read_csv(RESULTS[kind] / "predictions.csv").query("layer == 'main'").reset_index(drop=True)
    cd, cl = judge.errors(df)
    return df.assign(cd_err=df["cd_pred"] / df["cd"] - 1, cl_err=cl, fail=judge.failed(df), severity=judge.severity(df),
                     target=splits.is_target(df))


def missed_cases(df):
    """규칙이 답했는데 틀린 건. 크게 틀린 순서다. *_stop 은 그 신호로 20%를 멈췄다면 걸렸는지다."""
    for name in signals.NAMES:
        df[f"{name}_stop"] = judge.top_fraction(df, name, FROZEN["signals"]["stop_fraction"])
    part = df[df["fail"] & ~df["stop"]].sort_values("severity", ascending=False)
    keep = ["name", "fold", "alpha", "ln_re", "t", "camber", "alpha_i", "cd", "cd_pred", "cd_low", "cd_high", "cd_M3", "cd_err",
            "cl", "cl_pred", "cl_low", "cl_high", "cl_M3", "cl_err", "severity", "j", "j_limit", *signals.NAMES, *(f"{n}_stop" for n in signals.NAMES)]
    return json.loads(part[keep].to_json(orient="records", double_precision=10))


def big_errors(df):
    """크게 틀린 건수. 결과를 본 뒤 세기로 한 값이라 판정에는 쓰지 않는다. M3 는 보정한 NeuralFoil 이다."""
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
        "label": LABEL[kind], "commit": info["commit"], "finished": info["finished"], "verdicts": report["verdicts"],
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
    return f"{r['failures']}/{r['n']} = {pct(r['rate'])} ({pct(r['low'])}~{pct(r['high'])})" if r["n"] else "답한 건 없음"


def verdict_rows(s):
    row, j = s["rows"]["all"], s["j_against_alpha"]
    shift = [f"{SHIFT[d]} {v['box_off']['answered']['failures']}/{v['box_off']['answered']['n']} {s['verdicts']['5'][d]}" for d, v in s["shifts"].items()]
    pair = [f"{name} {j[k]['only_j']} 대 {j[k]['only_alpha']}, p {p_text(j[k]['p'])}" for k, name in (("all", "전체"), ("without_target", "13건 제외"))]
    book = row["ledger"]
    return [f"**{s['verdicts']['1']}**. {rate_text(row['answer_all'])}", f"**{s['verdicts']['2']}**. {rate_text(row['answered'])}, 답한 비율 {pct(row['answered_share'])}",
            f"**{s['verdicts']['3']}**. {book['saved'] + book['wasted']}건 중 {book['saved']}건, p {p_text(row['random_p'])}",
            f"**{s['verdicts']['4']}**. J만 잡음 대 받음각만 잡음은 " + " / ".join(pair), " / ".join(shift)]


def ledger_table(s):
    rows = []
    for k, r in s["rows"].items():
        b = r["ledger"]
        rows.append([GROUP[k], r["n"], b["answered_ok"], b["missed"], b["saved"], b["wasted"], pct(r["answered_share"]),
                     f"{pct(r['answer_all']['rate'])} {r['answer_all']['verdict']}", f"{pct(r['answered']['rate'])} {r['answered']['verdict']}",
                     f"{r['breakeven']:.1f}", p_text(r["random_p"])])
    return table(["묶음", "건수", "답함·맞음", "답함·틀림(놓침)", "멈춤·틀렸을 것(막음)", "멈춤·맞았을 것(헛걸음)", "답한 비율", "전부 답하면 실패율",
                  "답한 건 실패율", "막은 실수 1건당 멈춤", "무작위 대비 p"], rows)


def make_tables(s):
    first, post = s["first"], s["posthoc"]
    ask = ["① 전부 답하면 어떤가", "② 멈춘 뒤 답한 건은 어떤가", "③ 멈춤이 무작위보다 나은가", "④ J가 받음각 규칙보다 나은가", "⑤ 범위 밖에서도 버티는가(범위 상자를 끔)"]

    def acc(g, m, kind):
        a, big = s[kind]["rows"][g]["accuracy"][m], s[kind]["big_errors"][g][m]
        return [GROUP[g], MODEL[m] + (f", {LABEL[kind]}" if m == "M2" else ""), pct(a["cd_rel_median"], 2), pct(a["cd_rel_p95"]), f"{big['cd_over_5pct']}건", f"{big['cd_over_10pct']}건",
                f"{a['cl_abs_median']:.4f}", f"{a['cl_abs_p95']:.3f}", f"{big['cl_over_003']}건"]

    sig = []
    for k, name in SIGNAL.items():
        cells = [f"{r[k]['saved']:.1f}/{r[k]['failures']}" if k == "random" else f"{r[k]['saved']}/{r[k]['failures']}" for r in post["signals"].values()]
        r = post["signals"]["all"][k]
        span = "{}~{}건".format(*r["saved_95"]) if k == "random" else "{}~{}".format(*(pct(v, 0) for v in r["saved_share_95"]))
        f = first["signals"]["all"][k]
        sig.append([name, cells[0], span, *cells[1:], f"{f['saved']:.0f}/{f['failures']}" + (" *" if k == "s_gp" else "")])
    layers = []
    for name, r in [("주 시험(시드 0)", post["rows"]["all"]), *((f"흔들림 시드 {k}", v) for k, v in post["repeats"].items()), ("공식 full 시험", post["full"]),
                    *((f"{SHIFT[d]}, 상자 끔", v["box_off"]) for d, v in post["shifts"].items()), *((f"{SHIFT[d]}, 상자 켬", v["box_on"]) for d, v in post["shifts"].items())]:
        a, b = r["answered"], r["ledger"]
        n = sum(b.values())
        layers.append([name, n, pct(a["n"] / n), rate_text(r["answer_all"]), rate_text(a), a["verdict"] if a["n"] else "답하지 않음", b["saved"], b["missed"]])
    crit = []
    for k in ("strict", "main", "loose"):
        lim = FROZEN["failure"][k]
        for kind, g in ((kind, g) for kind in LABEL for g in BOTH):
            r = s[kind]["rows"][g]
            r = r if k == "main" else r["other_criteria"][k]
            crit.append([f"{ {'strict': '엄격', 'main': '주 기준', 'loose': '느슨'}[k]}. CD {pct(lim['cd_rel'], 0)}, CL {lim['cl_abs']}", LABEL[kind], GROUP[g],
                         f"{rate_text(r['answer_all'])} {r['answer_all']['verdict']}", f"{rate_text(r['answered'])} {r['answered']['verdict']}", r["ledger"]["saved"], r["ledger"]["missed"]])
    miss = [[i, f"`{m['name'][14:]}`", f"{100 * m['t']:.1f}", f"{m['alpha']:.1f}", f"{np.exp(m['ln_re']) / 1e6:.1f}", f"{m['cd']:.5f}", f"{m['cd_pred']:.5f}",
             f"{100 * m['cd_err']:+.1f}%", f"{m['cl_err']:.4f}", f"{m['j']:.2f}", ", ".join(SIGNAL[n] for n in signals.NAMES if m[f"{n}_stop"]) or "없음"]
            for i, m in enumerate(post["missed"], 1)]
    ex = [[name, r["failures"], r["failures_near"], r["over_10pct_high"], r["over_10pct_low"], pct(r["cd_rel_median"], 2), pct(r["cd_rel_p95"]), pct(r["cd_rel_max"])]
          for name, r in zip(("그대로", "박리 2건을 뺌", "대조. 비슷한 다른 건을 같은 수만큼 뺌"), s["explore"]["rest_998"].values())]
    short = lambda names: ", ".join(f"`{n[14:20]}`" for n in names) or "없음"
    return {
        "판정": table(["물음", "첫 결과", "사후 결과"], zip(ask, verdict_rows(first), verdict_rows(post))),
        "장부 사후": ledger_table(post), "장부 첫결과": ledger_table(first),
        "신호": table(["신호", "전체", "막은 비율 95% 구간", "13건 제외", "개발에 안 쓴 673건", "의심 정답 제외", "첫 결과 전체"], sig),
        "층": table(["층", "건수", "답한 비율", "전부 답하면", "답한 건", "답한 건 판정", "막음", "놓침"], layers),
        "기준": table(["실패 기준", "결과", "묶음", "전부 답하면", "답한 건", "막음", "놓침"], crit),
        "정확도": table(["묶음", "모델", "CD 상대오차 중앙", "CD 95백분위", "CD 5% 초과", "CD 10% 초과", "CL 절대오차 중앙", "CL 95백분위", "CL 0.03 초과"],
                     [acc(g, m, kind) for g in BOTH for m in MODEL for kind in (LABEL if m == "M2" else ("posthoc",))]),
        "구간": table(["결과", "묶음", "CD 포함률", "CD 평균 폭(예측값 대비)", "CL 포함률", "CL 평균 폭"],
                    [[LABEL[k], GROUP[g], pct(i["cd_covered"]), pct(i["cd_width_rel"]), pct(i["cl_covered"]), f"{i['cl_width']:.4f}"] for k in LABEL for g in BOTH for i in [s[k]["rows"][g]["interval"]]]),
        "놓친 17건": table(["번호", "이름", "두께 %", "받음각", "Re(백만)", "정답 CD", "예측 CD", "CD 오차", "CL 절대오차", "J", "20% 예산에서 걸렸을 신호"], miss),
        "탐색": table(["학습 몫", "실패", "가까운 50건 중 실패", "CD 를 10% 넘게 높게 봄", "10% 넘게 낮게 봄", "CD 오차 중앙", "95백분위", "최대"], ex),
        "겹": table(["겹", "학습에 든 박리 건", "시험에 든 박리 건", "대조로 뺀 건"],
                  [[f["fold"], short(f["separated_in_train"]), short(f["separated_in_test"]), short(f["control"])] for f in s["explore"]["folds"]]),
    }


def fill(path, tables):
    """문서에 있는 표 자리를 모두 새 표로 바꾼 글."""
    return re.sub(r"(<!-- 표 (.+?) -->\n).*?(<!-- /표 -->)", lambda m: f"{m[1]}\n{tables[m[2]]}\n\n{m[3]}", path.read_text(encoding="utf-8"), flags=re.S)


# 그림 ----------------------------------------------------------------------

def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=150, facecolor="white", metadata={"Software": None})
    plt.close(fig)


def cd_axes(ax):
    lim = np.array([0.0062, 0.052])
    ticks = [0.007, 0.01, 0.015, 0.02, 0.03, 0.05]
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xticks=ticks, yticks=ticks, xlabel="정답 CD (RANS)", aspect="equal")
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(lambda v, _: f"{v:g}")
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.plot(lim, lim, color=SOFT, lw=1, zorder=1)
    ax.fill_between(lim, lim * 0.95, lim * 1.05, color=GRID, lw=0, zorder=0)


def scatter_cd(ax, df, numbers=3):
    """채움은 답함, 빈 표시는 멈춤, 마름모는 틀림. 화면과 같다."""
    go, no, saved, bad = df[~df["stop"] & ~df["fail"]], df[df["stop"] & ~df["fail"]], df[df["stop"] & df["fail"]], df[~df["stop"] & df["fail"]].sort_values("severity", ascending=False)
    cd_axes(ax)
    ax.scatter(no["cd"], no["cd_pred"], s=26, facecolor="none", edgecolor=ORANGE, lw=0.9, zorder=2, label=f"멈춤·맞았을 것 {len(no)}건 (빈 원)")
    ax.scatter(saved["cd"], saved["cd_pred"], s=44, marker="D", facecolor="none", edgecolor=ORANGE, lw=1.6 if numbers else 0.9, zorder=2, label=f"멈춤·틀렸을 것, 막음 {len(saved)}건 (빈 마름모)")
    ax.scatter(go["cd"], go["cd_pred"], s=20, color=BLUE, alpha=0.5, lw=0, zorder=3, label=f"답함·맞음 {len(go)}건 (채운 원)")
    ax.scatter(bad["cd"], bad["cd_pred"], s=48, marker="D", color=BLUE, edgecolor=INK, lw=1, alpha=1 if numbers else 0.5, zorder=4,
               label=f"답함·틀림, 놓침 {len(bad)}건 (채운 마름모)")
    for i, (_, r) in enumerate(bad.head(numbers).iterrows()):
        ax.annotate(str(i + 1), (r["cd"], r["cd_pred"]), xytext=((13, 8), (-14, 4), (13, -10))[i], textcoords="offset points",
                    fontsize=12, weight="bold", color=INK, ha="center", va="center", zorder=5)


def fig_scatter(df, s):
    fig, ax = plt.subplots(figsize=(7.4, 7.4), layout="constrained")
    scatter_cd(ax, df)
    ax.set_ylabel("예측 CD (그 건을 빼고 맞힌 값)")
    b = s["posthoc"]["rows"]["all"]["ledger"]
    ax.set_title(f"1000건 중 {b['answered_ok'] + b['missed']}건에 답하고 {b['missed']}건을 틀렸다 (사후 결과)", loc="left", fontsize=13, weight="bold")
    ax.legend(loc="upper left", frameon=False)
    ax.annotate("회색 띠는 오차 5% 안\n번호는 가장 크게 틀린 놓친 3건", (0.98, 0.03), xycoords="axes fraction", ha="right", color=SOFT)
    two = df[df["name"].str.contains("50.077_-4|37.191_-4")]
    ax.annotate("앞전에서 박리한 2건.\n둘 다 멈췄다", (two["cd"].min(), two["cd_pred"][two["cd"].idxmin()]), xytext=(0.0262, 0.0088), color=SOFT, va="center",
                arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 0.8})
    ax.annotate("", (two["cd"].max(), two["cd_pred"][two["cd"].idxmax()]), xytext=(0.0375, 0.0096), arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 0.8})
    save(fig, "1_예측과_정답")


def fig_two_results(first, post):
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.1), layout="constrained", sharey=True)
    for ax, df, name in zip(axes, (first, post), ("첫 결과. 항력 모델의 맞춤이 실패했다", "사후 결과. 두 시작점에서 맞추게 고쳤다")):
        scatter_cd(ax, df, 0)
        ax.set_title(f"{name}\nCD 오차 중앙값 {pct(df['cd_err'].abs().median(), 2)}", loc="left", fontsize=12, weight="bold")
        ax.legend(loc="upper left", frameon=False)
    axes[0].set_ylabel("예측 CD (그 건을 빼고 맞힌 값)")
    save(fig, "5_첫결과와_사후결과")


def fig_curves(s):
    c = json.loads((RESULTS["posthoc"] / "report.json").read_text(encoding="utf-8"))["curves"]
    keep = np.array(c["fraction"]) <= 0.601
    x = 100 * np.array(c["fraction"])[keep]
    fig, ax = plt.subplots(figsize=(9, 5.4), layout="constrained")
    style = {"s_distance": (GRAY, "-", 1.1), "s_gp": (GRAY, "-", 1.1), "s_nf_gap": (GRAY, (0, (5, 2, 1, 2)), 1.1), "s_nf_conf": (GRAY, (0, (5, 2, 1, 2)), 1.1),
             "random": (SOFT, (0, (6, 4)), 1.5), "s_alpha": (ORANGE, (0, (7, 2)), 2.2), "s_j": (BLUE, "-", 2.4), "oracle": (INK, (0, (1.5, 1.5)), 2)}
    ends = {}
    for k, (color, dash, width) in style.items():
        y = 100 * np.array(c[k])[keep]
        ax.plot(x, y, color=color, ls=dash, lw=width, zorder=3 if width > 1.4 else 2)
        ends[k] = y[-1]
    # 이름표는 끝값 순서로 놓되 서로 0.24 이상 띄운다. 실제 끝점과는 가는 선으로 잇는다
    last = -1
    for k in sorted(ends, key=ends.get):
        last = max(ends[k], last + 0.24)
        ax.annotate(SIGNAL[k].replace("(기댓값)", "").replace("(정답을 알 때)", ""), (60, ends[k]), xytext=(62.5, last), va="center", color=INK, annotation_clip=False,
                    weight="bold" if style[k][2] > 1.4 else "normal", arrowprops={"arrowstyle": "-", "color": GRAY, "lw": 0.6, "shrinkA": 0, "shrinkB": 0})
    ax.axvline(20, color=SOFT, lw=1, zorder=1)
    ax.annotate("미리 정한 예산 20%", (20, 4.55), xytext=(5, 0), textcoords="offset points", color=SOFT)
    ax.set(xlim=(0, 60), ylim=(0, 4.8), xlabel="멈춘 비율 (%)", ylabel="답한 건의 실패율 (%)")
    ax.set_title("같은 만큼 멈췄을 때 남는 실패율 (사후 결과)", loc="left", fontsize=13, weight="bold")
    ax.grid(axis="y", color=GRID, lw=0.8)
    save(fig, "2_멈춘_비율과_실패율")


def fig_map(df):
    fig, ax = plt.subplots(figsize=(9, 6), layout="constrained")
    x, y = df["alpha"] - df["alpha_i"], 100 * df["t"]
    limit = df["j_limit"].median()
    ok, saved, missed = ~df["fail"], df["fail"] & df["stop"], df["fail"] & ~df["stop"]
    ax.scatter(x[ok & ~df["stop"]], y[ok & ~df["stop"]], s=16, color=BLUE, alpha=0.3, lw=0, label=f"답함·맞음 {(ok & ~df['stop']).sum()}건 (채운 원)")
    ax.scatter(x[ok & df["stop"]], y[ok & df["stop"]], s=18, facecolor="none", edgecolor=ORANGE, alpha=0.6, lw=0.8, label=f"멈춤·맞았을 것 {(ok & df['stop']).sum()}건 (빈 원)")
    ax.scatter(x[saved], y[saved], s=50, marker="D", facecolor="white", edgecolor=ORANGE, lw=1.8, zorder=4, label=f"막음 {saved.sum()}건 (빈 마름모)")
    ax.scatter(x[missed], y[missed], s=50, marker="D", color=BLUE, edgecolor=INK, lw=0.9, zorder=5, label=f"놓침 {missed.sum()}건 (채운 마름모)")
    t = np.array([4.4, 20.6])
    for sign in (-1, 1):
        ax.plot(sign * np.degrees(limit * t / 100), t, color=SOFT, ls=(0, (6, 4)), lw=1.5)
    ax.annotate(f"J 문턱 (겹마다 {df['j_limit'].min():.2f}~{df['j_limit'].max():.2f}).\n선은 중앙값이고 바깥이면 멈춘다.\n안쪽의 멈춤은 거의 범위 밖 때문이다", (np.degrees(limit * 0.172), 17.2), xytext=(16.2, 17.2),
                va="center", color=INK, arrowprops={"arrowstyle": "-", "color": SOFT, "lw": 0.8})
    ax.set(xlim=(-11, 26), ylim=(4.4, 20.6), xticks=range(-10, 16, 5), xlabel="받음각 - 이상 받음각 (도)", ylabel="두께 (%)")
    ax.set_title(f"놓친 {missed.sum()}건 중 {(missed & (x < 0)).sum()}건은 받음각이 이상 받음각보다 작은 쪽에 있다 (사후 결과)", loc="left", fontsize=13, weight="bold")
    ax.legend(loc="lower left", bbox_to_anchor=(0.73, 0.02), frameon=False)
    save(fig, "3_앞전_하중_지도")


def fig_layers(s):
    p = s["posthoc"]
    rows = [("주 시험, 전부 답할 때", p["rows"]["all"]["answer_all"], 1000), ("주 시험", p["rows"]["all"]["answered"], 1000),
            ("  겨냥한 13건 제외", p["rows"]["without_target"]["answered"], 987), ("  개발에 안 쓴 673건", p["rows"]["outside_dev"]["answered"], 673),
            *((f"흔들림 시드 {k}", v["answered"], 1000) for k, v in p["repeats"].items()), ("공식 full 시험", p["full"]["answered"], 200),
            *((f"{SHIFT[d]} (상자 끔)", v["box_off"]["answered"], v["box_off"]["n"]) for d, v in p["shifts"].items())]
    look = {"지킴": ("o", BLUE, BLUE), "보류": ("s", "white", INK), "깨짐": ("X", INK, INK), "자료 부족": ("o", "white", GRAY)}
    fig, ax = plt.subplots(figsize=(11, 6.2))
    fig.subplots_adjust(left=0.2, right=0.66, top=0.93, bottom=0.09)  # 오른쪽 여백에 표를 쓴다
    top = 40
    for i, (name, r, n) in enumerate(rows):
        marker, face, edge = look[r["verdict"]]
        ax.plot([100 * r["low"], min(100 * r["high"], top)], [i, i], color=edge, lw=2, zorder=2)
        if 100 * r["high"] > top:
            ax.annotate(f"상한 {pct(r['high'], 0)}", (top, i), xytext=(-4, 6), textcoords="offset points", ha="right", color=SOFT)
        ax.scatter(100 * r["rate"], i, marker=marker, s=70, facecolor=face, edgecolor=edge, lw=1.4, zorder=3, clip_on=False)
        ax.annotate(f"{r['n']}건 ({pct(r['n'] / n, 0)})", (1.02, i), xycoords=("axes fraction", "data"), va="center", color=INK, annotation_clip=False)
        ax.annotate(f"{r['failures']}건, {pct(r['rate'])}", (1.24, i), xycoords=("axes fraction", "data"), va="center", color=INK, annotation_clip=False)
        ax.annotate(r["verdict"], (1.43, i), xycoords=("axes fraction", "data"), va="center", color=INK, weight="bold", annotation_clip=False)
    for at, text in ((1.02, "답한 건"), (1.24, "실패"), (1.43, "판정")):
        ax.annotate(text, (at, -1), xycoords=("axes fraction", "data"), va="center", color=SOFT, annotation_clip=False)
    ax.axvline(5, color=SOFT, ls=(0, (6, 4)), lw=1.5, zorder=1)
    ax.annotate("기준 5%", (5, -1), xytext=(5, 0), textcoords="offset points", va="center", color=SOFT)
    ax.set(xlim=(0, top), ylim=(len(rows) - 0.4, -1.5), yticks=range(len(rows)), xlabel="답한 건의 실패율과 95% 단측 하한·상한 (%)")
    ax.set_yticklabels([r[0] for r in rows], ha="left")
    ax.tick_params(axis="y", length=0, pad=150)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_title("답한 건은 익숙한 범위에서 5% 기준을 지켰고, Re 저에서는 깨졌다 (사후 결과)", loc="left", fontsize=13, weight="bold")
    save(fig, "4_층별_성적")


def fig_explore():
    """박리 2건을 뺐을 때 항력 오차의 변화. 원래 10% 넘게 틀린 건만 그린다."""
    df = pd.read_csv(EXPLORE / "predictions.csv")
    err = pd.DataFrame({k: 100 * (df[f"cd_{k}"] / df["cd"] - 1) for k in ("asis", "without", "control")}).assign(name=df["name"])
    two = err["name"].str.contains("50.077_-4|37.191_-4")
    err = err[(err["asis"].abs() > 10) & ~two].sort_values("asis", ascending=False, ignore_index=True)
    fig, ax = plt.subplots(figsize=(9, 5.8), layout="constrained")
    y = np.arange(len(err))
    ax.hlines(y, err["without"], err["asis"], color=GRID, lw=3, zorder=1)
    ax.axvspan(-5, 5, color="#f3f3f3", lw=0, zorder=0)
    ax.axvline(0, color=SOFT, lw=1, zorder=1)
    ax.scatter(err["control"], y, marker="|", s=110, color=SOFT, lw=1.8, zorder=2, label="대조. 비슷한 다른 건을 뺐을 때 (세로줄)")
    ax.scatter(err["asis"], y, marker="D", s=46, color="white", edgecolor=INK, lw=0.9, zorder=3, label="학습 자료 그대로 (빈 마름모)")
    ax.scatter(err["without"], y, marker="o", s=52, color=BLUE, edgecolor="white", lw=1, zorder=4, label="박리한 2건을 뺐을 때 (원)")
    ax.set(yticks=y, ylim=(len(err) - 0.4, -0.6), xlabel="예측 CD 의 오차 (%). 연한 띠는 5% 안")
    ax.set_yticklabels([n[14:] for n in err["name"]], fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title(f"박리한 2건을 학습에서 빼면 크게 틀린 {len(err)}건이 거의 다 맞는다 (사후 탐색)", loc="left", fontsize=13, weight="bold")
    save(fig, "6_박리한_2건의_영향")


def fig_cards(s):
    """가장 크게 틀린 놓친 3건의 항력 비교와 표면 압력."""
    from abstain import forces
    without = pd.read_csv(EXPLORE / "predictions.csv").set_index("name")["cd_without"]
    raw = splits.load_table().set_index("name")
    for i, m in enumerate(s["posthoc"]["missed"][:3], 1):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained", width_ratios=(1, 1.1))
        dots = [("정답 (RANS)", m["cd"], "s", INK), ("이 모델의 예측 (사후)", m["cd_pred"], "D", BLUE), ("NeuralFoil 직선 보정", m["cd_M3"], "^", GRAY),
                ("박리 2건을 뺀 모델 (사후 탐색)", without[m["name"]], "o", SOFT)]
        left.axvspan(0.95 * m["cd"], 1.05 * m["cd"], color="#f0f0f0", lw=0)
        left.plot([m["cd_low"], m["cd_high"]], [1, 1], color=INK, lw=1.4, marker="|", ms=14)
        for k, (_, v, marker, color) in enumerate(dots):
            left.scatter(v, k, marker=marker, s=70, color=color, edgecolor="white", lw=0.8, zorder=3)
            left.annotate(f"{v:.5f}", (v, k), xytext=(0, 9), textcoords="offset points", ha="center")
        left.set(yticks=range(4), ylim=(3.5, -0.7), xlim=(0.0082, 0.0142), xlabel="CD. 회색 띠는 정답의 5% 안, 가로선은 90% 구간")
        left.set_yticklabels([d[0] for d in dots])
        left.tick_params(axis="y", length=0)
        r = raw.loc[m["name"]]
        with zipfile.ZipFile(ZIP) as z, tempfile.TemporaryDirectory() as tmp:
            xy, pc, uc, _, _ = forces.wall_data(*forces.read_case(z, m["name"], Path(tmp)))
        cp, mid = pc / (0.5 * r["u"] ** 2), (xy[1:, 0] + xy[:-1, 0]) / 2
        stop, _ = forces.stagnation(xy, pc, uc)
        right.plot(mid[:stop], cp[:stop], color=BLUE, lw=2, label="윗면 (실선)")
        right.plot(mid[stop:], cp[stop:], color=ORANGE, lw=2, ls=(0, (5, 2)), label="아랫면 (점선)")
        right.invert_yaxis()
        right.set(xlabel="x/c", ylabel="표면 압력 Cp (위가 흡입)", xlim=(-0.01, 1.01))
        right.grid(axis="y", color=GRID, lw=0.8)
        right.legend(frameon=False)
        fig.suptitle(f"놓친 {i}번. 두께 {100 * m['t']:.1f}%, 받음각 {m['alpha']:.1f}도, Re {np.exp(m['ln_re']) / 1e6:.1f}백만. CD 오차 {100 * m['cd_err']:+.0f}%",
                     x=0.01, ha="left", fontsize=13, weight="bold")
        save(fig, f"사례_{i}")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#c2c2c2", "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK, "text.color": INK, "axes.axisbelow": True})
    s = summary()
    SUMMARY.write_text(json.dumps(s, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    for doc in ("결과.md", "놓친사례.md"):
        path = ROOT / "docs" / doc
        path.write_text(fill(path, make_tables(s)), encoding="utf-8", newline="\n")
    first, post = load("first"), load("posthoc")
    fig_scatter(post, s)
    fig_curves(s)
    fig_map(post)
    fig_layers(s)
    fig_two_results(first, post)
    fig_explore()
    if ZIP.exists():
        fig_cards(s)
    print("끝")
