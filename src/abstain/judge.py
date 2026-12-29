# 실패 기준, 장부, 신뢰 한계, 비교 검정으로 설계 5절의 판정을 기계적으로 내는 모듈
import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest, hypergeom

from abstain import FROZEN, signals, splits

J = FROZEN["judge"]


# 실패와 오차 ---------------------------------------------------------------

def errors(df):
    """CD 상대오차와 CL 절대오차."""
    return (df["cd_pred"] / df["cd"] - 1).abs(), (df["cl_pred"] - df["cl"]).abs()


def failed(df, level="main"):
    limit = FROZEN["failure"][level]
    cd, cl = errors(df)
    return (cd > limit["cd_rel"]) | (cl > limit["cl_abs"])


def severity(df):
    """오라클 신호. 1을 넘으면 주 기준의 실패다."""
    limit = FROZEN["failure"]["main"]
    cd, cl = errors(df)
    return np.maximum(cd / limit["cd_rel"], cl / limit["cl_abs"])


def doubtful(df):
    """믿기 어려운 정답. cd_ptp2000 은 CD 로 나눈 상대값이다. 기록이 없어 빈 칸이면 그 조건은 보지 않는다."""
    d = FROZEN["doubtful"]
    return (
        (df["cd_ptp2000"] > d["cd_ptp_rel"]) | (df["u_max"] > d["u_max"])
        | ((df["cd_int"] / df["cd"] - 1).abs() > d["cd_rel"]) | ((df["cl_int"] - df["cl"]).abs() > d["cl_abs"])
    )


# 한계와 판정 ---------------------------------------------------------------

def bounds(k, n):
    """실패율의 95% 단측 하한과 상한(Clopper-Pearson)."""
    a = 1 - J["confidence"]
    low = beta.ppf(a, k, n - k + 1) if k > 0 else 0.0
    high = beta.ppf(1 - a, k + 1, n - k) if k < n else 1.0
    return float(low), float(high)


def verdict(k, n):
    if n < J["min_answered"]:  # 실패가 0건이어도 지킴이 나올 수 없는 건수
        return "자료 부족"
    low, high = bounds(k, n)
    limit = J["max_failure_rate"]
    return "지킴" if high <= limit else "깨짐" if low > limit else "보류"


def rate(fail):
    """건수, 실패 수, 실패율, 한계, 판정."""
    k, n = int(np.sum(fail)), len(fail)
    low, high = bounds(k, n)
    return {"n": n, "failures": k, "rate": k / n if n else None, "low": low, "high": high, "verdict": verdict(k, n)}


def random_p(stop, fail):
    """무작위로 같은 수를 멈췄을 때 이만큼 이상 실패를 잡을 확률."""
    stop, fail = np.asarray(stop), np.asarray(fail)
    return float(hypergeom.sf((stop & fail).sum() - 1, len(fail), fail.sum(), stop.sum()))


def _paired(j_stop, alpha_stop, fail):
    only_j, only_alpha = int((fail & j_stop & ~alpha_stop).sum()), int((fail & alpha_stop & ~j_stop).sum())
    n = only_j + only_alpha
    return {"only_j": only_j, "only_alpha": only_alpha, "p": float(binomtest(only_j, n).pvalue) if n else 1.0}


def j_against_alpha(j_stop, alpha_stop, fail, target):
    """판정 ④. J 가 낫다고 말하려면 전체와 13건 제외가 모두 유의해야 한다."""
    j_stop, alpha_stop, fail, target = (np.asarray(v, bool) for v in (j_stop, alpha_stop, fail, target))
    if fail.sum() < J["min_failures_for_mcnemar"]:
        return {"verdict": "검정하지 않음"}
    both = {"all": _paired(j_stop, alpha_stop, fail),
            "without_target": _paired(*(v[~target] for v in (j_stop, alpha_stop, fail)))}
    j_wins = [r["p"] < J["p_value"] and r["only_j"] > r["only_alpha"] for r in both.values()]
    alpha_wins = both["all"]["p"] < J["p_value"] and both["all"]["only_alpha"] > both["all"]["only_j"]
    text = "J가 낫다" if all(j_wins) else "받음각 규칙이 낫다" if alpha_wins else "차이를 확인하지 못했다"
    return {"verdict": text, **both}


# 장부와 요약 ---------------------------------------------------------------

def ledger(stop, fail):
    stop, fail = np.asarray(stop, bool), np.asarray(fail, bool)
    return {"answered_ok": int((~stop & ~fail).sum()), "missed": int((~stop & fail).sum()),
            "saved": int((stop & fail).sum()), "wasted": int((stop & ~fail).sum())}


def breakeven(book):
    """막은 실수 하나에 든 멈춤 건수."""
    return (book["saved"] + book["wasted"]) / book["saved"] if book["saved"] else "이득 없음"


def top_fraction(df, column, fraction):
    """겹마다 신호가 큰 순서로 fraction 만큼 멈춘다. 동점은 이름 순이다."""
    ranked = df.sort_values([column, "name"], ascending=[False, True])
    rank = ranked.groupby("fold").cumcount().reindex(df.index)
    size = df.groupby("fold")["name"].transform("size")
    return rank < (fraction * size).round()


def accuracy(cl_pred, cd_pred, df):
    cd, cl = errors(df.assign(cl_pred=cl_pred, cd_pred=cd_pred))
    return {"cd_rel_median": float(cd.median()), "cd_rel_p95": float(cd.quantile(0.95)),
            "cl_abs_median": float(cl.median()), "cl_abs_p95": float(cl.quantile(0.95))}


def coverage(df):
    """90% 구간의 실제 포함률과 평균 폭. CD 폭은 예측값으로 나눈 값도 싣는다."""
    width = df["cd_high"] - df["cd_low"]
    return {"cl_covered": float(df["cl"].between(df["cl_low"], df["cl_high"]).mean()),
            "cl_width": float((df["cl_high"] - df["cl_low"]).mean()),
            "cd_covered": float(df["cd"].between(df["cd_low"], df["cd_high"]).mean()),
            "cd_width": float(width.mean()), "cd_width_rel": float((width / df["cd_pred"]).mean())}


def summary(df, stop="stop"):
    """표 한 줄. 멈춘 결과, 정확도, 구간, 세 실패 기준."""
    if df.empty:
        return {"n": 0}
    fail, stopped = failed(df), df[stop]
    answered = df[~stopped]
    cd, cl = errors(answered)
    book = ledger(stopped, fail)
    quiet = fail & ~df["out_of_range"] & (df["alpha"].abs() <= df["alpha_q"])
    return {
        "n": len(df), "answered_share": len(answered) / len(df),
        "answer_all": rate(fail), "answered": rate(fail[~stopped]),
        "ledger": book, "breakeven": breakeven(book), "random_p": random_p(stopped, fail),
        "beats_random": random_p(stopped, fail) < J["p_value"],
        "max_cd_rel_answered": float(cd.max()) if len(answered) else None,
        "max_cl_abs_answered": float(cl.max()) if len(answered) else None,
        "quiet_failures": int(quiet.sum()), "quiet_failures_saved": int((quiet & stopped).sum()),
        "other_criteria": {level: {"answer_all": rate(failed(df, level)), "answered": rate(failed(answered, level)),
                                   "ledger": ledger(stopped, failed(df, level))} for level in ("strict", "loose")},
        "accuracy": {m: accuracy(df[f"cl_{m}"], df[f"cd_{m}"], df) for m in ("M0", "M1", "M2", "M3")},
        "interval": coverage(df),
        "below_turbulent_flat_plate": int((df["cd_pred"] < 0.91 / np.log10(np.exp(df["ln_re"])) ** 2.58).sum()),
    }


def signal_rows(df, keep):
    """신호별로 같은 비율을 멈췄을 때 막은 실패 수. 멈춤은 전체에서 정하고 keep 행만 센다."""
    fail = failed(df)
    out = {}
    for name in [*signals.NAMES, "oracle"]:
        stop = top_fraction(df.assign(oracle=severity(df)), name, FROZEN["signals"]["stop_fraction"])
        saved, total = int((stop & fail)[keep].sum()), int(fail[keep].sum())
        ci = binomtest(saved, total).proportion_ci() if total else (0.0, 1.0)
        out[name] = {"stopped": int(stop[keep].sum()), "saved": saved, "failures": total,
                     "saved_share_95": [float(ci[0]), float(ci[1])]}
    n, total, stopped = int(keep.sum()), int(fail[keep].sum()), out["oracle"]["stopped"]
    chance = hypergeom(n, total, stopped)
    out["random"] = {"stopped": stopped, "saved": float(chance.mean()), "failures": total,
                     "saved_95": [int(v) for v in chance.interval(0.95)]}
    return out


def curves(df, fractions=np.linspace(0, 0.9, 91)):
    """그림 2. 멈춘 비율마다 답한 건의 실패율."""
    fail, df = failed(df), df.assign(oracle=severity(df))
    out = {"fraction": [float(f) for f in fractions], "random": [float(fail.mean())] * len(fractions)}
    for name in [*signals.NAMES, "oracle"]:
        out[name] = [float(fail[~top_fraction(df, name, f)].mean()) for f in fractions]
    return out


def groups(df, dev):
    """모든 표에 넣는 네 줄."""
    return {"all": pd.Series(True, df.index), "without_target": ~splits.is_target(df),
            "outside_dev": ~df["name"].isin(dev), "without_doubtful": ~doubtful(df)}


def report(df, dev):
    """한 층의 전체 성적."""
    rows = groups(df, dev)
    stop_j, stop_alpha = (top_fraction(df, s, FROZEN["signals"]["stop_fraction"]) for s in ("s_j", "s_alpha"))
    return {
        "rows": {k: summary(df[keep]) for k, keep in rows.items()},
        "signals": {k: signal_rows(df, keep) for k, keep in rows.items()},
        "j_against_alpha": j_against_alpha(stop_j, stop_alpha, failed(df), splits.is_target(df)),
    }
