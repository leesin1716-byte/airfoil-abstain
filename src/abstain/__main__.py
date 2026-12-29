# 명령줄 입구. 한 조건을 묻는 predict 와 후보 파일을 거르는 screen
import argparse
import sys

import numpy as np
import pandas as pd

from abstain import FROZEN, models, rule, shape, splits


def prepare():
    """1000건 전부로 주 모델과 규칙의 범위를 맞춘다."""
    if not FROZEN["main_model"]:
        sys.exit("주 모델이 아직 정해지지 않았다.")
    table = splits.load_table()
    return models.Model(FROZEN["main_model"], FROZEN["m2_init"]).fit(table), rule.fit_limits(table)


def read_airfoil(name):
    """이름을 숫자로 바꾼다. 학습 자료에 없는 모양이면 ValueError."""
    digits = shape.naca_digits(name)
    if len(digits) == 4 and digits[2] == 1:
        raise ValueError(f"NACA {name}은 반사 캠버 익형이다. 학습 자료에는 이 모양이 없다.")
    if len(digits) == 3 and digits[0] > 0 and digits[1] == 0:
        raise ValueError(f"NACA {name}은 캠버 위치가 0이라 모양이 정해지지 않는다.")
    shape.camber_line(digits, 0.5)
    return digits


def judge_rows(rows):
    """naca, alpha, re 열을 가진 표 -> 판정, 이유, cl, cd, j. 멈춘 건의 계수는 비운다."""
    model, limits = prepare()
    alpha = pd.to_numeric(rows["alpha"], errors="coerce")
    re = pd.to_numeric(rows["re"], errors="coerce")
    features, unread = [], {}
    for i, name in rows["naca"].fillna("").items():
        try:
            digits = read_airfoil(str(name).strip())
        except ValueError as e:
            digits, unread[i] = (0, 0, 12), str(e)
        features.append(shape.features(digits, alpha[i], re[i] if re[i] > 0 else np.nan))
    features = pd.DataFrame(features, index=rows.index)
    pred = model.predict(features)
    got = rule.decide(features, pred["cd"], limits)
    for i, text in unread.items():
        got.loc[i, ["stop", "reason", "j"]] = [True, text, np.nan]
    return pd.DataFrame({
        "판정": np.where(got["stop"], "멈춤", "답함"), "이유": got["reason"],
        "cl": pred["cl"].where(~got["stop"].astype(bool)), "cd": pred["cd"].where(~got["stop"].astype(bool)), "J": got["j"],
    }, index=rows.index)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m abstain", description="모르면 멈추는 익형 해석 AI")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="한 조건의 양력·항력계수")
    p.add_argument("--naca", required=True, help="NACA 4자리나 5자리 숫자")
    p.add_argument("--alpha", required=True, help="받음각(도)")
    p.add_argument("--re", required=True, help="레이놀즈수")
    s = sub.add_parser("screen", help="naca, alpha, re 열을 가진 CSV 를 거른다")
    s.add_argument("input")
    s.add_argument("-o", "--output", required=True)
    args = parser.parse_args(argv)

    if args.command == "predict":
        row = judge_rows(pd.DataFrame([{"naca": args.naca, "alpha": args.alpha, "re": args.re}])).iloc[0]
        if row["판정"] == "답함":
            print(f"답함. CL {row['cl']:.4f}, CD {row['cd']:.5f}")
        else:
            print(f"멈춤. {row['이유']} 같은 조건의 RANS 해석이 필요하다.")
        return
    rows = pd.read_csv(args.input, dtype={"naca": str}, encoding="utf-8-sig")
    if not {"naca", "alpha", "re"} <= set(rows.columns):
        sys.exit("CSV 에 naca, alpha, re 열이 있어야 한다.")
    out = judge_rows(rows)
    pd.concat([rows, out], axis=1).to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"답함 {(out['판정'] == '답함').sum()}건, 멈춤 {(out['판정'] == '멈춤').sum()}건. {args.output}")


if __name__ == "__main__":
    main()
