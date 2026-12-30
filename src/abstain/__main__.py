# 명령줄 입구. 한 조건을 묻는 predict 와 후보 파일을 거르는 screen
import argparse
import sys

import numpy as np
import pandas as pd

from abstain import fitted, rule, shape


def prepare():
    """1,000건 전체를 학습해 둔 주 모델과 보류 규칙의 임계값. scripts/06_export_web.py 가 만든다."""
    return fitted.load()


def read_airfoil(name):
    """이름을 숫자로 바꾼다. 학습 자료에 없는 모양이면 ValueError."""
    digits = shape.naca_digits(name)
    if len(digits) == 4 and digits[2] == 1:
        raise ValueError(f"NACA {name}은 셋째 숫자가 1인 5자리 익형이다. 이 이름의 실제 모양은 학습 자료에 없다.")
    if len(digits) == 3 and digits[0] > 0 and digits[1] == 0:
        raise ValueError(f"NACA {name}은 캠버 위치가 0이라 모양이 정해지지 않는다.")
    shape.camber_line(digits, 0.5)
    return digits


def judge_rows(rows):
    """naca, alpha, re 열을 가진 표 -> 판정, 이유, cl, cd, j. 예측을 보류한 건의 계수는 비운다."""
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
        "판정": np.where(got["stop"], "예측 보류", "예측 제공"),
        # rule.py 는 결과를 낼 때 고정한 코드라 그대로 두고, 보여 줄 때만 보고서의 용어로 바꾼다
        "이유": got["reason"].str.replace(r"앞전 하중 J(\(.+?\))가 문턱(\(.+?\))보다 크다\. .+?멀다\.", r"앞전 하중 지수 J\1가 임계값\2을 넘는다.", regex=True),
        "cl": pred["cl"].where(~got["stop"].astype(bool)), "cd": pred["cd"].where(~got["stop"].astype(bool)), "J": got["j"],
    }, index=rows.index)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m abstain", description="익형의 양력과 항력을 예측하고, 크게 틀릴 수 있는 조건에서는 예측을 보류한다")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("predict", help="한 조건의 양력·항력계수")
    p.add_argument("--naca", required=True, help="NACA 4자리나 5자리 숫자")
    p.add_argument("--alpha", required=True, help="받음각(도)")
    p.add_argument("--re", required=True, help="레이놀즈수")
    s = sub.add_parser("screen", help="naca, alpha, re 열을 가진 CSV 의 조건을 한꺼번에 판정한다")
    s.add_argument("input")
    s.add_argument("-o", "--output", required=True)
    args = parser.parse_args(argv)

    if args.command == "predict":
        row = judge_rows(pd.DataFrame([{"naca": args.naca, "alpha": args.alpha, "re": args.re}])).iloc[0]
        if row["판정"] == "예측 제공":
            print(f"예측 제공. CL {row['cl']:.4f}, CD {row['cd']:.5f}")
        else:
            reason = row["이유"]
            for end, link in (("넘는다.", "넘어"), ("밖이다.", "밖이어서"), ("아니다.", "아니어서")):  # 입력을 읽지 못한 사유에는 붙이지 않는다
                if reason.endswith(end):
                    reason = f"{reason.removesuffix(end)}{link} 같은 조건의 RANS 해석이 필요하다."
            print(f"예측 보류. {reason}")
        return
    rows = pd.read_csv(args.input, dtype={"naca": str}, encoding="utf-8-sig")
    if not {"naca", "alpha", "re"} <= set(rows.columns):
        sys.exit("CSV 에 naca, alpha, re 열이 있어야 한다.")
    out = judge_rows(rows)
    pd.concat([rows, out], axis=1).to_csv(args.output, index=False, encoding="utf-8-sig")
    held = (out["판정"] == "예측 보류").sum()
    print(f"예측 제공 {len(out) - held}건, 예측 보류 {held}건. {args.output}")


if __name__ == "__main__":
    main()
