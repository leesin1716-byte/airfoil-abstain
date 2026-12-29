# 익형 이름 해석, NACA 4·5자리 캠버선과 표면, 입력 특징 7개, 앞전 하중 J 를 계산하는 모듈
# 각도는 모두 도(degree), 길이는 코드로 나눈 값이다. J 를 계산할 때만 라디안으로 바꾼다.
import numpy as np
import pandas as pd
from scipy.optimize import brentq

from abstain import FROZEN

NU = FROZEN["nu"]
FEATURES = FROZEN["features"]
_THETA = (np.arange(2000) + 0.5) * np.pi / 2000  # 중점 적분용 각도


def parse_name(name):
    """AirfRANS 폴더 이름 -> (U, 받음각, 익형 숫자). 4자리는 (M, P, 두께), 5자리는 (L, P, Q, 두께)."""
    u, alpha, *digits = (float(v) for v in name.removeprefix("airFoil2D_SST_").split("_"))
    if len(digits) not in (3, 4):
        raise ValueError(f"익형 숫자가 3개나 4개가 아니다: {name}")
    return u, alpha, tuple(digits)


def naca_digits(text):
    """'2412' 나 '23012' 같은 이름 -> 익형 숫자."""
    if not (text.isascii() and text.isdigit() and len(text) in (4, 5)):
        raise ValueError(f"NACA 4자리나 5자리 숫자가 아니다: {text!r}")
    if len(text) == 5 and text[2] not in "01":
        raise ValueError(f"5자리 이름의 셋째 숫자는 0이나 1이어야 한다: {text!r}")
    return (*(int(c) for c in text[:-2]), int(text[-2:]))


def _five_digit(l, p):
    """5자리 캠버선의 경계 m 과 계수 k1. 최대 캠버 위치 p/20 = m(1-sqrt(m/3)), 설계 양력계수 0.15 l."""
    if not 0 < p / 20 < 1 - np.sqrt(1 / 3):
        raise ValueError(f"5자리 익형의 캠버 위치 숫자가 쓸 수 없는 값이다: {p}")
    m = brentq(lambda m: m * (1 - np.sqrt(m / 3)) - p / 20, 0, 1, xtol=1e-14)
    q = (3 * m - 7 * m**2 + 8 * m**3 - 4 * m**4) / np.sqrt(m * (1 - m)) - 1.5 * (1 - 2 * m) * (
        np.pi / 2 - np.arcsin(1 - 2 * m)
    )
    return m, 6 * 0.15 * l / q


def camber_line(digits, x):
    """캠버선 높이와 기울기. P=0 인 4자리는 둘 다 0, 5자리의 Q 는 모양을 바꾸지 않으므로 쓰지 않는다."""
    x = np.asarray(x, float)
    a, p = digits[:2]
    if a == 0 or (len(digits) == 3 and p == 0):
        return np.zeros_like(x), np.zeros_like(x)
    if len(digits) == 3:
        m, p = a / 100, p / 10
        if not 0 < p < 1:
            raise ValueError(f"4자리 익형의 캠버 위치 숫자가 쓸 수 없는 값이다: {digits[1]}")
        c = np.where(x < p, m / p**2, m / (1 - p) ** 2)
        return m - c * (x - p) ** 2, 2 * c * (p - x)
    m, k = _five_digit(a, p)
    front = x < m
    z = np.where(front, x**3 - 3 * m * x**2 + m**2 * (3 - m) * x, m**3 * (1 - x))
    slope = np.where(front, 3 * x**2 - 6 * m * x + m**2 * (3 - m), -(m**3))
    return k / 6 * z, k / 6 * slope


def surface(digits, x):
    """격자와 견줄 표면 좌표 (윗면 x, z, 아랫면 x, z). 두께는 캠버선에 수직으로 더하고 뒷전은 닫는다."""
    x = np.asarray(x, float)
    z, slope = camber_line(digits, x)
    if len(digits) == 3 and digits[1] == 0:
        slope = -2 * digits[0] / 100 * x  # 자료 생성 함수가 남긴 기울기. 표면에만 있고 특징에는 쓰지 않는다
    half = 5 * digits[-1] / 100 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    angle = np.arctan(slope)
    dx, dz = half * np.sin(angle), half * np.cos(angle)
    return x - dx, z + dz, x + dx, z - dz


def features(digits, alpha, re):
    """입력 특징 7개."""
    _, slope = camber_line(digits, (1 - np.cos(_THETA)) / 2)
    position = digits[1] / (10 if len(digits) == 3 else 20)
    camber = float(camber_line(digits, position)[0])
    return {
        "alpha": float(alpha),
        "ln_re": float(np.log(re)),
        "t": digits[-1] / 100,
        "camber": camber,
        "camber_x": position if camber else FROZEN["symmetric_camber_x"],
        "alpha_i": float(np.degrees(slope.mean())),
        "alpha_l0": float(-np.degrees((slope * (np.cos(_THETA) - 1)).mean())),
    }


def name_features(name):
    """AirfRANS 폴더 이름 하나의 입력 특징."""
    u, alpha, digits = parse_name(name)
    return features(digits, alpha, u / NU)


def feature_table(names):
    """이름 목록의 특징 표. 행 순서는 이름 순서와 같다."""
    return pd.DataFrame([name_features(n) for n in names], columns=FEATURES)


def leading_edge_load(f):
    """앞전 하중 J = |alpha - alpha_i|(라디안) / t. 특징 dict 와 표를 모두 받는다."""
    return np.radians(np.abs(f["alpha"] - f["alpha_i"])) / f["t"]
