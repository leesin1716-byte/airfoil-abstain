# 익형 이름 해석, 캠버선, 특징, J 를 설계 2-2·2-3절 값으로 확인하는 시험
import numpy as np
import pytest

from abstain import shape

X = np.linspace(0, 1, 501)


def test_2412_thin_airfoil_angles():
    f = shape.features(shape.naca_digits("2412"), alpha=4, re=4e6)
    assert f["alpha_i"] == pytest.approx(0.257, abs=5e-4)
    assert f["alpha_l0"] == pytest.approx(-2.077, abs=5e-4)
    assert (f["camber"], f["camber_x"], f["t"]) == pytest.approx((0.02, 0.4, 0.12))
    assert f["ln_re"] == pytest.approx(np.log(4e6))


def test_parse_name():
    u, alpha, digits = shape.parse_name("airFoil2D_SST_54.567_-4.146_1.985_6.416_1.0_6.25")
    assert (u, alpha, digits) == (54.567, -4.146, (1.985, 6.416, 1.0, 6.25))
    f = shape.name_features("airFoil2D_SST_54.567_-4.146_1.985_6.416_1.0_6.25")
    assert f["ln_re"] == pytest.approx(np.log(54.567 / 1.56e-5))


def test_naca_digits():
    assert shape.naca_digits("0012") == (0, 0, 12)
    assert shape.naca_digits("23012") == (2, 3, 0, 12)
    for bad in ("241", "24a2", "", "2.12", "241212", "23212"):
        with pytest.raises(ValueError):
            shape.naca_digits(bad)


def test_p0_has_no_camber_nor_slope():
    z, slope = shape.camber_line((5.0, 0.0, 12.0), X)
    assert not z.any() and not slope.any()
    a = shape.features((5.0, 0.0, 12.0), 3, 4e6)
    b = shape.features((0.0, 0.0, 12.0), 3, 4e6)
    assert a == b
    assert (a["camber"], a["camber_x"], a["alpha_i"], a["alpha_l0"]) == (0, 0.4, 0, 0)


@pytest.mark.parametrize("lp", [(2.0, 3.0), (1.742, 3.249), (0.67, 7.9)])
def test_q_does_not_matter(lp):
    assert shape.features((*lp, 0.0, 12.0), 3, 4e6) == shape.features((*lp, 1.0, 12.0), 3, 4e6)


def test_five_digit_against_published_230():
    # 230 캠버선의 공표값은 m=0.2025, k1=15.957. 최대 캠버 위치 0.15
    m = 0.2025
    z, _ = shape.camber_line((2, 3, 0, 12), X)
    want = np.where(X < m, X**3 - 3 * m * X**2 + m**2 * (3 - m) * X, m**3 * (1 - X)) * 15.957 / 6
    assert np.abs(z - want).max() < 2e-5
    f = shape.features((2, 3, 0, 12), 0, 4e6)
    assert f["camber_x"] == pytest.approx(0.15)
    assert f["camber"] == pytest.approx(z.max(), abs=1e-6)


@pytest.mark.parametrize("digits", [(2, 4, 12), (6.2, 2.1, 9), (1.7, 3.2, 0, 8), (3.9, 7.8, 1, 15)])
def test_slope_is_derivative_and_l0_negative(digits):
    z, slope = shape.camber_line(digits, X)
    assert np.abs(np.gradient(z, X)[2:-2] - slope[2:-2]).max() < 2e-3
    f = shape.features(digits, 0, 4e6)
    assert f["alpha_l0"] < 0
    x = np.linspace(0, 1, 20001)
    z, _ = shape.camber_line(digits, x)
    assert f["camber"] == pytest.approx(z.max(), abs=1e-8)
    assert f["camber_x"] == pytest.approx(x[z.argmax()], abs=1e-4)


def test_surface():
    xu, zu, xl, zl = shape.surface((0, 0, 12), X)
    assert np.allclose(zu, -zl) and np.allclose(xu, X)
    assert 2 * zu.max() == pytest.approx(0.12, abs=2e-4)
    assert abs(zu[-1]) < 1e-10


def test_leading_edge_load():
    f = shape.features((2, 4, 12), 4, 4e6)
    assert shape.leading_edge_load(f) == pytest.approx(np.radians(4 - f["alpha_i"]) / 0.12)
    low = shape.features((2, 4, 12), -4, 4e6)
    assert shape.leading_edge_load(low) > shape.leading_edge_load(f)
