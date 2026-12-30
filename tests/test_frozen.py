# config/frozen.json 의 값이 설계 문서에 적은 숫자와 같은지 직접 견주는 시험
from abstain import FROZEN


def test_frozen_values_match_the_design():
    f = FROZEN
    assert f["nu"] == 1.56e-5
    assert f["features"] == ["alpha", "ln_re", "t", "camber", "camber_x", "alpha_i", "alpha_l0"]
    assert f["symmetric_camber_x"] == 0.4
    assert f["rule"] == {"range_features": ["alpha", "ln_re", "t", "camber", "camber_x"], "j_quantile": 0.8, "laminar_floor": 1.328}
    assert f["signals"] == {"stop_fraction": 0.2, "neighbors": 5, "scale_ln_cd": 0.05, "scale_cl": 0.03}
    assert f["failure"] == {"main": {"cd_rel": 0.05, "cl_abs": 0.03}, "strict": {"cd_rel": 0.02, "cl_abs": 0.01}, "loose": {"cd_rel": 0.1, "cl_abs": 0.05}}
    assert f["judge"] == {"max_failure_rate": 0.05, "confidence": 0.95, "p_value": 0.05, "min_failures_for_mcnemar": 20,
                          "min_answered": 59, "quiet_alpha_quantile": 0.8}
    assert f["doubtful"] == {"cd_ptp_rel": 0.01, "u_max": 346, "cd_rel": 0.001, "cl_abs": 0.0001}
    assert f["target_cases"] == {"t_below": 0.065, "alpha_below": -3.5}
    assert f["cv"] == {"folds": 5, "seeds": [0, 1, 2, 3, 4], "inner_seed": 0, "interval_level": 0.9}
    assert f["neuralfoil"] == {"version": "0.4.10", "model_size": "xlarge", "n_crit": 0, "xtr": 1, "mach": 0}
    assert f["main_model_min_gain"] == 0.1


def test_main_model_follows_from_the_develop_numbers():
    d = FROZEN["develop"]
    assert d["n"] == 327 and d["M2"] <= 0.9 * d["M1"] and FROZEN["main_model"] == "M2"
