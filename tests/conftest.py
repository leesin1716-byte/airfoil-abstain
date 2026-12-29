# 실제 계수표 없이 시험을 돌리기 위한 가짜 자료와, scripts 를 모듈로 불러오는 도구
import importlib.util
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import numpy as np
import pandas as pd
import pytest

from abstain import ROOT, shape, splits


def load_script(name):
    spec = importlib.util.spec_from_file_location("script_" + name[:2], ROOT / "scripts" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_names(n, seed=0):
    rng = np.random.default_rng(seed)
    names = []
    for i in range(n):
        u, a, t = rng.uniform(31.2, 93.6), rng.uniform(-5, 15), rng.uniform(5, 20)
        if i % 2:
            digits = [rng.uniform(0, 7), 0.0 if i % 8 == 1 else rng.uniform(1.5, 7)]
        else:
            digits = [rng.uniform(0, 4), rng.uniform(3, 8), float(i % 4 == 0)]
        names.append("airFoil2D_SST_" + "_".join(str(round(v, 3)) for v in [u, a, *digits, t]))
    return names


def fake_raw(n, seed=0):
    """설계 13절의 열을 가진 가짜 계수표. 값은 이론식에 앞전 하중 벌점과 잡음을 더해 지어냈다."""
    names = fake_names(n, seed)
    f = shape.feature_table(names)
    rng = np.random.default_rng(seed + 1)
    j = shape.leading_edge_load(f)
    cl = 0.105 * (f["alpha"] - f["alpha_l0"]) * (1 - 0.02 * j**2) + rng.normal(0, 0.003, n)
    cd = (0.0085 + 0.02 * f["t"] ** 2 + 0.0004 * j**3) * np.exp(-0.15 * (f["ln_re"] - 15)) * np.exp(rng.normal(0, 0.005, n))
    return pd.DataFrame({
        "name": names, "u": [shape.parse_name(x)[0] for x in names], "re": np.exp(f["ln_re"]), "alpha": f["alpha"],
        "cl": cl, "cd": cd, "source": "solver", "cl_int": cl, "cd_int": cd, "cdp_int": cd / 3, "cdv_int": cd / 1.5,
        "cd_ptp2000": 1e-4, "iters": 20000, "u_max": np.where(np.arange(n) % 50 == 0, 400.0, 150.0),
        "cp_min": -3.0, "sep_upper": 0, "sep_lower": 0, "surf_dist": 1e-6, "flags": "",
        "nf_cl": 0.97 * cl + rng.normal(0, 0.01, n), "nf_cd": cd * np.exp(rng.normal(0.02, 0.03, n)),
        "nf_conf": rng.uniform(0.8, 1, n), "nf9_cl": cl, "nf9_cd": 0.7 * cd,
    })


def fake_manifest(names):
    f = shape.feature_table(names)
    re, alpha, names = np.exp(f["ln_re"]) / 1e6, f["alpha"], np.array(names)
    mid_re, mid_a, full = re.between(3, 5), alpha.between(-2.5, 12.5), np.arange(len(names)) % 5 != 0
    return {
        "full_train": list(names[full]), "full_test": list(names[~full]),
        "reynolds_train": list(names[mid_re]), "reynolds_test": list(names[~mid_re]),
        "aoa_train": list(names[mid_a]), "aoa_test": list(names[~mid_a]),
    }


@pytest.fixture(scope="session")
def raw():
    return fake_raw(160)


@pytest.fixture(scope="session")
def table(raw, tmp_path_factory):
    path = tmp_path_factory.mktemp("data") / "coefficients.csv"
    raw.to_csv(path, index=False)
    return splits.load_table(path)


@pytest.fixture(scope="session")
def manifest(table):
    return fake_manifest(table["name"].tolist())
