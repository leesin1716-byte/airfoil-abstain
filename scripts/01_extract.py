# zip 에서 한 건씩 읽어 표면 적분, 형상 대조, NeuralFoil 값을 data_raw/extract 에 저장하는 스크립트
"""다시 실행하면 끝난 건은 건너뛴다. 화면에는 건수와 시간만 내고 계수는 내지 않는다.

  python -X utf8 scripts/01_extract.py [건수]
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"  # 작업 5개가 각각 한 코어만 쓰게 한다

import json
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import neuralfoil as nf
import numpy as np

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from abstain import forces, shape

RAW = ROOT / "data_raw"
OUT = RAW / "extract"
FINE = (1 - np.cos(np.linspace(0, np.pi, 4001))) / 2


def surface_distance(xy, digits):
    """격자 표면 점에서 형상식 곡선까지의 최대 거리(코드 비율)."""
    xu, zu, xl, zl = shape.surface(digits, FINE)
    curve = np.concatenate([np.stack([xu, zu], 1)[::-1], np.stack([xl, zl], 1)[1:]])
    a, d = curve[:-1], np.diff(curve, axis=0)
    worst = 0.0
    for p in xy:
        s = np.clip(((p - a) * d).sum(1) / (d * d).sum(1), 0, 1)
        worst = max(worst, np.hypot(*(p - a - s[:, None] * d).T).min())
    return worst


def neuralfoil(xy, alpha, re):
    out = {}
    for tag, n_crit in (("nf", 0), ("nf9", 9)):
        r = nf.get_aero_from_coordinates(xy, alpha, re, n_crit=n_crit, xtr_upper=1, xtr_lower=1,
                                         mach=0, model_size="xlarge")
        out |= {f"{tag}_cl": r["CL"], f"{tag}_cd": r["CD"], f"{tag}_conf": r["analysis_confidence"]}
    del out["nf9_conf"]
    return out


def extract(name):
    u, alpha, digits = shape.parse_name(name)
    with zipfile.ZipFile(RAW / "Dataset.zip") as z:
        grid, foil = forces.read_case(z, name, OUT)
    xy, pc, uc, center, node = forces.wall_data(grid, foil)
    row = {"name": name, "u": u, "re": u / forces.NU, "alpha": alpha}
    row |= forces.integrate(xy, pc, uc, center, u, alpha) | forces.separation(xy, pc, uc)
    row["wall_u"] = np.abs(np.asarray(grid.point_data["U"])[node]).max()
    row["u_max"] = np.linalg.norm(grid.cell_data["U"], axis=1).max()
    row["surf_dist"] = surface_distance(xy, digits)
    row |= neuralfoil(xy, alpha, row["re"])
    row = {k: v if isinstance(v, str) else float(v) for k, v in row.items()}
    part = OUT / f"{name}.part"
    part.write_text(json.dumps(row), encoding="utf-8")
    part.replace(OUT / f"{name}.json")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    names = sorted({n for group in manifest.values() for n in group})
    assert len(names) == 1000
    todo = [n for n in names if not (OUT / f"{n}.json").exists()]
    todo = todo[:int(sys.argv[1])] if len(sys.argv) > 1 else todo
    t0 = time.time()
    with ProcessPoolExecutor(5) as pool:
        for k, _ in enumerate(pool.map(extract, todo), 1):
            if k % 50 == 0 or k == len(todo):
                print(f"{k}/{len(todo)}  {time.time() - t0:.0f}초", flush=True)
