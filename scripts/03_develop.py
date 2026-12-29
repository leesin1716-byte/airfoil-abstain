# 개발 327건의 교차검증으로 주 모델을 고르고 config/frozen.json 에 적는 스크립트
"""python -X utf8 scripts/03_develop.py"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "6")

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from abstain import FROZEN, FROZEN_PATH, models, splits


def choose(m1, m2):
    """M2 의 오차가 M1 보다 10% 이상 작을 때만 M2."""
    return "M2" if m2 <= (1 - FROZEN["main_model_min_gain"]) * m1 else "M1"


def develop(table):
    mae = {}
    for kind in ("M1", "M2"):
        pred = models.cross_predict(kind, table, seed=0)
        mae[kind] = float(np.abs(np.log(pred["cd"] / table["cd"])).mean())
    return {"main_model": choose(mae["M1"], mae["M2"]), "m2_init": models.Model("M2").fit(table).gp_init(),
            "develop": {"n": len(table), "metric": "ln CD 평균 절대오차, 5겹, 시드 0", **mae}}


if __name__ == "__main__":
    if FROZEN["main_model"]:
        sys.exit("주 모델이 이미 고정돼 있다. 다시 고르지 않는다.")
    names = splits.dev_names(splits.load_manifest())
    assert len(names) == 327
    chosen = develop(splits.pick(splits.load_table(), names))
    FROZEN_PATH.write_text(json.dumps(FROZEN | chosen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(chosen["main_model"], chosen["develop"])
