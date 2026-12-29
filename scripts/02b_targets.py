# 겨냥한 13건의 수렴 이력, 표면 압력, 벽 흐름을 모아 상태표와 그림을 만드는 스크립트 (설계 14절 2단계)
"""CD·CL 값 자체와 예측 오차는 내지 않는다. 정답이 믿을 만한 해인지만 본다."""
import importlib
import sys
import tempfile
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from abstain import forces

history = importlib.import_module("02_solver").history


def reversed_spans(xy, along, stop, side):
    """벽 흐름이 거꾸로 가는 x/c 구간들. 정체점(stop)에서 뒷전 쪽으로 읽는다."""
    mid = (xy[1:, 0] + xy[:-1, 0]) / 2
    x, v = (mid[:stop][::-1], -along[:stop][::-1]) if side == "윗면" else (mid[stop:], along[stop:])
    back = np.concatenate([[0], (v < 0).astype(int), [0]])
    start, end = np.flatnonzero(np.diff(back) == 1), np.flatnonzero(np.diff(back) == -1) - 1
    return [(x[a], x[b]) for a, b in zip(start, end) if x[a] < 0.995]


if __name__ == "__main__":
    df = pd.read_csv(ROOT / "data" / "coefficients.csv")
    df["t"] = df.name.str.split("_").str[-1].astype(float)
    df = df[(df.t < 6.5) & (df.alpha < -3.5)].sort_values("t")
    assert len(df) == 13
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 7})
    fig, axes = plt.subplots(13, 2, figsize=(9, 26), layout="constrained")
    rows = []
    for (_, r), (left, right) in zip(df.iterrows(), axes):
        h = history(r["name"])
        assert (np.diff(h[:, 0]) == 1).all()  # 한 줄이 1회
        w = h[-2000:]
        half = h[len(h) // 2]
        with zipfile.ZipFile(ROOT / "data_raw" / "Dataset.zip") as z, tempfile.TemporaryDirectory() as tmp:
            xy, pc, uc, _, _ = forces.wall_data(*forces.read_case(z, r["name"], Path(tmp)))
        cp = pc / (0.5 * r.u**2)
        mid = (xy[1:] + xy[:-1]) / 2
        stop, along = forces.stagnation(xy, pc, uc)
        low = np.argmin(cp)
        spans = {s: reversed_spans(xy, along, stop, s) for s in ("윗면", "아랫면")}
        text = {s: ", ".join(f"{a:.4f}~{b:.4f}" for a, b in v) or "없음" for s, v in spans.items()}
        rows.append(
            f"| `{r['name'][14:]}` | {r.t:.2f} | {r.alpha:.2f} | {r.re / 1e6:.2f} | {r.iters} "
            f"| {100 * np.ptp(w[:, 1]) / abs(h[-1, 1]):.4f} | {np.ptp(w[:, 2]):.1e} "
            f"| {100 * (h[-1, 1] / half[1] - 1):+.3f} | {cp[low]:.1f} ({'아랫면' if low >= stop else '윗면'} {mid[low, 0]:.4f}) "
            f"| {r.u_max:.0f} | {text['윗면']} | {text['아랫면']} | {'' if pd.isna(r['flags']) else r['flags']} |")
        left.plot(h[200:, 0], 100 * (h[200:, 1] / h[-1, 1] - 1), lw=.6, color="#1f4e79")
        left.set(ylim=(-5, 5), title=f"{r['name'][14:]}  CD 이력(마지막 값과의 차이 %)")
        right.plot(mid[:stop, 0], cp[:stop], lw=.8, color="#1f4e79", label="윗면")
        right.plot(mid[stop:, 0], cp[stop:], lw=.8, ls="--", color="#b5451c", label="아랫면")
        right.set(title="표면 Cp. 가로축은 x/c")
        right.set_xscale("function", functions=(lambda x: np.sqrt(np.clip(x, 0, None)), np.square))
        right.set_xlim(0, 1)
        right.invert_yaxis()
        right.legend(loc="lower right")
    fig.savefig(ROOT / "docs" / "겨냥한13건.png", dpi=80)
    print("| 이름 | 두께 % | 받음각 | Re(백만) | 반복 | 마지막 2000회 CD 변동 % | 같은 구간 CL 변동 | 절반 시점 대비 CD % "
          "| 최소 Cp (자리 x/c) | 최대 속도 m/s | 윗면 역류 x/c | 아랫면 역류 x/c | 표시 |")
    print("|" + "---|" * 13)
    print("\n".join(rows))
