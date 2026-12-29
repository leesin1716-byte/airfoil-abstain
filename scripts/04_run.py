# 고정한 규칙과 기준으로 네 층(주 시험, 흔들림, 공식 분할, 범위 밖)을 한 번에 돌리는 스크립트
"""커밋하지 않은 변경이 있으면 멈춘다. 중간에 끊기면 다시 실행해 이어서 한다.

  python -X utf8 scripts/04_run.py                       처음 결과. results/ 에 쓴다
  python -X utf8 scripts/04_run.py --posthoc 고친_이유    오류를 고친 뒤. results/posthoc_고친_이유/ 에 쓴다
"""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")  # 작업마다 한 코어만 쓴다

import argparse
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from abstain import FROZEN, FROZEN_PATH, ROOT, judge, models, rule, shape, signals, splits

WORKERS = 5
TRUTH = ["name", "cl", "cd", "source", "cl_int", "cd_int", "cd_ptp2000", "u_max"]


def predict_split(train, test, main, init=None):
    """학습 몫으로만 모델, 신호, 문턱, 구간을 정해 시험 몫의 입력에 적용한다. 정답은 돌려주지 않는다."""
    x = splits.blind(test)
    pred = {kind: models.Model(kind, init if kind == "M2" else None).fit(train).predict(x) for kind in ("M0", "M1", "M2", "M3")}
    best = pred[main]
    width = models.interval_width(main, train, init if main == "M2" else None)
    limits = rule.fit_limits(train)
    out = x.assign(
        **{f"{c}_{kind}": p[c] for kind, p in pred.items() for c in ("cl", "cd")},
        cl_pred=best["cl"], cd_pred=best["cd"], width_cl=width["cl"], width_ln_cd=width["ln_cd"],
        cl_low=best["cl"] - width["cl"], cl_high=best["cl"] + width["cl"],
        cd_low=best["cd"] * np.exp(-width["ln_cd"]), cd_high=best["cd"] * np.exp(width["ln_cd"]),
        j_limit=limits["j"], alpha_q=train["alpha"].abs().quantile(FROZEN["judge"]["quiet_alpha_quantile"]),
        stop_no_box=rule.decide(x, best["cd"], limits, box=False)["stop"],
    )
    return pd.concat([out, rule.decide(x, best["cd"], limits), signals.compute(train, x, best, pred["M2"], pred["M3"])], axis=1)


def split_list(table, manifest):
    """(층, 시드, 겹, 학습 이름, 시험 이름) 목록."""
    first, *rest = FROZEN["cv"]["seeds"]
    names = table["name"].tolist()
    out = [("main" if s == first else "repeat", s, k, *fold) for s in (first, *rest) for k, fold in enumerate(splits.kfold(names, s))]
    out.append(("full", 0, 0, manifest["full_train"], manifest["full_test"]))
    return out + [(d, 0, 0, train, test) for d, train, test in splits.shifts(manifest)]


def _job(args):
    (layer, seed, fold, train, test), table, main, init, cache = args
    path = cache / f"{layer}_{seed}_{fold}.csv"
    if not path.exists():
        got = predict_split(splits.pick(table, train), splits.pick(table, test), main, init)
        got.insert(0, "layer", layer)
        got.insert(1, "seed", seed)
        got.insert(2, "fold", fold)
        got.to_csv(path.with_suffix(".part"), index=False)
        path.with_suffix(".part").replace(path)
    return path


def read_predictions(path):
    df = pd.read_csv(path)
    return df.assign(reason=df["reason"].fillna(""))


def symmetry(model):
    """대칭 익형에서 CL(0), CL 홀대칭, CD 짝대칭이 어긋난 최댓값. 합격 시험이 아니다."""
    worst = {"cl_zero": 0.0, "cl_odd": 0.0, "cd_even_rel": 0.0}
    for t in (6, 12, 18):
        x = pd.DataFrame([shape.features((0, 0, t), a, 4e6) for a in (0, 4, -4)])
        p = model.predict(x)
        cl, cd = p["cl"].abs().iloc[0], p["cd"]
        got = {"cl_zero": cl, "cl_odd": abs(p["cl"][1] + p["cl"][2]), "cd_even_rel": abs(cd[1] / cd[2] - 1)}
        worst = {k: max(worst[k], float(got[k])) for k in worst}
    return worst


def make_report(df, dev):
    by = {layer: part.reset_index(drop=True) for layer, part in df.groupby("layer")}
    main = judge.report(by["main"], dev)
    shifts = {
        d: {box: {k: judge.summary(by[d][keep], stop) for k, keep in judge.groups(by[d], dev).items()}
            for box, stop in (("box_off", "stop_no_box"), ("box_on", "stop"))}
        for d in ("re_low", "re_high", "aoa_low", "aoa_high")
    }
    row = main["rows"]["all"]
    return {
        "verdicts": {
            "1": row["answer_all"]["verdict"], "2": row["answered"]["verdict"],
            "3": "무작위보다 낫다" if row["beats_random"] else "무작위보다 낫다고 확인하지 못했다",
            "4": main["j_against_alpha"]["verdict"],
            "5": {d: s["box_off"]["all"]["answered"]["verdict"] for d, s in shifts.items()},
        },
        "main": main,
        "curves": judge.curves(by["main"]),
        "repeats": {str(s): {k: judge.summary(part)[k] for k in ("answer_all", "answered", "ledger", "quiet_failures")}
                    for s, part in by["repeat"].groupby("seed")},
        "full": judge.report(by["full"], dev),
        "shifts": shifts,
    }


def run(table, manifest, main, init, out, cache, workers=WORKERS):
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    table = table.sort_values("name", ignore_index=True)
    jobs = [(s, table, main, init, cache) for s in split_list(table, manifest)]
    if workers == 1:
        paths = [_job(j) for j in jobs]
    else:
        paths = []
        with ProcessPoolExecutor(workers) as pool:
            for path in pool.map(_job, jobs):
                paths.append(path)
                print(f"{len(paths)}/{len(jobs)} {path.stem}", flush=True)
    df = pd.concat([read_predictions(p) for p in paths]).merge(table[TRUTH], on="name", validate="many_to_one")
    df.to_csv(out / "predictions.csv", index=False, float_format="%.10g", lineterminator="\n")
    report = make_report(read_predictions(out / "predictions.csv"), splits.dev_names(manifest))
    report["symmetry"] = symmetry(models.Model(main, init if main == "M2" else None).fit(table))
    for row in report["main"]["rows"].values():
        assert sum(row["ledger"].values()) == row["n"]
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def clean_commit(root):
    """커밋하지 않은 변경이 없을 때만 커밋 번호를 돌려준다."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True, encoding="utf-8").stdout.strip()

    if git("status", "--porcelain"):
        sys.exit("커밋하지 않은 변경이 있다. 먼저 커밋한다.")
    return git("rev-parse", "HEAD")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--posthoc", help="처음 결과 뒤에 고친 이유. 폴더 이름에 쓴다")
    posthoc = parser.parse_args().posthoc
    commit = clean_commit(ROOT)
    if not FROZEN["main_model"]:
        sys.exit("주 모델이 비어 있다. scripts/03_develop.py 를 먼저 돌리고 커밋한다.")
    versions = {k: version(k) for k in FROZEN["versions"]}
    if versions != FROZEN["versions"]:
        sys.exit(f"고정한 버전과 다르다: {versions}")
    out = ROOT / "results" / f"posthoc_{posthoc}" if posthoc else ROOT / "results"
    if (out / "run.json").exists():
        sys.exit(f"{out} 에 이미 결과가 있다. 처음 결과는 지우지 않는다.")
    hashes = {k: hashlib.sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
              for k, p in (("frozen", FROZEN_PATH), ("coefficients", splits.TABLE_PATH), ("manifest", splits.MANIFEST_PATH))}
    data = splits.load_table()
    assert len(data) == 1000
    run(data, splits.load_manifest(), FROZEN["main_model"], FROZEN["m2_init"], out, ROOT / "data_raw" / "run_cache" / commit)
    info = {"commit": commit, "sha256": hashes, "versions": versions, "python": sys.version.split()[0],
            "finished": datetime.now().isoformat(timespec="seconds"), "posthoc": posthoc}
    (out / "run.json").write_text(json.dumps(info, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print("끝. 결과는", out)
