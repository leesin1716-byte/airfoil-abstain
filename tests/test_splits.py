# 공식 분할 건수, 교집합, 교차검증 분할, 정답 가리기를 확인하는 시험
import numpy as np
import pytest

from abstain import ROOT, shape, splits

needs_manifest = pytest.mark.skipif(not splits.MANIFEST_PATH.exists(), reason="data/manifest.json 이 아직 없다")


@needs_manifest
def test_official_counts():
    m = splits.load_manifest()
    got = [len(m[k]) for k in ("full_train", "full_test", "reynolds_train", "reynolds_test", "aoa_train", "aoa_test")]
    assert got == [800, 200, 504, 496, 804, 196]
    dev = splits.dev_names(m)
    assert len(dev) == 327
    for task in ("full", "reynolds", "aoa"):
        assert not set(m[f"{task}_train"]) & set(m[f"{task}_test"])
        assert not set(dev) & set(m[f"{task}_test"])
    names = m["full_train"] + m["full_test"]
    f = shape.feature_table(names).assign(name=names)
    target = splits.is_target(f)
    assert target.sum() == 13
    assert not set(f.loc[target, "name"]) & set(dev)
    sizes = {d: len(test) for d, _, test in splits.shifts(m)}
    assert sizes == {"re_low": 254, "re_high": 242, "aoa_low": 111, "aoa_high": 85}
    listed = (ROOT / "docs" / "조사.md").read_text(encoding="utf-8")
    assert all(n.removeprefix("airFoil2D_SST_") in listed for n in f.loc[target, "name"])


def test_shifts_on_fake(manifest):
    parts = splits.shifts(manifest)
    assert [p[0] for p in parts] == ["re_low", "re_high", "aoa_low", "aoa_high"]
    assert set(parts[0][2]) | set(parts[1][2]) == set(manifest["reynolds_test"])
    assert set(parts[2][2]) | set(parts[3][2]) == set(manifest["aoa_test"])
    assert not set(parts[0][2]) & set(parts[1][2]) and not set(parts[2][2]) & set(parts[3][2])


def test_kfold():
    names = [f"n{i}" for i in range(1000)]
    folds = splits.kfold(names, seed=0)
    assert [len(test) for _, test in folds] == [200] * 5
    assert sorted(sum((test for _, test in folds), [])) == sorted(names)
    assert all(not set(train) & set(test) and len(train) == 800 for train, test in folds)
    assert folds == splits.kfold(names[::-1], seed=0)  # 표의 행 순서와 무관하다
    assert folds != splits.kfold(names, seed=1)


def test_blind_removes_every_answer(table):
    kept = set(splits.blind(table).columns)
    assert kept == {"name", *shape.FEATURES, "nf_cl", "nf_cd", "nf_conf"}


def test_load_table_rejects_bad_values(raw, tmp_path):
    for column, value in (("cd", 0.0), ("cl", np.nan), ("nf_cd", np.nan), ("alpha", 99.0)):
        bad = raw.copy()
        bad.loc[3, column] = value
        bad.to_csv(tmp_path / "bad.csv", index=False)
        with pytest.raises(ValueError):
            splits.load_table(tmp_path / "bad.csv")
    raw.iloc[[0, 0, 1]].to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(ValueError):
        splits.load_table(tmp_path / "bad.csv")
