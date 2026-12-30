# 원본 OpenFOAM zip(71GB)에서 솔버 힘 기록만 HTTP Range 로 받고, 직접 적분과 대조해 data/coefficients.csv 를 만드는 스크립트
"""다시 실행하면 이미 받은 건은 건너뛴다. 동시 연결은 2개로 제한한다.
화면에는 합격 건수만 낸다. 계수 분포는 보지 않는다.

  python -X utf8 scripts/02_solver.py [건수]
"""
import gzip
import io
import json
import struct
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

URL = "https://data.isir.upmc.fr/extrality/NeurIPS_2022/OF_dataset.zip"
TAIL = "/postProcessing/forceCoeffs1/0/coefficient.dat"
ROOT = Path(__file__).parents[1]
OUT = ROOT / "data_raw" / "solver"
COLUMNS = ("name u re alpha cl cd source cl_int cd_int cdp_int cdv_int cd_ptp2000 iters u_max cp_min "
           "sep_upper sep_lower surf_dist flags nf_cl nf_cd nf_conf nf9_cl nf9_cd").split()
session = requests.Session()


def fetch(start, size):
    """[start, start+size) 바이트를 받는다. 실패하면 간격을 늘려 다섯 번까지 다시 한다."""
    for attempt in range(5):
        try:
            r = session.get(URL, headers={"Range": f"bytes={start}-{start + size - 1}"}, timeout=120)
            r.raise_for_status()
            if r.status_code == 206 and len(r.content) == size:
                return r.content
        except requests.RequestException as e:
            print("다시 시도", e)
        time.sleep(5 * 2**attempt)
    raise RuntimeError(f"받지 못함 {start}+{size}")


class RangeFile(io.RawIOBase):
    """zipfile 이 목차를 읽을 만큼의 파일 흉내."""

    def __init__(self):
        self.size, self.pos = int(session.head(URL, timeout=60).headers["Content-Length"]), 0

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        data = fetch(self.pos, n) if n else b""
        self.pos += n
        return data


def index():
    """이름 -> (헤더 위치, 압축 크기, 원래 크기, crc). 목차는 한 번만 받아 저장한다."""
    cache = OUT / "_index.tsv"
    if not cache.exists():
        rows = [i for i in zipfile.ZipFile(RangeFile()).infolist() if i.filename.endswith(TAIL)]
        assert all(i.compress_type == zipfile.ZIP_DEFLATED for i in rows)
        cache.write_text("".join(
            f"{i.filename.split('/')[1]}\t{i.header_offset}\t{i.compress_size}\t{i.file_size}\t{i.CRC}\n"
            for i in rows), encoding="utf-8")
    lines = [s.split("\t") for s in cache.read_text(encoding="utf-8").splitlines()]
    return {s[0]: tuple(map(int, s[1:])) for s in lines}


def download(name, offset, csize, fsize, crc):
    head = 30 + len(f"OF_dataset/{name}{TAIL}") + 256  # 지역 헤더의 덧붙은 칸까지 한 번에 받는다
    raw = fetch(offset, head + csize)
    assert raw[:4] == b"PK\x03\x04"
    start = 30 + sum(struct.unpack("<HH", raw[26:30]))
    text = zlib.decompress(raw[start:start + csize], -15)
    assert len(text) == fsize and zlib.crc32(text) == crc
    part = OUT / f"{name}.part"
    part.write_bytes(gzip.compress(text, 6))
    part.replace(OUT / f"{name}.dat.gz")


def history(name):
    """반복 횟수, CD, CL 세 열."""
    with gzip.open(OUT / f"{name}.dat.gz", "rt") as f:
        return np.loadtxt(f, usecols=(0, 1, 3))


def solver_row(name):
    if not (OUT / f"{name}.dat.gz").exists():
        return {"source": "integral"}
    h = history(name)
    return {"source": "solver", "iters": int(h[-1, 0]), "cd": h[-1, 1], "cl": h[-1, 2],
            "cd_ptp2000": np.ptp(h[-2000:, 1]) / abs(h[-1, 1])}


def table():
    """직접 적분값과 솔버 기록을 합친 1000행. flags 의 뜻은 docs/작업기록/context-notes.md 에 적는다."""
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "data_raw" / "extract").glob("*.json"))]
    df = pd.DataFrame([r | solver_row(r["name"]) for r in rows])
    assert len(df) == 1000 and set(df.name) == set(sum(json.loads((ROOT / "data" / "manifest.json").read_text()).values(), []))
    checks = {
        "mismatch": ((df.cd_int / df.cd - 1).abs() > 1e-3) | ((df.cl_int - df.cl).abs() > 1e-4),
        "unsteady": df.cd_ptp2000 > 0.01,
        "supersonic": df.u_max > 346,
        "shape": df.surf_dist > 1e-4,
        "wall": (df.closure > 1e-6) | (df.wall_u > 0),
        "stagnation": (df.cp_max - 1).abs() > 0.01,
    }
    df["flags"] = [";".join(k for k in checks if checks[k][i]) for i in df.index]
    solver = df.source == "solver"
    print(f"솔버 기록 {solver.sum()}건, 대조 합격 {(solver & ~checks['mismatch']).sum()}건")
    print(f"형상 거리 합격 {(~checks['shape']).sum()}건, 벽 검사 합격 {(~checks['wall']).sum()}건, "
          f"정체점 합격 {(~checks['stagnation']).sum()}건")
    df[["cd", "cl"]] = df[["cd", "cl"]].astype(float).where(solver, df[["cd_int", "cl_int"]].to_numpy())
    df[COLUMNS].to_csv(ROOT / "data" / "coefficients.csv", index=False, float_format="%.9g", lineterminator="\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    entries = index()
    print("기록이 있는 건", len(entries), "압축 합(MB)", sum(e[1] for e in entries.values()) // 10**6)
    todo = [n for n in sorted(entries) if not (OUT / f"{n}.dat.gz").exists()]
    todo = todo[:int(sys.argv[1])] if len(sys.argv) > 1 else todo
    t0 = time.time()
    with ThreadPoolExecutor(2) as pool:
        for k, _ in enumerate(pool.map(lambda n: download(n, *entries[n]), todo), 1):
            if k % 50 == 0 or k == len(todo):
                print(f"{k}/{len(todo)}  {time.time() - t0:.0f}초", flush=True)
    if len(sys.argv) == 1:
        table()
