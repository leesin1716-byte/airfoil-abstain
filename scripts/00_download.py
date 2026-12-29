# AirfRANS 전처리본(10.0GB)을 받고 크기, 폴더 수, 분할 파일의 해시를 확인하는 스크립트
import hashlib
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
URL = "https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip"
ZIP = ROOT / "data_raw" / "Dataset.zip"
SIZE = 10_029_067_577
MANIFEST_SHA256 = "3d1320005bcf3d94df80df2bf8338dd6ce6d394c6beafa14849b4ce1de7def13"

if __name__ == "__main__":
    if not ZIP.exists() or ZIP.stat().st_size < SIZE:  # 끊긴 곳부터 이어 받는다
        ZIP.parent.mkdir(exist_ok=True)
        subprocess.run(["curl", "-fL", "-C", "-", "--retry", "5", "-o", str(ZIP), URL], check=True)
    assert ZIP.stat().st_size == SIZE, f"크기가 다르다: {ZIP.stat().st_size}"

    with zipfile.ZipFile(ZIP) as z:
        files = set(z.namelist())
        manifest = z.read("Dataset/manifest.json")
    cases = {f.split("/")[1] for f in files if f.startswith("Dataset/airFoil2D")}
    assert len(cases) == 1000, f"폴더 수가 다르다: {len(cases)}"
    for c in cases:
        assert {f"Dataset/{c}/{c}_{p}" for p in ("internal.vtu", "aerofoil.vtp")} <= files, c
    assert hashlib.sha256(manifest).hexdigest() == MANIFEST_SHA256, "manifest 해시가 다르다"
    (ROOT / "data" / "manifest.json").write_bytes(manifest)
    print(f"확인 끝. {SIZE:,}바이트, 폴더 {len(cases)}개, manifest 해시 일치")
