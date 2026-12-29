# 고정 설정(config/frozen.json)과 저장소 경로를 한 곳에서 읽어 오는 패키지 입구
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FROZEN_PATH = ROOT / "config" / "frozen.json"
FROZEN = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
