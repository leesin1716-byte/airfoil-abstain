# 화면의 사진과 움직이는 그림, 결과보고서 PDF 를 창 없는 크로미움으로 만드는 스크립트
"""python -X utf8 scripts/07_report.py            셋 모두
python -X utf8 scripts/07_report.py 화면       docs/화면.png, docs/화면.gif
python -X utf8 scripts/07_report.py 보고서     docs/보고서.html 을 docs/보고서.pdf 로 인쇄

playwright 와 크로미움, ffmpeg 가 있어야 한다. 예측과 시험에는 쓰지 않으므로 requirements.txt 에 넣지 않았다.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).parents[1]
DOCS = ROOT / "docs"
WIDTH, FPS = 900, 15  # 움직이는 그림의 폭(px)과 초당 장수
# 초, 두께 %, 캠버 %, 캠버 위치 10%, 받음각 도, 레이놀즈수 백만. 사이는 매끄럽게 잇는다
SCENES = [(0.0, 12, 2, 4, 4, 4), (0.7, 12, 2, 4, 4, 4), (2.5, 12, 2, 4, 12, 4), (3.2, 12, 2, 4, 12, 4), (4.0, 12, 2, 4, 6, 4), (5.1, 6, 2, 4, 6, 4),
          (5.8, 6, 2, 4, 6, 4), (6.7, 14, 5, 4, 6, 4), (7.3, 14, 5, 4, 6, 4), (8.0, 12, 2, 4, 4, 4)]
SET = '(v) => { ["t", "m", "p", "alpha", "re"].forEach((id, i) => { document.getElementById(id).value = v[i]; }); update(); }'


def browser(p):
    """playwright 에 딸린 크로미움이 있으면 그것을, 없으면 이미 받아 둔 창 없는 크로미움을 쓴다."""
    if Path(p.chromium.executable_path).exists():
        return p.chromium.launch()
    found = sorted(Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"), "ms-playwright").glob("chromium_headless_shell-*/*/*headless-shell*"))
    return p.chromium.launch(executable_path=found[-1])


def at(time):
    """그 시각의 손잡이 값."""
    for (t0, *a), (t1, *b) in zip(SCENES, SCENES[1:]):
        if time <= t1:
            s = (time - t0) / (t1 - t0)
            return [x + s * s * (3 - 2 * s) * (y - x) for x, y in zip(a, b)]


def shoot_screen(chromium):
    page = chromium.new_page(viewport={"width": 1180, "height": 760}, device_scale_factor=1.5)
    page.goto((ROOT / "web" / "index.html").as_uri())
    page.screenshot(path=DOCS / "화면.png", clip={"x": 0, "y": 0, "width": 1180, "height": 678})
    page.close()

    page = chromium.new_page(viewport={"width": 1100, "height": 760}, device_scale_factor=WIDTH / 1072)
    page.goto((ROOT / "web" / "index.html").as_uri())
    box = page.locator(".bench").bounding_box()
    clip = {"x": box["x"] - 14, "y": box["y"] - 14, "width": box["width"] + 28, "height": box["height"] + 28}
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(int(SCENES[-1][0] * FPS)):
            page.evaluate(SET, at(i / FPS))
            page.screenshot(path=Path(tmp) / f"{i:03}.png", clip=clip)
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(FPS), "-i", str(Path(tmp) / "%03d.png"), "-vf",
                        f"scale={WIDTH}:-2:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle",
                        str(DOCS / "화면.gif")], check=True)
    page.close()


def print_report(chromium):
    page = chromium.new_page()
    page.goto((DOCS / "보고서.html").as_uri(), wait_until="networkidle")
    page.pdf(path=DOCS / "보고서.pdf", format="A4", print_background=True, display_header_footer=True, header_template="<span></span>",
             footer_template='<div style="width:100%;text-align:center;font:9px Malgun Gothic,sans-serif"><span class="pageNumber"></span></div>',
             margin={"top": "24mm", "bottom": "22mm", "left": "25mm", "right": "25mm"})
    page.close()


if __name__ == "__main__":
    want = sys.argv[1:] or ["화면", "보고서"]
    with sync_playwright() as p:
        chromium = browser(p)
        if "화면" in want:
            shoot_screen(chromium)
        if "보고서" in want:
            print_report(chromium)
        chromium.close()
