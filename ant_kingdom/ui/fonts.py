"""한글 폰트 찾기·불러오기.

Dear PyGui 기본 폰트에는 한글이 없으므로 다음 순서로 한글 폰트를 찾는다.
1. 환경변수 ``ANT_KINGDOM_FONT``
2. ``ant_kingdom/assets/fonts/*.ttf|otf|ttc`` (사용자가 넣는 자리)
3. 운영체제 경로 목록 (Windows 맑은 고딕, macOS Apple SD 고딕 Neo, Linux 나눔·Noto CJK·WenQuanYi)
4. ``fc-list :lang=ko file`` 결과
없으면 None — 기본 폰트로 실행하고 콘솔에 경고를 출력한다.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ASSET_FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"
FONT_EXTS = (".ttf", ".otf", ".ttc")

OS_FONT_CANDIDATES = (
    # Windows
    "C:/Windows/Fonts/malgun.ttf",
    "C:/Windows/Fonts/malgunsl.ttf",
    "C:/Windows/Fonts/gulim.ttc",
    # macOS
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "/Library/Fonts/AppleGothic.ttf",
    "/Library/Fonts/NanumGothic.ttf",
    # Linux
    "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
    "/usr/share/fonts/nanum/NanumGothic.ttf",
    "/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansKR-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSansKR-Regular.ttf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/wqy-zenhei/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/unfonts-core/UnDotum.ttf",
)

# 한글 외에 화면에서 쓰는 기호 범위 (문장부호·화살표·수학 기호·도형)
EXTRA_RANGES = ((0x2000, 0x206F), (0x2190, 0x21FF), (0x2200, 0x22FF), (0x2460, 0x24FF),
                (0x25A0, 0x25FF), (0x2600, 0x26FF), (0x3000, 0x303F))


def _fc_list() -> list[str]:
    try:
        r = subprocess.run(["fc-list", ":lang=ko", "file"], capture_output=True, text=True, timeout=3)
    except (OSError, subprocess.SubprocessError):
        return []
    out = []
    for line in r.stdout.splitlines():
        p = line.strip().rstrip(":").strip()
        if p.lower().endswith(FONT_EXTS):
            out.append(p)
    # 비트맵 성격의 유니폰트는 마지막으로 미룬다
    out.sort(key=lambda p: ("unifont" in p.lower(), p))
    return out


def candidate_fonts() -> list[str]:
    """찾는 순서대로 후보 경로 목록 (존재 여부와 무관)."""
    cands: list[str] = []
    env = os.environ.get("ANT_KINGDOM_FONT", "").strip()
    if env:
        cands.append(env)
    if ASSET_FONT_DIR.is_dir():
        cands.extend(str(p) for p in sorted(ASSET_FONT_DIR.iterdir()) if p.suffix.lower() in FONT_EXTS)
    cands.extend(OS_FONT_CANDIDATES)
    cands.extend(_fc_list())
    seen = set()
    uniq = []
    for c in cands:
        if c not in seen:
            seen.add(c)
            uniq.append(c)
    return uniq


def find_korean_font() -> str | None:
    for p in candidate_fonts():
        try:
            if Path(p).is_file():
                return p
        except OSError:
            continue
    return None


def _needs_ranges() -> bool:
    try:
        import dearpygui
        major = int(str(getattr(dearpygui, "__version__", "2")).split(".")[0])
    except (ValueError, ImportError):
        major = 2
    return major < 2


def load_korean_font(dpg, size: int = 15):
    """폰트 레지스트리에 한글 폰트를 올리고 기본 폰트로 묶는다. (폰트 id, 경로) 또는 (None, None)."""
    tried = []
    for path in candidate_fonts():
        if not Path(path).is_file():
            continue
        tried.append(path)
        try:
            with dpg.font_registry():
                with dpg.font(path, size) as font:
                    if _needs_ranges():
                        # Dear PyGui 1.x: 글리프 범위를 직접 알려 줘야 한다 (2.x 는 자동)
                        dpg.add_font_range_hint(dpg.mvFontRangeHint_Default)
                        dpg.add_font_range_hint(dpg.mvFontRangeHint_Korean)
                        for lo, hi in EXTRA_RANGES:
                            dpg.add_font_range(lo, hi)
            dpg.bind_font(font)
            return font, path
        except Exception as e:  # 깨진 폰트 파일 등 → 다음 후보
            print(f"[개미 왕국] 폰트를 불러오지 못했습니다: {path} ({type(e).__name__}: {e})", file=sys.stderr)
            continue
    print("[개미 왕국] 경고: 한글 폰트를 찾지 못했습니다. 한글이 네모로 보일 수 있습니다.\n"
          "  ANT_KINGDOM_FONT 환경변수로 폰트 경로를 주거나 ant_kingdom/assets/fonts/ 에 "
          ".ttf/.otf 파일을 넣으세요.", file=sys.stderr)
    return None, None
