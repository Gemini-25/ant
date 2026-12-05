"""UI 공용 도우미: 사용자 폴더, 설계도·맵 목록, 그래프 점 줄이기, 테마.

화면 없이도 import 할 수 있도록 Dear PyGui 는 테마 함수 안에서만 쓴다.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np

from .. import mapio
from ..colony import list_blueprint_presets

SPEEDS = (1, 2, 5, 10, 20, 50, None)          # None = 최대
SPEED_LABELS = ("1", "2", "5", "10", "20", "50", "최대")

CASTE_COLORS = ((240, 190, 70), (230, 85, 75), (90, 200, 240))     # 일개미·병정·정찰 (그래프)
MARKER_COLORS = {"rain": (110, 170, 255), "anteater": (230, 140, 60), "season": (200, 200, 200)}
MARKER_LABELS = {"rain": "비", "anteater": "개미핥기", "season": "계절"}


# ---------------------------------------------------------------------------
# 사용자 폴더
# ---------------------------------------------------------------------------
def user_home() -> Path:
    """사용자 데이터 폴더: $ANT_KINGDOM_HOME 또는 ~/.ant_kingdom."""
    env = os.environ.get("ANT_KINGDOM_HOME", "").strip()
    return Path(env).expanduser() if env else Path.home() / ".ant_kingdom"


def blueprint_dir() -> Path:
    return user_home() / "blueprints"


def map_dir() -> Path:
    return user_home() / "maps"


def saves_dir() -> Path:
    return Path.cwd() / "saves"


def screenshots_dir() -> Path:
    return Path.cwd() / "screenshots"


def results_dir() -> Path:
    return Path.cwd() / "results"


def ensure_dir(p: Path) -> Path:
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return p


def safe_filename(name: str, default: str = "이름없음") -> str:
    s = re.sub(r'[\\/:*?"<>|\s]+', "_", str(name)).strip("._")
    return s[:60] or default


def timestamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")


# ---------------------------------------------------------------------------
# 목록
# ---------------------------------------------------------------------------
def list_blueprints() -> list[dict]:
    """설계도 목록: 프리셋 + 사용자 폴더. [{"label", "path", "preset", "name", "id"}] (label 은 고유)."""
    out = []
    for e in list_blueprint_presets():
        out.append({"label": f"{e['name']} (프리셋)", "path": e["path"], "preset": True,
                    "name": e["name"], "id": e["id"]})
    d = blueprint_dir()
    if d.is_dir():
        for p in sorted(d.glob("*.json")):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict) or data.get("format", "ant_kingdom.blueprint") != "ant_kingdom.blueprint":
                    continue
                name = str(data.get("name", p.stem))
            except (OSError, ValueError):
                continue
            out.append({"label": f"{name} (내 설계도)", "path": str(p), "preset": False,
                        "name": name, "id": p.stem})
    seen: dict[str, int] = {}
    for e in out:
        lab = e["label"]
        if lab in seen:
            seen[lab] += 1
            e["label"] = f"{lab} [{e['id']}]"
        else:
            seen[lab] = 1
    return out


def preset_map_ids() -> set:
    """프리셋 맵 id(파일 stem) 집합."""
    return {str(e["id"]) for e in mapio.list_presets()}


def map_choices(kinds=None) -> list[dict]:
    """프리셋 맵 목록 [{"label", "id", "kind", "challenge"}]. kinds 순서대로 먼저, 나머지는 뒤에."""
    pres = mapio.list_presets()
    if kinds:
        order = {k: i for i, k in enumerate(kinds)}
        pres = sorted(pres, key=lambda e: order.get(e["kind"], len(order)))
    out = []
    used = set()
    for e in pres:
        lab = str(e["name"])
        if lab in used:
            lab = f"{lab} ({e['id']})"
        used.add(lab)
        out.append({"label": lab, "id": e["id"], "kind": e["kind"], "challenge": e.get("challenge")})
    return out


# ---------------------------------------------------------------------------
# 그래프
# ---------------------------------------------------------------------------
def axis_range(*series, min_span: float = 1.0, floor: float | None = None, pad: float = 0.06):
    """여러 자료의 (lo, hi) 축 범위: 위아래로 pad 비율만큼 여유를 두고, min_span 보다 좁으면 넓힌다."""
    arrs = [np.asarray(a, dtype=np.float64).reshape(-1) for a in series if a is not None and len(a)]
    vals = np.concatenate(arrs) if arrs else np.zeros(0)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        lo = hi = 0.0 if floor is None else float(floor)
    else:
        lo, hi = float(vals.min()), float(vals.max())
    span = hi - lo
    if span < min_span:
        mid = 0.5 * (lo + hi)
        lo, hi = mid - 0.5 * min_span, mid + 0.5 * min_span
    else:
        lo, hi = lo - pad * span, hi + pad * span
    if floor is not None and lo < floor:
        lo = float(floor)
        hi = max(hi, lo + min_span)
    return lo, hi


def fit_axis(dpg, axis, *series, min_span: float = 1.0, floor: float | None = None, pad: float = 0.06) -> None:
    """축 범위를 자료에 맞춰 직접 정한다.

    ImPlot 자동 맞춤은 (1) 범위가 0 이면 "100 100 100" 같은 눈금을 그리고, (2) 무한 직선(이론값·기준선)을
    범위에 넣지 않으며, (3) DPG 2.x 에서 한 번 범위를 정한 보조 y 축(Y2)은 set_axis_limits_auto 뒤에도
    자동 맞춤으로 돌아오지 않는다(저장고 선이 0~5 에 갇혀 잘림). 그래서 늘 직접 계산한다.
    """
    lo, hi = axis_range(*series, min_span=min_span, floor=floor, pad=pad)
    dpg.set_axis_limits(axis, lo, hi)


def decimate(x: np.ndarray, *ys: np.ndarray, max_points: int = 360):
    """점이 많으면 고르게 솎아 낸다(마지막 점은 항상 포함). 소프트웨어 렌더러에서 선 그리기가 비싸다."""
    n = int(len(x))
    if n <= max_points:
        return (list(map(float, x)),) + tuple(list(map(float, y)) for y in ys)
    step = int(math.ceil(n / max_points))
    idx = np.arange(0, n, step)
    if idx[-1] != n - 1:
        idx = np.append(idx, n - 1)
    return (x[idx].astype(float).tolist(),) + tuple(y[idx].astype(float).tolist() for y in ys)


def fmt_int(v) -> str:
    try:
        return f"{int(round(float(v))):,}"
    except (TypeError, ValueError):
        return "-"


# ---------------------------------------------------------------------------
# 테마 (Dear PyGui)
# ---------------------------------------------------------------------------
def line_theme(dpg, color, weight: float = 1.6, fill_alpha: int | None = None):
    with dpg.theme() as th:
        with dpg.theme_component(dpg.mvLineSeries):
            dpg.add_theme_color(dpg.mvPlotCol_Line, tuple(color) + (255,), category=dpg.mvThemeCat_Plots)
            dpg.add_theme_style(dpg.mvPlotStyleVar_LineWeight, weight, category=dpg.mvThemeCat_Plots)
        with dpg.theme_component(dpg.mvShadeSeries):
            a = 60 if fill_alpha is None else fill_alpha
            dpg.add_theme_color(dpg.mvPlotCol_Fill, tuple(color) + (a,), category=dpg.mvThemeCat_Plots)
        with dpg.theme_component(dpg.mvBarSeries):
            a = 170 if fill_alpha is None else fill_alpha
            dpg.add_theme_color(dpg.mvPlotCol_Fill, tuple(color) + (a,), category=dpg.mvThemeCat_Plots)
            dpg.add_theme_color(dpg.mvPlotCol_Line, tuple(color) + (255,), category=dpg.mvThemeCat_Plots)
        with dpg.theme_component(dpg.mvInfLineSeries):
            dpg.add_theme_color(dpg.mvPlotCol_Line, tuple(color) + (150,), category=dpg.mvThemeCat_Plots)
            dpg.add_theme_style(dpg.mvPlotStyleVar_LineWeight, 1.0, category=dpg.mvThemeCat_Plots)
    return th


def add_disabled_button_colors(dpg) -> None:
    """비활성 버튼은 흐리게 (DPG 기본값은 활성 버튼과 똑같이 보인다). 테마 안에서 부른다."""
    with dpg.theme_component(dpg.mvButton, enabled_state=False):
        for c in (dpg.mvThemeCol_Button, dpg.mvThemeCol_ButtonHovered, dpg.mvThemeCol_ButtonActive):
            dpg.add_theme_color(c, DISABLED_BUTTON)
        dpg.add_theme_color(dpg.mvThemeCol_Text, DISABLED_TEXT)


DISABLED_BUTTON = (48, 48, 52, 255)
DISABLED_TEXT = (120, 120, 120, 255)


def button_theme(dpg, color, text=(255, 255, 255)):
    with dpg.theme() as th:
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, tuple(color) + (255,))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, tuple(min(255, c + 30) for c in color) + (255,))
            dpg.add_theme_color(dpg.mvThemeCol_Text, tuple(text) + (255,))
        add_disabled_button_colors(dpg)
    return th


def progress_theme(dpg, color):
    with dpg.theme() as th:
        with dpg.theme_component(dpg.mvProgressBar):
            dpg.add_theme_color(dpg.mvThemeCol_PlotHistogram, tuple(color) + (255,))
    return th
