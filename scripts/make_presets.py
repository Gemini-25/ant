#!/usr/bin/env python3
"""프리셋 맵·군집 설계도 JSON 생성기.

    python scripts/make_presets.py            # presets/maps/*.json, presets/blueprints/*.json 을 다시 쓴다
    python scripts/make_presets.py --check    # 파일을 쓰지 않고, 저장소의 파일이 생성 결과와 같은지만 본다

모든 좌표는 이 파일의 상수로 정해져 있어 다시 실행하면 같은 파일이 나온다.
쓰기 전에 ``verify()`` 가 설계 조건(통과 가능·도달 가능·다리 길이 비·대칭·예산 등)을 확인하고,
조건이 깨지면 ``AssertionError`` 로 멈춘다. 핵심 수치는 표로 출력한다.

설계 기준 (개미 기본 센서 거리 6셀·각도 35°, 속도 1셀/tick):
- 통로 폭은 10셀 이상(미로는 14셀 이상), 둥지 주변 반경 12셀과 먹이원 주변은 빈 땅.
- 대칭 맵은 셀 인덱스 기준 ``x' = W-1-x`` 로 정확한 좌우 거울 대칭.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ant_kingdom import challenges as ch  # noqa: E402
from ant_kingdom import mapio  # noqa: E402
from ant_kingdom.config import GENE_DEFAULT, GENE_MAX, GENE_MIN, GENE_NAMES  # noqa: E402

W, H = 512, 384
NEST_RADIUS = 6.0
BUDGET = 500.0
EGG_COST = {"worker": 5.0, "soldier": 10.0, "scout": 4.0}     # 명세 6장 (× body)

EMPTY, WALL, WATER, MUD = 0, 1, 2, 3


# ---------------------------------------------------------------------------
# 작은 도우미
# ---------------------------------------------------------------------------
def _map(name: str, description: str, kind: str, shapes: list, nests: list, sources: list,
         settings: dict, challenge: dict | None = None, meta: dict | None = None) -> dict:
    d = {
        "format": mapio.FORMAT, "version": mapio.VERSION,
        "name": name, "description": description, "kind": kind,
        "width": W, "height": H,
        "terrain_shapes": shapes,
        "nests": [{"x": x, "y": y} for x, y in nests],
        "food_sources": sources,
        "settings": settings,
    }
    if challenge is not None:
        d["challenge"] = challenge
    if meta is not None:
        d["meta"] = meta
    return d


def _src(x, y, r, amount, infinite=False) -> dict:
    return {"x": x, "y": y, "r": r, "amount": amount, "infinite": bool(infinite)}


def _polar(cx: float, cy: float, dist: float, deg: float) -> tuple[int, int]:
    """(cx, cy) 에서 dist 만큼, 각도 deg (0° = +x, 화면 아래쪽이 +y) 떨어진 정수 좌표."""
    a = math.radians(deg)
    return int(round(cx + dist * math.cos(a))), int(round(cy + dist * math.sin(a)))


def _rect(x, y, w, h, value=None) -> dict:
    s = {"type": "rect", "x": x, "y": y, "w": w, "h": h}
    if value is not None:
        s["value"] = value
    return s


def _line(x1, y1, x2, y2, width, value=EMPTY) -> dict:
    return {"type": "line", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "width": width, "value": value}


def _mx(x):
    """x 의 좌우 거울상 (셀 인덱스 기준: 지형 도형·먹이원은 좌표 i 가 셀 i)."""
    return W - 1 - x


def _mx_nest(x):
    """둥지 x 의 좌우 거울상. 둥지는 개미의 연속 좌표(셀 i = [i, i+1))로 쓰여 거울이 W - x 다.

    (셀 인덱스 거울 W-1-x 를 쓰면 오른쪽 둥지가 지형·먹이에 견줘 1셀 가운데로 치우친다.)
    """
    return W - x


# ---------------------------------------------------------------------------
# 생태계 맵
# ---------------------------------------------------------------------------
def build_empty() -> dict:
    nest = (256, 192)
    spots = [(80, -110), (140, 140), (200, 10)]            # (거리, 각도)
    sources = [_src(*_polar(*nest, d, a), 5, 30) for d, a in spots]
    return _map(
        "빈 맵", "장애물이 없는 기본 맵. 둥지 1개와 먹이원 3개(둥지에서 약 80·140·200셀). 먹이원이 바닥나면 다른 곳에 새로 생긴다.",
        "ecosystem", [], [nest], sources, {"food_regen": True})


def build_rich() -> dict:
    nest = (256, 192)
    spots = [(50, 20), (62, 110), (56, 200), (68, 290)]
    sources = [_src(*_polar(*nest, d, a), 12, 50) for d, a in spots]
    return _map(
        "풍족한 땅", "크고 가까운 먹이원 4개. 재생성이 느리고 늘 둥지 가까이에 생긴다(진화 비교용: 탐험이 낮은 쪽이 유리).",
        "ecosystem", [], [nest], sources,
        {"food_regen": True, "regen_delay": 2000, "food_src_radius": 12, "food_src_amount": 50.0,
         "regen_dist_max": 90.0})


def build_barren() -> dict:
    nest = (256, 192)
    spots = [(115, -90), (150, -35), (225, 5), (170, 50), (120, 100), (200, 150), (230, 185), (160, -140)]
    sources = [_src(*_polar(*nest, d, a), 3, 20) for d, a in spots]
    return _map(
        "황무지", "작은 먹이원 8개가 멀리 흩어져 있고 금방 바닥나 먼 곳에 다시 생긴다(진화 비교용: 탐험이 높은 쪽이 유리).",
        "ecosystem", [], [nest], sources,
        {"food_regen": True, "regen_delay": 100, "food_src_radius": 3, "food_src_amount": 20.0,
         "regen_dist_min": 110.0})


# 진흙 지름길: 큰 벽 덩어리를 가로지르는 진흙 협곡(짧음) vs 덩어리 아래로 도는 단단한 길(김)
MUD_BLOCK = (150, 0, 212, 272)          # x, y, w, h (맵 위쪽 가장자리에 붙어 있어 위로는 못 돈다)
MUD_CANYON = (150, 185, 212, 15)        # 덩어리를 가로지르는 진흙 길
MUD_NEST = (110, 192)
MUD_FOOD = (402, 192)


def build_mud_shortcut() -> dict:
    bx, by, bw, bh = MUD_BLOCK
    shapes = [_rect(*MUD_BLOCK, WALL), _rect(*MUD_CANYON, MUD)]
    return _map(
        "진흙 지름길",
        "둥지와 먹이 사이를 큰 벽이 막고 있다. 벽을 뚫고 가는 길은 짧지만 전부 진흙(속도 0.5배)이고, "
        "벽 아래로 도는 길은 길지만 단단하다. 시간으로는 도는 길이 조금 더 빠르다. 개미들이 어느 길을 굵게 만드는지 본다. "
        "관찰용이라 먹이원은 줄지 않는다.",
        "ecosystem", shapes, [MUD_NEST], [_src(*MUD_FOOD, 6, 30, infinite=True)],
        {"food_regen": False},
        meta={
            "mud_region": list(MUD_CANYON),                       # 진흙 길만 지나는 구역
            "firm_region": [bx, by + bh, bw, H - (by + bh)],      # 단단한 길(벽 아래 틈)만 지나는 구역
        })


# ---------------------------------------------------------------------------
# 도전 과제 맵
# ---------------------------------------------------------------------------
# 도전 과제 맵 공통 settings. 산란 비축(egg_reserve, 명세 밖 세부값)은 기본값도 0 이지만 과제 맵에는 0 을 명시해
# 기본값이 바뀌어도 명세 그대로 먹이가 들어오는 대로 알을 낳게 한다 (비축을 켜면 초기 개미 보충이 늦어 평지 경로 형성
# 20/20 → 18/20 — 튜닝 기록).
CHALLENGE_SETTINGS = {"food_regen": False, "egg_reserve": 0.0}

OPEN_NEST = (181, 192)
OPEN_FOOD = (331, 192)


def build_open_field() -> dict:
    block = _rect(254, 152, 4, 80)          # 둘 사이 중간, 경로와 수직. 양끝(위·아래)으로 돌아갈 수 있다
    return _map(
        "평지 150", "장애물 없는 평지. 둥지와 줄지 않는 먹이원이 정확히 150셀 떨어져 있다. "
        "경로 형성 측정과 우회 과제(경로가 안정되면 중간에 벽이 생긴다)에 쓴다.",
        "challenge", [], [OPEN_NEST], [_src(*OPEN_FOOD, 5, 30, infinite=True)],
        dict(CHALLENGE_SETTINGS),
        challenge={"type": "detour", "block": block})


# 이중 다리: 갈림목 F 에서 ±45° 로 갈라져 합류점 M 에서 ±45° 로 다시 만난다.
#   짧은 다리: F ↗ (대각 a) → 가로 → ↘ M
#   긴 다리  : F ↘ (대각 a) → 아래로 v → 가로 → 위로 v → ↗ M
BR_AXIS_Y = 148          # 둥지-먹이 축
BR_ROOM = 40             # 둥지 방·먹이 방 한 변
BR_STEM = 36             # 방에서 갈림목까지
BR_SPAN = 160            # 갈림목 ~ 합류점 가로 거리
BR_DIAG = 20             # 대각 구간의 가로·세로 변위
BR_DROP = 92             # 긴 다리가 더 내려가는 깊이 (길이 비 1:2 가 되도록 다익스트라로 맞춘 값)
BR_WIDTH = 11            # 다리·줄기 폭


def _bridge_geometry() -> dict:
    x0 = (W - (2 * BR_ROOM + 2 * BR_STEM + BR_SPAN)) // 2
    nx = x0 + BR_ROOM // 2
    fx = x0 + BR_ROOM + BR_STEM
    mx = fx + BR_SPAN
    gx = mx + BR_STEM + BR_ROOM // 2
    ay, a, v = BR_AXIS_Y, BR_DIAG, BR_DROP
    run_x = fx + a + 6                       # 가로 구간에서 모서리 6셀을 뺀 곳
    run_w = BR_SPAN - 2 * a - 11
    return {
        "nest": (nx, ay), "food": (gx, ay), "fork": (fx, ay), "merge": (mx, ay),
        "short_y": ay - a, "long_y": ay + a + v,
        "short_region": [run_x, ay - a - 7, run_w, 15],
        "long_region": [run_x, ay + a + v - 7, run_w, 15],
        # 짧은 다리 가로 구간의 통로 셀과 정확히 일치하는 직사각형 (늦게 열림의 차단물)
        "gate": _rect(run_x, ay - a - BR_WIDTH // 2, run_w, BR_WIDTH),
    }


def _bridge_shapes() -> list:
    g = _bridge_geometry()
    (nx, ay), (gx, _), (fx, _), (mx, _) = g["nest"], g["food"], g["fork"], g["merge"]
    a, v, cw, r = BR_DIAG, BR_DROP, BR_WIDTH, BR_ROOM
    sy, ly = g["short_y"], g["long_y"]
    return [
        {"type": "fill", "value": WALL},
        _rect(nx - r // 2, ay - r // 2, r, r, EMPTY),          # 둥지 방
        _rect(gx - r // 2, ay - r // 2, r, r, EMPTY),          # 먹이 방
        _line(nx, ay, fx, ay, cw), _line(mx, ay, gx, ay, cw),  # 줄기
        # 짧은 다리
        _line(fx, ay, fx + a, sy, cw), _line(fx + a, sy, mx - a, sy, cw), _line(mx - a, sy, mx, ay, cw),
        # 긴 다리
        _line(fx, ay, fx + a, ay + a, cw), _line(fx + a, ay + a, fx + a, ly, cw),
        _line(fx + a, ly, mx - a, ly, cw), _line(mx - a, ly, mx - a, ay + a, cw),
        _line(mx - a, ay + a, mx, ay, cw),
    ]


def build_double_bridge() -> dict:
    g = _bridge_geometry()
    return _map(
        "이중 다리", "둥지 방과 먹이 방을 잇는 길은 두 갈래 다리뿐이고, 긴 다리는 짧은 다리의 2배 길이다. "
        "갈림목에서 두 다리는 ±45° 로 대칭으로 갈라진다. 짧은 다리로 행렬이 모이는지 본다.",
        "challenge", _bridge_shapes(), [g["nest"]], [_src(*g["food"], 8, 30, infinite=True)],
        dict(CHALLENGE_SETTINGS),
        challenge={
            "type": "double_bridge",
            "short_region": g["short_region"], "long_region": g["long_region"],
            "fork": list(g["fork"]), "merge": list(g["merge"]),
        })


def build_double_bridge_late() -> dict:
    g = _bridge_geometry()
    shapes = _bridge_shapes() + [dict(g["gate"], value=WALL)]     # 처음엔 짧은 다리가 막혀 있다
    return _map(
        "이중 다리 (늦게 열림)", "이중 다리와 같은 지형인데 처음에는 짧은 다리가 막혀 긴 다리만 있다. "
        "긴 다리로 경로가 안정되면 짧은 다리가 열린다. 개미들이 갈아타는지, 얼마나 걸리는지 잰다.",
        "challenge", shapes, [g["nest"]], [_src(*g["food"], 8, 30, infinite=True)],
        dict(CHALLENGE_SETTINGS),
        challenge={
            "type": "double_bridge_late",
            "short_region": g["short_region"], "long_region": g["long_region"],
            "fork": list(g["fork"]), "merge": list(g["merge"]),
            "gate": g["gate"],
        })


# 미로: (이름, 칸 수 가로, 세로, 벽 두께, 시드, braid).
# 시드는 최단 거리가 쉬움 < 보통 < 어려움 이 되는 것 가운데, 페로몬 없는 무작위 보행(벽 회피만 하는 장난감 모형,
# 3,000 tick)으로 먹이에 닿는 비율이 대략 9% / 3% / 2% 로 나온 것을 골랐다. 벽 두께 8셀은 기본 센서(거리 6셀)가
# 벽 너머 통로의 페로몬을 읽지 못하게 하려는 것이다. 어려움은 막다른 길 일부를 뚫어(braid) 길이 여러 개다.
MAZES = {
    "maze_easy": ("미로 (쉬움)", 5, 4, 8, 4, 0.0),
    "maze_normal": ("미로 (보통)", 8, 6, 8, 19, 0.0),
    "maze_hard": ("미로 (어려움)", 12, 9, 8, 35, 0.3),
}


def build_maze(stem: str) -> dict:
    name, cols, rows, wall, seed, braid = MAZES[stem]
    lay = ch.maze_layout(W, H, cols, rows, wall, seed, braid)
    nest = lay["centers"][0][0]                 # 왼쪽 위 구석 칸
    food = lay["centers"][rows - 1][cols - 1]   # 오른쪽 아래 구석 칸
    return _map(
        name, f"{cols}×{rows}칸 미로(통로 폭 {min(lay['corridor'])}셀 이상). 둥지는 왼쪽 위 구석, "
        "줄지 않는 먹이원은 오른쪽 아래 구석. 경로 안정까지 걸린 tick 이 기록이다.",
        "challenge", lay["rects"], [nest], [_src(*food, 5, 30, infinite=True)],
        dict(CHALLENGE_SETTINGS),
        challenge={"type": "maze"},
        meta={"cols": cols, "rows": rows, "wall": wall, "seed": seed, "braid": braid})


# ---------------------------------------------------------------------------
# 대전 맵 (정확한 좌우 거울 대칭)
# ---------------------------------------------------------------------------
SYM_NEST_X = 70
SYM_NEST_Y = 192


def _pair(x, y, r, amount) -> list:
    return [_src(x, y, r, amount), _src(_mx(x), y, r, amount)]


def build_sym_plain() -> dict:
    nests = [(SYM_NEST_X, SYM_NEST_Y), (_mx_nest(SYM_NEST_X), SYM_NEST_Y)]
    sources = [_src(255.5, 192, 14, 40)]                       # 중앙 큰 먹이원 (거울 축 위)
    sources += _pair(110, 100, 5, 30) + _pair(110, 283, 5, 30)  # 각 진영 가까이, 위·아래 가장자리 쪽
    sources += [_src(255.5, 30, 5, 30), _src(255.5, 353, 5, 30)]  # 위·아래 가장자리 한가운데
    return _map(
        "대칭 평원", "장애물 없는 좌우 대칭 평원. 좌우에 둥지, 중앙에 큰 먹이원, 가장자리에 작은 먹이원 6개. 먹이는 다시 생기지 않는다.",
        "battle", [], nests, sources, {"food_regen": False})


CANYON_BAND = (216, 80)                  # 가운데 벽 띠: x, 두께 (x 216..295, 거울 대칭)
CANYON_PASSES = ((40, 18), (184, 16), (326, 18))   # 길 3개: (위쪽 y, 폭) — 위·중앙·아래
CANYON_FLARE = (20, 18)                  # 입구 나팔꼴: 깊이, 벌어지는 폭


def build_sym_canyon() -> dict:
    bx, bw = CANYON_BAND
    fd, fw = CANYON_FLARE
    shapes = [_rect(bx, 0, bw, H, WALL)]
    for y, h in CANYON_PASSES:
        shapes.append(_rect(bx, y, bw, h, EMPTY))
        ya, yb = y, y + h - 1
        left = [[bx, ya - fw], [bx + fd, ya], [bx + fd, yb], [bx, yb + fw]]
        shapes.append({"type": "polygon", "points": left, "value": EMPTY})
        shapes.append({"type": "polygon", "points": [[_mx(px), py] for px, py in left], "value": EMPTY})
    nests = [(SYM_NEST_X, SYM_NEST_Y), (_mx_nest(SYM_NEST_X), SYM_NEST_Y)]
    (ty, th), (my, mh), (by, bh) = CANYON_PASSES
    sources = [
        _src(255.5, my + (mh - 1) / 2, 6, 40),          # 중앙 협곡 한가운데
        _src(255.5, ty + (th - 1) / 2, 4, 30),          # 위 길
        _src(255.5, by + (bh - 1) / 2, 4, 30),          # 아래 길
    ]
    sources += _pair(110, 100, 4, 30) + _pair(110, 283, 4, 30)   # 각 진영 가까이
    return _map(
        "대칭 협곡", "두 둥지 사이를 벽이 가로막고 길은 위·중앙·아래 3개뿐인 좌우 대칭 맵. 중앙 협곡의 먹이를 두고 충돌한다. 먹이는 다시 생기지 않는다.",
        "battle", shapes, nests, sources, {"food_regen": False})


def build_maps() -> dict[str, dict]:
    """stem → 맵 dict (검증·정규화된 것)."""
    maps = {
        "empty": build_empty(),
        "rich": build_rich(),
        "barren": build_barren(),
        "open_field": build_open_field(),
        "double_bridge": build_double_bridge(),
        "double_bridge_late": build_double_bridge_late(),
        "maze_easy": build_maze("maze_easy"),
        "maze_normal": build_maze("maze_normal"),
        "maze_hard": build_maze("maze_hard"),
        "mud_shortcut": build_mud_shortcut(),
        "sym_plain": build_sym_plain(),
        "sym_canyon": build_sym_canyon(),
    }
    return {k: mapio.validate_map(v) for k, v in maps.items()}


# ---------------------------------------------------------------------------
# 군집 설계도
# ---------------------------------------------------------------------------
GENE_STD = {n: round(0.05 * (hi - lo), 4) for n, lo, hi in zip(GENE_NAMES, GENE_MIN, GENE_MAX)}   # 범위의 5%


def _genes(**over) -> dict:
    g = dict(zip(GENE_NAMES, GENE_DEFAULT))
    for k, v in over.items():
        if k not in g:
            raise KeyError(k)
        g[k] = v
    return {k: float(v) for k, v in g.items()}


def _caste(count: int, **over) -> dict:
    return {"count": int(count), "gene_mean": _genes(**over), "gene_std": dict(GENE_STD)}


def _blueprint(name, color, worker, soldier, scout, initial_food, mode, weights, fixed,
               guard_radius, raid) -> dict:
    return {
        "format": "ant_kingdom.blueprint", "version": 1,
        "name": name, "color": list(color),
        "castes": {"worker": worker, "soldier": soldier, "scout": scout},
        "initial_food": initial_food,
        "caste_rule": {"mode": mode, "weights": list(weights), "fixed": list(fixed)},
        "guard_radius": guard_radius,
        "raid": raid,
        "evolve": True,
    }


def build_blueprints() -> dict[str, dict]:
    """stem → 설계도 dict. body 는 2진 분수(0.625, 1.625)로 잡아 float32 로도 예산이 정확히 500 이다."""
    return {
        # 기본형: 균형. 생산비 250 + 100 + 40 = 390, 저장고 110
        "basic": _blueprint(
            "기본형", (220, 70, 60),
            _caste(50), _caste(10, aggression=0.6), _caste(10),
            110, "weights", (2, 0, 3, 0, 2), (70, 20, 10), 60, 0.2),
        # 물량형: 작고 많음(body 0.625). 생산비 300 + 75 + 35 = 410, 저장고 90
        "swarm": _blueprint(
            "물량형", (70, 130, 235),
            _caste(96, body=0.625, speed=1.15, exploration=0.25),
            _caste(12, body=0.625, speed=1.15, aggression=0.7),
            _caste(14, body=0.625, speed=1.15),
            90, "weights", (2.5, 0, 2.5, 0, 1.5), (80, 10, 10), 50, 0.3),
        # 정예형: 크고 적음(body 1.625), 병정이 가장 많음, 습격 0.8, 고정 비율 — 초반 돌격형.
        #   생산비 113.75 + 292.5 + 32.5 = 438.75, 저장고 61.25.
        #   (튜닝: 일개미 20·병정 12·body 1.75 일 때 물량형에 0-8 로 져서 물량형이 두 상대를 모두 90% 넘게 이겼다.
        #    병정을 18 로 늘리자 물량형 상대 2-4, 기본형 상대 0-6 → 기본형 > 정예형 > 물량형 > 기본형 의 가위바위보에 가까워짐)
        "elite": _blueprint(
            "정예형", (80, 190, 90),
            _caste(14, body=1.625, aggression=0.5),
            _caste(18, body=1.625, aggression=0.9),
            _caste(5, body=1.625),
            61.25, "fixed", (2, 0, 3, 0, 2), (55, 35, 10), 90, 0.8),
    }


def blueprint_cost(bp: dict) -> tuple[float, float]:
    """(초기 개미 생산비 합, 생산비 + 초기 저장고). 명세 7장 예산 공식을 그대로 계산한다."""
    prod = sum(c["count"] * EGG_COST[k] * c["gene_mean"]["body"] for k, c in bp["castes"].items())
    return prod, prod + bp["initial_food"]


# ---------------------------------------------------------------------------
# 검증 + 핵심 수치
# ---------------------------------------------------------------------------
def _with_wall(terrain: np.ndarray, region) -> np.ndarray:
    t = terrain.copy()
    t[mapio.shape_mask(_rect(*region), W, H)] = WALL
    return t


def _cell(x: int, y: int) -> np.ndarray:
    m = np.zeros((H, W), dtype=bool)
    m[y, x] = True
    return m


def map_metrics(stem: str, d: dict) -> dict:
    """맵 하나의 핵심 수치를 재고 설계 조건을 확인한다(깨지면 AssertionError)."""
    ras = mapio.rasterize(d)
    terrain, food, sid = ras["terrain"], ras["food"], ras["source_id"]
    assert terrain.shape == (H, W), stem
    free = mapio.passable_mask(terrain)
    out: dict = {"nests": len(d["nests"]), "sources": len(d["food_sources"])}
    for n in d["nests"]:
        clear = mapio.shape_mask({"type": "circle", "x": n["x"], "y": n["y"], "r": 12}, W, H)
        assert (terrain[clear] == EMPTY).all(), f"{stem}: 둥지 주변 12셀이 빈 땅이 아니다"
    for i, s in enumerate(d["food_sources"]):
        disc = mapio.shape_mask({"type": "circle", "x": s["x"], "y": s["y"], "r": s["r"]}, W, H)
        assert disc.any() and free[disc].all(), f"{stem}: 먹이원 {i} 가 벽에 걸린다"
    times = []
    for k, n in enumerate(d["nests"]):
        field = ch.dijkstra_field(terrain, ch.nest_mask(W, H, n["x"], n["y"], NEST_RADIUS))
        per = [float(field[sid == i].min()) for i in range(len(d["food_sources"]))]
        assert all(math.isfinite(v) for v in per), f"{stem}: 둥지 {k} 에서 닿지 않는 먹이원이 있다"
        times.append(per)
    out["nest_to_food"] = [[round(v, 1) for v in per] for per in times]
    n0 = d["nests"][0]
    out["center_dist"] = [round(math.hypot(s["x"] - n0["x"], s["y"] - n0["y"]), 1) for s in d["food_sources"]]

    if d["kind"] == "battle":
        assert np.array_equal(terrain, terrain[:, ::-1]), f"{stem}: 지형이 좌우 대칭이 아니다"
        assert np.array_equal(food, food[:, ::-1]), f"{stem}: 먹이가 좌우 대칭이 아니다"
        assert len(d["nests"]) == 2 and d["nests"][0]["x"] + d["nests"][1]["x"] == W   # 연속 좌표 거울
        assert d["nests"][0]["y"] == d["nests"][1]["y"]
        # 개미가 둥지에 닿는 원(연속 좌표)에 중심이 드는 셀 = 셀 좌표로 (x-0.5, y-0.5) 중심 원
        fields = [ch.dijkstra_field(terrain, ch.nest_mask(W, H, n["x"] - 0.5, n["y"] - 0.5, NEST_RADIUS))
                  for n in d["nests"]]
        assert np.array_equal(fields[0], fields[1][:, ::-1]), f"{stem}: 두 둥지의 거리장이 거울상이 아니다"

    chal = d.get("challenge", {})
    if stem == "open_field":
        assert out["center_dist"] == [150.0]
        blocked = terrain.copy()
        blocked[mapio.shape_mask(chal["block"], W, H)] = WALL
        t1 = ch.map_shortest_time(d, terrain=blocked)
        assert times[0][0] < t1 < 1.25 * times[0][0], "우회 벽은 돌아갈 수 있어야 한다"
        out["detour_time"] = round(t1, 1)
    if chal.get("type") in ("double_bridge", "double_bridge_late"):
        opened = terrain.copy()
        if "gate" in chal:
            gate = mapio.shape_mask(chal["gate"], W, H)
            assert (terrain[gate] == WALL).all(), "늦게 열림: 처음에는 gate 가 벽이어야 한다"
            opened[gate] = EMPTY
        f, m = _cell(*chal["fork"]), _cell(*chal["merge"])
        short = ch.shortest_time(_with_wall(opened, chal["long_region"]), f, m)
        long_ = ch.shortest_time(_with_wall(opened, chal["short_region"]), f, m)
        both = _with_wall(_with_wall(opened, chal["short_region"]), chal["long_region"])
        assert math.isinf(ch.shortest_time(both, f, m)), "두 다리 말고 다른 길이 있다"
        ratio = short / long_
        assert abs(ratio - 0.5) <= 0.03, f"{stem}: 다리 길이 비 {ratio:.3f}"
        for reg in (chal["short_region"], chal["long_region"]):
            sub = opened[reg[1]:reg[1] + reg[3], reg[0]:reg[0] + reg[2]]
            widths = (sub == EMPTY).sum(axis=0)
            assert widths.min() == widths.max() == BR_WIDTH, "구역 안 다리 폭이 일정해야 한다"
        trip_short = ch.map_shortest_time(d, terrain=opened)
        trip_long = ch.map_shortest_time(d, terrain=_with_wall(opened, chal["short_region"]))
        assert trip_short < trip_long
        out.update(short_len=round(short, 1), long_len=round(long_, 1), ratio=round(ratio, 4),
                   trip_short=round(trip_short, 1), trip_long=round(trip_long, 1))
        if "gate" in chal:
            assert abs(times[0][0] - trip_long) < 0.01, "gate 가 닫혀 있으면 긴 다리로만 간다"
        else:
            assert abs(times[0][0] - trip_short) < 0.01
    if chal.get("type") == "maze":
        out["corridor"] = min(ch.maze_layout(W, H, d["meta"]["cols"], d["meta"]["rows"], d["meta"]["wall"],
                                             d["meta"]["seed"], d["meta"]["braid"])["corridor"])
        assert out["corridor"] >= 14
        assert np.array_equal(terrain, ch.make_maze(W, H, d["meta"]["cols"], d["meta"]["rows"], d["meta"]["wall"],
                                                    d["meta"]["seed"], d["meta"]["braid"]))
    if stem == "mud_shortcut":
        meta = d["meta"]
        t_mud = ch.map_shortest_time(d, terrain=_with_wall(terrain, meta["firm_region"]))
        t_firm = ch.map_shortest_time(d, terrain=_with_wall(terrain, meta["mud_region"]))
        d_mud = ch.map_shortest_time(d, terrain=_with_wall(terrain, meta["firm_region"]), mud_cost=1.0)
        d_firm = ch.map_shortest_time(d, terrain=_with_wall(terrain, meta["mud_region"]), mud_cost=1.0)
        assert d_mud < d_firm and 1.2 <= t_mud / t_firm <= 1.4, (t_mud, t_firm)
        out.update(mud_time=round(t_mud, 1), firm_time=round(t_firm, 1), time_ratio=round(t_mud / t_firm, 3),
                   mud_dist=round(d_mud, 1), firm_dist=round(d_firm, 1))
    return out


def verify(maps: dict[str, dict], blueprints: dict[str, dict]) -> dict:
    """모든 프리셋의 설계 조건을 확인하고 핵심 수치를 돌려준다."""
    summary = {"maps": {s: map_metrics(s, d) for s, d in maps.items()}, "blueprints": {}}
    mz = [summary["maps"][s]["nest_to_food"][0][0] for s in ("maze_easy", "maze_normal", "maze_hard")]
    assert mz[0] < mz[1] < mz[2], f"미로 최단 거리 순서: {mz}"
    a, b = maps["double_bridge"], maps["double_bridge_late"]
    opened = mapio.rasterize(b)["terrain"]
    opened[mapio.shape_mask(b["challenge"]["gate"], W, H)] = EMPTY
    assert np.array_equal(opened, mapio.rasterize(a)["terrain"]), "gate 를 열면 이중 다리와 같은 지형이어야 한다"
    colors = []
    for stem, bp in blueprints.items():
        prod, total = blueprint_cost(bp)
        assert 450.0 <= total <= BUDGET, f"{stem}: 예산 {total}"
        assert sum(c["count"] for c in bp["castes"].values()) > 0
        for c in bp["castes"].values():
            for g, lo, hi in zip(GENE_NAMES, GENE_MIN, GENE_MAX):
                assert lo <= c["gene_mean"][g] <= hi, f"{stem}: {g} 가 범위 밖"
        colors.append(bp["color"])
        summary["blueprints"][stem] = {
            "counts": [bp["castes"][k]["count"] for k in ("worker", "soldier", "scout")],
            "production": prod, "initial_food": bp["initial_food"], "total": total,
        }
    for i in range(len(colors)):
        for j in range(i + 1, len(colors)):
            assert sum(abs(p - q) for p, q in zip(colors[i], colors[j])) >= 150, "설계도 색이 너무 비슷하다"
    return summary


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------
def render_files() -> dict[Path, str]:
    """쓸 파일 경로 → 내용."""
    files = {}
    for stem, d in build_maps().items():
        files[mapio.PRESET_MAP_DIR / f"{stem}.json"] = mapio.dumps_json(d)
    for stem, bp in build_blueprints().items():
        files[mapio.PRESET_BLUEPRINT_DIR / f"{stem}.json"] = mapio.dumps_json(bp)
    return files


def main(argv: list[str]) -> int:
    check_only = "--check" in argv
    maps, blueprints = build_maps(), build_blueprints()
    summary = verify(maps, blueprints)
    files = render_files()
    stale = []
    for path, text in files.items():
        old = path.read_text(encoding="utf-8") if path.is_file() else None
        if old != text:
            stale.append(path)
            if not check_only:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8", newline="\n")
    print("== 맵 ==")
    for stem, m in summary["maps"].items():
        extra = {k: v for k, v in m.items() if k not in ("nests", "sources", "nest_to_food", "center_dist")}
        print(f"{stem:20s} 둥지 {m['nests']} 먹이원 {m['sources']}  중심 거리 {m['center_dist']}")
        print(f"{'':20s} 최단 편도 tick(둥지 원→먹이) {m['nest_to_food'][0]}" + (f"  {extra}" if extra else ""))
    print("== 설계도 ==")
    for stem, b in summary["blueprints"].items():
        print(f"{stem:8s} 일개미/병정/정찰 {b['counts']}  생산비 {b['production']:g} + 저장고 {b['initial_food']:g}"
              f" = {b['total']:g} / {BUDGET:g}")
    if check_only:
        if stale:
            print("다른 파일:", ", ".join(str(p.relative_to(ROOT)) for p in stale))
            return 1
        print(f"파일 {len(files)}개가 생성 결과와 같다.")
    else:
        print(f"파일 {len(files)}개 중 {len(stale)}개를 새로 썼다 → {mapio.PRESET_MAP_DIR.parent.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
