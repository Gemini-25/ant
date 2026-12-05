"""맵 JSON 형식 (계약서 2장): 도형 → 래스터, 래스터 인코딩, 불러오기/저장/검증.

순수 NumPy 유틸이다(backend·xp 를 쓰지 않는다). 시뮬레이션 쪽은 결과 배열을
``xp.asarray`` 로 옮겨 쓴다.

좌표 규약
---------
- 격자 배열은 ``[y, x]`` (shape ``(H, W)``).
- 도형은 **셀 인덱스 = 점** 으로 해석한다. 즉 셀 ``(i, j)`` 는 점 ``(i, j)`` 가 도형 안에
  있을 때 칠해진다(경계 포함). 그래서 ``x' = W-1-x`` 로 뒤집은 도형은 정확히 거울상 래스터가 된다.
  - ``rect``    : ``x <= i < x+w`` 그리고 ``y <= j < y+h`` 인 셀 (w×h 개).
  - ``circle``  : ``(i-x)² + (j-y)² <= r²`` 인 셀. 중심은 실수여도 된다(예: 255.5).
  - ``line``    : 선분 ``(x1,y1)-(x2,y2)`` 까지 거리가 ``width/2`` 이하인 셀(끝이 둥근 캡슐).
  - ``polygon`` : 다각형 안쪽 + 변 위의 셀 (짝-홀 규칙).
  - ``fill``    : 전체.
- 지형 값: 0 빈 땅 / 1 벽 / 2 물 / 3 진흙.

래스터 덮어쓰기 규칙
--------------------
- ``terrain_raster`` 가 있으면 ``terrain_shapes`` 를 그린 뒤 **통째로** 덮어쓴다.
- ``food_raster`` 가 있으면 ``food_sources`` 를 채운 뒤 먹이량을 **통째로** 덮어쓴다
  (``source_id``·``infinite`` 는 먹이원 원 그대로 남는다. 일부 먹힌 상태도 그대로 저장된다).
- 벽·물 셀의 먹이는 항상 0.
"""
from __future__ import annotations

import base64
import copy
import json
import math
import zlib
from pathlib import Path

import numpy as np

from .config import EMPTY, MUD, WALL, WATER

__all__ = [
    "FORMAT", "VERSION", "KINDS", "CHALLENGE_TYPES", "PRESET_MAP_DIR", "PRESET_BLUEPRINT_DIR",
    "PRESET_ORDER", "rasterize", "shape_mask", "passable_mask", "encode_raster", "decode_raster",
    "load_map", "save_map", "validate_map", "make_map_dict", "blank_map", "list_presets",
    "mirror_left_to_right", "mirror_x", "mirror_nest_x", "dumps_json",
]

FORMAT = "ant_kingdom.map"
VERSION = 1
KINDS = ("ecosystem", "battle", "challenge")
CHALLENGE_TYPES = ("double_bridge", "double_bridge_late", "maze", "detour")
SHAPE_TYPES = ("fill", "rect", "circle", "line", "polygon")

_ROOT = Path(__file__).resolve().parent.parent
PRESET_MAP_DIR = _ROOT / "presets" / "maps"
PRESET_BLUEPRINT_DIR = _ROOT / "presets" / "blueprints"

# 목록에 보여 줄 순서 (명세 10장 표 순서). 여기 없는 파일은 이름순으로 뒤에 붙는다.
PRESET_ORDER = (
    "empty", "rich", "barren", "open_field", "double_bridge", "double_bridge_late",
    "maze_easy", "maze_normal", "maze_hard", "mud_shortcut", "sym_plain", "sym_canyon",
)

DEFAULT_SOURCE_R = 5.0
DEFAULT_SOURCE_AMOUNT = 30.0
_EPS = 1e-9


# ---------------------------------------------------------------------------
# 내부 도우미
# ---------------------------------------------------------------------------
def _to_host(a) -> np.ndarray:
    """NumPy 배열로 (CuPy 배열이 와도 받아 준다)."""
    if isinstance(a, np.ndarray):
        return a
    if hasattr(a, "get") and hasattr(a, "shape"):      # cupy.ndarray
        return a.get()
    return np.asarray(a)


def _num(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError(f"맵 형식 오류: {what} 는 숫자여야 합니다 (받은 값: {v!r})")
    v = float(v)
    if not math.isfinite(v):
        raise ValueError(f"맵 형식 오류: {what} 가 유한한 수가 아닙니다")
    return v


def _plain(v: float):
    """정수로 떨어지는 값은 int 로 (JSON 을 읽기 좋게)."""
    v = float(v)
    return int(v) if v == int(v) else v


def _seg_dist2(px, py, x1, y1, x2, y2):
    """점 격자 (px, py) 에서 선분까지 거리의 제곱."""
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 <= 0.0:
        return (px - x1) ** 2 + (py - y1) ** 2
    t = ((px - x1) * dx + (py - y1) * dy) / l2
    t = np.clip(t, 0.0, 1.0)
    return (px - (x1 + t * dx)) ** 2 + (py - (y1 + t * dy)) ** 2


def _bbox(x0: float, y0: float, x1: float, y1: float, w: int, h: int):
    """닫힌 구간 [x0,x1]×[y0,y1] 을 덮는 셀 범위 (반열림 슬라이스)."""
    ix0 = max(0, int(math.floor(x0)))
    iy0 = max(0, int(math.floor(y0)))
    ix1 = min(w, int(math.ceil(x1)) + 1)
    iy1 = min(h, int(math.ceil(y1)) + 1)
    return ix0, iy0, ix1, iy1


# ---------------------------------------------------------------------------
# 도형 → 마스크
# ---------------------------------------------------------------------------
def shape_mask(shape: dict, w: int, h: int) -> np.ndarray:
    """도형 하나가 덮는 셀의 bool (H, W) 마스크. ``value`` 키는 보지 않는다.

    ``terrain_shapes`` 항목뿐 아니라 과제의 ``gate`` / ``block`` 도형에도 쓴다.
    """
    w, h = int(w), int(h)
    mask = np.zeros((h, w), dtype=bool)
    t = shape.get("type")
    if t == "fill":
        mask[:] = True
    elif t == "rect":
        x, y = _num(shape["x"], "rect.x"), _num(shape["y"], "rect.y")
        rw, rh = _num(shape["w"], "rect.w"), _num(shape["h"], "rect.h")
        x0 = min(w, max(0, int(math.ceil(x))))
        x1 = min(w, max(0, int(math.ceil(x + rw))))
        y0 = min(h, max(0, int(math.ceil(y))))
        y1 = min(h, max(0, int(math.ceil(y + rh))))
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = True
    elif t == "circle":
        cx, cy = _num(shape["x"], "circle.x"), _num(shape["y"], "circle.y")
        r = _num(shape["r"], "circle.r")
        if r >= 0.0:
            x0, y0, x1, y1 = _bbox(cx - r, cy - r, cx + r, cy + r, w, h)
            if x1 > x0 and y1 > y0:
                dx = np.arange(x0, x1, dtype=np.float64) - cx
                dy = np.arange(y0, y1, dtype=np.float64) - cy
                mask[y0:y1, x0:x1] = (dx[None, :] ** 2 + dy[:, None] ** 2) <= r * r + _EPS
    elif t == "line":
        xa, ya = _num(shape["x1"], "line.x1"), _num(shape["y1"], "line.y1")
        xb, yb = _num(shape["x2"], "line.x2"), _num(shape["y2"], "line.y2")
        half = max(0.0, _num(shape.get("width", 1), "line.width")) / 2.0
        x0, y0, x1, y1 = _bbox(min(xa, xb) - half, min(ya, yb) - half,
                               max(xa, xb) + half, max(ya, yb) + half, w, h)
        if x1 > x0 and y1 > y0:
            px = np.arange(x0, x1, dtype=np.float64)[None, :]
            py = np.arange(y0, y1, dtype=np.float64)[:, None]
            mask[y0:y1, x0:x1] = _seg_dist2(px, py, xa, ya, xb, yb) <= half * half + _EPS
    elif t == "polygon":
        pts = [(_num(p[0], "polygon.x"), _num(p[1], "polygon.y")) for p in shape["points"]]
        if len(pts) >= 3:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0, y0, x1, y1 = _bbox(min(xs), min(ys), max(xs), max(ys), w, h)
            if x1 > x0 and y1 > y0:
                px = np.arange(x0, x1, dtype=np.float64)[None, :]
                py = np.arange(y0, y1, dtype=np.float64)[:, None]
                inside = np.zeros((y1 - y0, x1 - x0), dtype=bool)
                edge = np.zeros_like(inside)
                n = len(pts)
                for i in range(n):
                    xa, ya = pts[i]
                    xb, yb = pts[(i + 1) % n]
                    if ya != yb:
                        cross = ((ya > py) != (yb > py)) & (px < (xb - xa) * (py - ya) / (yb - ya) + xa)
                        inside ^= cross
                    edge |= _seg_dist2(px, py, xa, ya, xb, yb) <= 1e-12
                mask[y0:y1, x0:x1] = inside | edge
    else:
        raise ValueError(f"맵 형식 오류: 알 수 없는 도형 종류 {t!r}")
    return mask


def passable_mask(terrain) -> np.ndarray:
    """통과 가능한 셀(빈 땅·진흙) bool (H, W)."""
    t = _to_host(terrain)
    return (t != WALL) & (t != WATER)


# ---------------------------------------------------------------------------
# 래스터 인코딩 (zlib + base64, C 순서, 리틀 엔디언)
# ---------------------------------------------------------------------------
def encode_raster(arr) -> str:
    a = np.ascontiguousarray(_to_host(arr))
    a = a.astype(a.dtype.newbyteorder("<"), copy=False)
    return base64.b64encode(zlib.compress(a.tobytes(), 9)).decode("ascii")


def decode_raster(s: str, dtype, shape) -> np.ndarray:
    """``encode_raster`` 의 역. 쓰기 가능한 새 배열을 돌려준다."""
    try:
        raw = zlib.decompress(base64.b64decode(s))
    except Exception as e:
        raise ValueError(f"맵 형식 오류: 래스터를 풀 수 없습니다 ({type(e).__name__})") from e
    dt = np.dtype(dtype)
    shape = tuple(int(v) for v in shape)
    n = int(np.prod(shape)) if shape else 1
    if len(raw) != n * dt.itemsize:
        raise ValueError(
            f"맵 형식 오류: 래스터 크기가 맞지 않습니다 (바이트 {len(raw)}, 기대 {n * dt.itemsize})")
    a = np.frombuffer(raw, dtype=dt.newbyteorder("<")).reshape(shape)
    return a.astype(dt, copy=True)


# ---------------------------------------------------------------------------
# 검증·정규화
# ---------------------------------------------------------------------------
def _norm_nest(n) -> dict:
    if isinstance(n, dict):
        return {"x": _plain(_num(n["x"], "nest.x")), "y": _plain(_num(n["y"], "nest.y"))}
    return {"x": _plain(_num(n[0], "nest.x")), "y": _plain(_num(n[1], "nest.y"))}


def _norm_source(s: dict) -> dict:
    return {
        "x": _plain(_num(s["x"], "food_source.x")),
        "y": _plain(_num(s["y"], "food_source.y")),
        "r": _plain(_num(s.get("r", DEFAULT_SOURCE_R), "food_source.r")),
        "amount": _plain(_num(s.get("amount", DEFAULT_SOURCE_AMOUNT), "food_source.amount")),
        "infinite": bool(s.get("infinite", False)),
    }


def _check_shape(s, where: str) -> None:
    """도형 dict 의 종류·필수 키·숫자를 검사한다 (작은 격자에 한 번 그려 본다)."""
    if not isinstance(s, dict) or s.get("type") not in SHAPE_TYPES:
        raise ValueError(f"맵 형식 오류: {where} 의 type 은 {SHAPE_TYPES} 중 하나여야 합니다")
    try:
        shape_mask(s, 8, 8)
    except KeyError as e:
        raise ValueError(f"맵 형식 오류: {where} 에 {e.args[0]!r} 키가 없습니다") from e
    except (TypeError, IndexError) as e:
        raise ValueError(f"맵 형식 오류: {where} 의 좌표가 잘못됐습니다 ({e})") from e


def validate_map(map_dict: dict) -> dict:
    """맵 dict 를 검사하고 빠진 키를 기본값으로 채운 **새 dict** 를 돌려준다.

    형식이 틀리면 ``ValueError``. 모르는 키(예: ``meta``)는 그대로 둔다.
    """
    if not isinstance(map_dict, dict):
        raise ValueError("맵 형식 오류: 최상위가 객체(dict)가 아닙니다")
    d = copy.deepcopy(map_dict)
    fmt = d.setdefault("format", FORMAT)
    if fmt != FORMAT:
        raise ValueError(f"맵 형식 오류: format 이 {FORMAT!r} 가 아닙니다 ({fmt!r})")
    ver = d.setdefault("version", VERSION)
    if not isinstance(ver, int) or ver < 1 or ver > VERSION:
        raise ValueError(f"맵 형식 오류: 지원하지 않는 version {ver!r}")
    d.setdefault("name", "이름 없는 맵")
    d.setdefault("description", "")
    kind = d.setdefault("kind", "ecosystem")
    if kind not in KINDS:
        raise ValueError(f"맵 형식 오류: kind 는 {KINDS} 중 하나여야 합니다 ({kind!r})")
    for key, default in (("width", 512), ("height", 384)):
        v = d.setdefault(key, default)
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not (8 <= int(v) <= 4096):
            raise ValueError(f"맵 형식 오류: {key} 는 8~4096 정수여야 합니다 ({v!r})")
        d[key] = int(v)
    w, h = d["width"], d["height"]

    shapes = d.setdefault("terrain_shapes", [])
    if not isinstance(shapes, list):
        raise ValueError("맵 형식 오류: terrain_shapes 는 목록이어야 합니다")
    for i, s in enumerate(shapes):
        _check_shape(s, f"terrain_shapes[{i}]")
        v = s.get("value", WALL)
        if isinstance(v, bool) or v not in (EMPTY, WALL, WATER, MUD):
            raise ValueError(f"맵 형식 오류: terrain_shapes[{i}].value 는 0~3 이어야 합니다 ({v!r})")
    for key in ("terrain_raster", "food_raster"):
        if key in d and d[key] is None:
            del d[key]
        if key in d and not isinstance(d[key], str):
            raise ValueError(f"맵 형식 오류: {key} 는 문자열이어야 합니다")

    try:
        d["nests"] = [_norm_nest(n) for n in d.get("nests", [])]
        d["food_sources"] = [_norm_source(s) for s in d.get("food_sources", [])]
    except (KeyError, IndexError, TypeError) as e:
        raise ValueError(f"맵 형식 오류: nests / food_sources 항목이 잘못됐습니다 ({e!r})") from e
    for n in d["nests"]:
        if not (0 <= n["x"] < w and 0 <= n["y"] < h):
            raise ValueError(f"맵 형식 오류: 둥지 {n} 가 맵 밖입니다")
    for s in d["food_sources"]:
        if s["r"] < 0 or s["amount"] < 0:
            raise ValueError(f"맵 형식 오류: 먹이원 {s} 의 r / amount 가 음수입니다")

    if not isinstance(d.setdefault("settings", {}), dict):
        raise ValueError("맵 형식 오류: settings 는 객체여야 합니다")
    ch = d.get("challenge")
    if ch is None:
        d.pop("challenge", None)
    else:
        if not isinstance(ch, dict):
            raise ValueError("맵 형식 오류: challenge 는 객체여야 합니다")
        if ch.get("type") not in CHALLENGE_TYPES:
            raise ValueError(f"맵 형식 오류: challenge.type 은 {CHALLENGE_TYPES} 중 하나여야 합니다")
        for key in ("gate", "block"):
            if key in ch and ch[key] is None:
                del ch[key]
            if key in ch:
                _check_shape(ch[key], f"challenge.{key}")
        for key in ("short_region", "long_region"):
            if key in ch and (not isinstance(ch[key], (list, tuple)) or len(ch[key]) != 4):
                raise ValueError(f"맵 형식 오류: challenge.{key} 는 [x, y, w, h] 여야 합니다")
    return d


# ---------------------------------------------------------------------------
# 맵 dict → 배열
# ---------------------------------------------------------------------------
def _terrain_from(d: dict) -> np.ndarray:
    w, h = d["width"], d["height"]
    terrain = np.zeros((h, w), dtype=np.uint8)
    for s in d["terrain_shapes"]:
        terrain[shape_mask(s, w, h)] = int(s.get("value", WALL))
    if "terrain_raster" in d:
        terrain = decode_raster(d["terrain_raster"], np.uint8, (h, w))
        if terrain.max(initial=0) > MUD:
            raise ValueError("맵 형식 오류: terrain_raster 에 0~3 밖의 값이 있습니다")
    return terrain


def _sources_into(d: dict, terrain: np.ndarray):
    w, h = d["width"], d["height"]
    free = passable_mask(terrain)
    food = np.zeros((h, w), dtype=np.float32)
    source_id = np.full((h, w), -1, dtype=np.int16)
    infinite = np.zeros((h, w), dtype=bool)
    for i, s in enumerate(d["food_sources"]):
        m = shape_mask({"type": "circle", "x": s["x"], "y": s["y"], "r": s["r"]}, w, h) & free
        food[m] = s["amount"]
        source_id[m] = i
        infinite[m] = s["infinite"]
    return food, source_id, infinite, free


def rasterize(map_dict: dict) -> dict:
    """맵 dict → ``{"terrain": uint8, "food": float32, "source_id": int16(-1=없음), "infinite": bool}``.

    모두 shape ``(H, W)``. 먹이원은 원(반지름 r) 안의 통과 가능 셀에 ``amount`` 씩 채우고
    ``source_id`` 에 먹이원 번호를 적는다(겹치면 뒤의 먹이원이 이긴다).
    """
    d = validate_map(map_dict)
    terrain = _terrain_from(d)
    food, source_id, infinite, free = _sources_into(d, terrain)
    if "food_raster" in d:
        food = decode_raster(d["food_raster"], np.float32, (d["height"], d["width"]))
        np.nan_to_num(food, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        np.maximum(food, 0.0, out=food)
        food[~free] = 0.0
    return {"terrain": terrain, "food": food, "source_id": source_id, "infinite": infinite}


# ---------------------------------------------------------------------------
# 파일 입출력
# ---------------------------------------------------------------------------
def _has_dict(o) -> bool:
    if isinstance(o, dict):
        return True
    if isinstance(o, (list, tuple)):
        return any(_has_dict(v) for v in o)
    return False


def dumps_json(obj, indent: int = 2, width: int = 160) -> str:
    """사람이 읽기 좋은 JSON 문자열.

    ``json.dumps(indent=2)`` 와 같은 들여쓰기지만, 안에 객체가 없는 짧은 묶음
    (도형 하나, 좌표 목록, 유전자 표 등)은 한 줄에 쓴다. 한글은 그대로 둔다.
    """
    def inline(o) -> str:
        return json.dumps(o, ensure_ascii=False, separators=(", ", ": "))

    def rec(o, level: int) -> str:
        pad = " " * (indent * level)
        inner = " " * (indent * (level + 1))
        if isinstance(o, dict) and o:
            flat = not any(_has_dict(v) for v in o.values())
            if level > 0 and flat:
                s = inline(o)
                if len(pad) + len(s) <= width:
                    return s
            items = [f"{inner}{json.dumps(str(k), ensure_ascii=False)}: {rec(v, level + 1)}"
                     for k, v in o.items()]
            return "{\n" + ",\n".join(items) + "\n" + pad + "}"
        if isinstance(o, (list, tuple)) and o:
            if not _has_dict(o):
                s = inline(o)
                if len(pad) + len(s) <= width:
                    return s
            items = [inner + rec(v, level + 1) for v in o]
            return "[\n" + ",\n".join(items) + "\n" + pad + "]"
        return inline(o)

    return rec(obj, 0) + "\n"


def _resolve(path_or_name) -> Path:
    p = Path(path_or_name)
    if p.is_file():
        return p
    name = p.name
    stem = name[:-5] if name.lower().endswith(".json") else name
    cand = PRESET_MAP_DIR / f"{stem}.json"
    if cand.is_file():
        return cand
    raise FileNotFoundError(f"맵을 찾을 수 없습니다: {path_or_name!r} (파일도 프리셋 이름도 아님)")


def load_map(path_or_name) -> dict:
    """맵 JSON 을 읽어 검증된 dict 로. 파일 경로 또는 프리셋 이름(파일명 stem, 예 ``"empty"``).

    이미 dict 를 받으면 검증만 해서(복사본) 돌려준다.
    """
    if isinstance(path_or_name, dict):
        return validate_map(path_or_name)
    path = _resolve(path_or_name)
    with open(path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"맵 형식 오류: JSON 을 읽을 수 없습니다 ({path.name}: {e})") from e
    return validate_map(data)


def save_map(path, map_dict: dict) -> None:
    """맵 dict 를 JSON 으로 저장 (검증 후, 읽기 좋은 들여쓰기, 한글 그대로)."""
    d = validate_map(map_dict)
    path = Path(path)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(dumps_json(d))


def make_map_dict(terrain, food, nests, food_sources, name: str = "사용자 맵",
                  kind: str = "ecosystem", settings: dict | None = None,
                  challenge: dict | None = None, description: str = "") -> dict:
    """현재 지형·먹이 배열로 맵 dict 를 만든다 (UI "맵만 저장"용).

    - ``terrain`` uint8 (H, W) 는 ``terrain_raster`` 로 통째로 저장한다(전부 빈 땅이면 생략).
    - ``food_sources`` 는 ``{"x","y","r","amount","infinite"}`` 목록(``alive`` 가 False 인 항목은 버림).
    - ``food`` float32 (H, W) 가 먹이원만으로 만든 결과와 다르면(붓으로 칠했거나 일부 먹힘)
      ``food_raster`` 로 통째로 저장한다. ``food`` 가 None 이면 먹이원만 저장한다.
    - ``rasterize(make_map_dict(...))`` 는 같은 terrain / food 를 돌려준다(벽·물 위 먹이는 0).
    """
    terrain = np.ascontiguousarray(_to_host(terrain)).astype(np.uint8, copy=False)
    if terrain.ndim != 2:
        raise ValueError("terrain 은 (H, W) 배열이어야 합니다")
    h, w = terrain.shape
    d: dict = {
        "format": FORMAT, "version": VERSION,
        "name": str(name), "description": str(description), "kind": kind,
        "width": int(w), "height": int(h),
        "terrain_shapes": [],
    }
    if terrain.any():
        d["terrain_raster"] = encode_raster(terrain)
    d["nests"] = [_norm_nest(n) for n in (nests or [])]
    d["food_sources"] = [_norm_source(s) for s in (food_sources or [])
                         if not (isinstance(s, dict) and s.get("alive", True) is False)]
    d["settings"] = dict(settings or {})
    if challenge:
        d["challenge"] = copy.deepcopy(challenge)
    if food is not None:
        food = np.ascontiguousarray(_to_host(food)).astype(np.float32, copy=True)
        if food.shape != (h, w):
            raise ValueError("food 는 terrain 과 같은 (H, W) 배열이어야 합니다")
        base, _, _, free = _sources_into(d, terrain)
        food[~free] = 0.0
        if not np.array_equal(base, food):
            d["food_raster"] = encode_raster(food)
    return validate_map(d)


def blank_map(width: int = 512, height: int = 384, name: str = "새 맵", kind: str = "ecosystem") -> dict:
    """아무것도 없는 맵 dict (둥지는 가운데; battle 이면 좌우 거울 대칭 2개)."""
    cy = height // 2
    if kind == "battle":
        x0 = max(8, width // 7)
        nests = [{"x": x0, "y": cy}, {"x": width - x0, "y": cy}]     # 연속 좌표 거울 (mirror_nest_x)
    else:
        nests = [{"x": width // 2, "y": cy}]
    return validate_map({
        "format": FORMAT, "version": VERSION, "name": name, "description": "", "kind": kind,
        "width": int(width), "height": int(height), "terrain_shapes": [],
        "nests": nests, "food_sources": [], "settings": {},
    })


def list_presets(kind: str | None = None) -> list[dict]:
    """프리셋 맵 목록 ``[{"id": stem, "name", "kind", "path", "description", "challenge"}]``.

    ``kind`` 를 주면 그 종류만. 순서는 ``PRESET_ORDER`` (나머지는 이름순). 깨진 파일은 건너뛴다.
    """
    out = []
    if not PRESET_MAP_DIR.is_dir():
        return out
    order = {s: i for i, s in enumerate(PRESET_ORDER)}
    paths = sorted(PRESET_MAP_DIR.glob("*.json"), key=lambda p: (order.get(p.stem, len(order)), p.stem))
    for p in paths:
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or data.get("format", FORMAT) != FORMAT:
                continue
            k = data.get("kind", "ecosystem")
            if kind is not None and k != kind:
                continue
            ch = data.get("challenge")
            out.append({
                "id": p.stem, "name": data.get("name", p.stem), "kind": k, "path": str(p),
                "description": data.get("description", ""),
                "challenge": ch.get("type") if isinstance(ch, dict) else None,
            })
        except (OSError, ValueError):
            continue
    return out


# ---------------------------------------------------------------------------
# 좌우 대칭
# ---------------------------------------------------------------------------
def mirror_x(x, width: int):
    """x 좌표의 거울상 ``W-1-x`` (셀 인덱스 기준)."""
    return (int(width) - 1) - x


def mirror_nest_x(x, width: int):
    """둥지 x 좌표의 거울상 ``W - x``.

    둥지는 개미의 연속 좌표(셀 i = [i, i+1))로 쓰이므로 셀 인덱스 거울(``W-1-x``)과 다르다.
    """
    return float(width) - x


def mirror_left_to_right(terrain, food=None) -> None:
    """"좌우 대칭": 왼쪽 절반을 오른쪽에 거울로 복사한다 (제자리 수정).

    열 ``x`` (``x < W//2``)의 내용이 열 ``W-1-x`` 로 간다. 폭이 홀수면 가운데 열은 그대로.
    (H, W) 꼴이면 어떤 배열이든 된다(NumPy·CuPy 모두).
    """
    for a in (terrain, food):
        if a is None:
            continue
        w = a.shape[-1]
        half = w // 2
        if half > 0:
            a[..., w - half:] = a[..., :half][..., ::-1]
