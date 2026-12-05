"""도전 과제 (명세 10장): 다익스트라·경로 유틸 + 과제 러너.

앞부분은 순수 유틸(지형 배열만 다루는 NumPy 코드, backend 불필요):
  ``dijkstra_field`` / ``shortest_time`` / ``map_shortest_time`` — 이론 최단 이동 tick,
  ``nest_mask`` / ``food_mask`` / ``region_mask`` — 출발·도착·구역 마스크,
  ``trace_path`` / ``detour_block_shape`` — 최단 경로 셀과 그 중간을 막는 벽 도형,
  ``make_maze`` / ``maze_layout`` — DFS 격자 미로.
(유틸 함수의 이름·시그니처는 프리셋 생성 스크립트와 테스트가 쓰므로 바꾸지 않는다.)

뒷부분(파일 아래쪽 "과제 러너")은 시뮬레이션에 붙어 매 tick 측정하는 ``ChallengeRunner``,
최고 기록 저장(``load_records`` / ``save_record``), 헤드리스 실행(``run_challenge``)이다.

이동 비용 모델 (``dijkstra_field``)
-----------------------------------
- 속도 1.0 기준 tick. 벽·물은 통과 불가(inf).
- 16-이웃: 직교 4(길이 1) + 대각 4(√2) + 나이트 이동 8(√5). 직선 거리 대비 오차 ≤ 2.8%.
- 비용은 "들어가는 셀" 기준: 진흙 셀로 들어가면 ×``mud_cost``. 나이트 이동은 지나가는 두 셀과
  도착 셀을 1:1:2 로 평균한다(경로 전체로는 구간 길이 가중과 같다).
- 대각 이동은 양옆 두 셀이, 나이트 이동은 지나가는 두 셀이 모두 통과 가능해야 한다(모서리 끼어들기 금지).
"""
from __future__ import annotations

import heapq
import math
import random as _pyrandom

import numpy as np

from . import mapio
from .config import EMPTY, MUD, WALL, WATER

_SQRT2 = math.sqrt(2.0)
_SQRT5 = math.sqrt(5.0)
_PAD = 2    # 나이트 이동이 맵 밖을 보지 않게 두르는 벽 두께


# ---------------------------------------------------------------------------
# 이동 표
# ---------------------------------------------------------------------------
def _moves():
    """(dx, dy, 길이, [지나가는 셀 (dx, dy) 2개] 또는 None) 16개. 순서는 고정(결정성)."""
    out = []
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        out.append((dx, dy, 1.0, None))
    for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        out.append((dx, dy, _SQRT2, ((dx, 0), (0, dy))))
    for sx in (1, -1):
        for sy in (1, -1):
            out.append((2 * sx, sy, _SQRT5, ((sx, 0), (sx, sy))))
            out.append((sx, 2 * sy, _SQRT5, ((0, sy), (sx, sy))))
    return out


_MOVES = _moves()


def _padded(terrain, mud_cost: float):
    """벽으로 두른 통과 가능 맵과 셀 비용 (둘 다 1차원으로 편 것), 패딩된 폭."""
    t = mapio._to_host(terrain)
    if t.ndim != 2:
        raise ValueError("terrain 은 (H, W) 배열이어야 합니다")
    h, w = t.shape
    wp = w + 2 * _PAD
    free = np.zeros((h + 2 * _PAD, wp), dtype=bool)
    free[_PAD:-_PAD, _PAD:-_PAD] = (t != WALL) & (t != WATER)
    cost = np.ones((h + 2 * _PAD, wp), dtype=np.float64)
    cost[_PAD:-_PAD, _PAD:-_PAD][t == MUD] = float(mud_cost)
    return free.ravel(), cost.ravel(), wp, h, w


def _edge_weights(free: np.ndarray, cost: np.ndarray, wp: int):
    """이동별 (오프셋, 셀마다 그 이동의 비용; 불가능하면 inf)."""
    offs = np.empty(len(_MOVES), dtype=np.int64)
    ew = np.empty((len(_MOVES), free.size), dtype=np.float64)
    for m, (dx, dy, length, via) in enumerate(_MOVES):
        off = dy * wp + dx
        offs[m] = off
        ok = free & np.roll(free, -off)
        c_dst = np.roll(cost, -off)
        if via is None:
            wgt = length * c_dst
        else:
            o1 = via[0][1] * wp + via[0][0]
            o2 = via[1][1] * wp + via[1][0]
            ok &= np.roll(free, -o1) & np.roll(free, -o2)
            if length == _SQRT2:
                wgt = length * c_dst
            else:
                wgt = length * 0.25 * (np.roll(cost, -o1) + np.roll(cost, -o2) + 2.0 * c_dst)
        ew[m] = np.where(ok, wgt, np.inf)
    return offs, ew


def _pad_mask(mask, h: int, w: int, what: str) -> np.ndarray:
    m = mapio._to_host(mask).astype(bool, copy=False)
    if m.shape != (h, w):
        raise ValueError(f"{what} 의 shape 이 terrain 과 다릅니다: {m.shape} != {(h, w)}")
    out = np.zeros((h + 2 * _PAD, w + 2 * _PAD), dtype=bool)
    out[_PAD:-_PAD, _PAD:-_PAD] = m
    return out.ravel()


def _solve(terrain, start_mask, mud_cost: float, goal_mask=None):
    """버킷 다익스트라(Dial). 최소 간선 비용 폭의 버킷을 한꺼번에 확정하므로 결과는
    heapq 다익스트라와 같고, 버킷 안의 완화는 NumPy 로 한 번에 한다.

    반환: (패딩된 거리 1차원 배열, h, w, 목표에 처음 닿은 거리 또는 inf)
    """
    mud_cost = float(mud_cost)
    if not (mud_cost > 0.0) or not math.isfinite(mud_cost):
        raise ValueError("mud_cost 는 양의 유한한 수여야 합니다")
    free, cost, wp, h, w = _padded(terrain, mud_cost)
    offs, ew = _edge_weights(free, cost, wp)
    delta = min(1.0, mud_cost)                 # 가장 싼 간선
    inv = 1.0 / delta
    dist = np.full(free.size, np.inf, dtype=np.float64)
    settled = np.zeros(free.size, dtype=bool)
    start = np.flatnonzero(_pad_mask(start_mask, h, w, "start_mask") & free)
    goal = None if goal_mask is None else (_pad_mask(goal_mask, h, w, "goal_mask") & free)
    best_goal = math.inf
    if start.size == 0 or (goal is not None and not goal.any()):
        return dist, h, w, best_goal
    dist[start] = 0.0
    buckets: dict[int, list] = {0: [start]}
    while buckets:
        k = min(buckets)
        cand = np.concatenate(buckets.pop(k))
        cand = cand[~settled[cand]]
        if cand.size == 0:
            continue
        cand = np.unique(cand)
        settled[cand] = True
        d = dist[cand]
        if goal is not None:
            g = goal[cand]
            if g.any():
                best_goal = float(d[g].min())
                break
        tgt = cand[None, :] + offs[:, None]
        nd = d[None, :] + ew[:, cand]
        better = nd < dist[tgt]
        if not better.any():
            continue
        ft = tgt[better]
        fn = nd[better]
        np.minimum.at(dist, ft, fn)
        nb = np.floor(dist[ft] * inv).astype(np.int64)
        np.maximum(nb, k, out=nb)              # 부동소수 경계 방어 (이미 지난 버킷으로 가지 않게)
        for b in np.unique(nb).tolist():
            buckets.setdefault(b, []).append(ft[nb == b])
    return dist, h, w, best_goal


# ---------------------------------------------------------------------------
# 공개 API
# ---------------------------------------------------------------------------
def dijkstra_field(terrain, start_mask, mud_cost: float = 2.0) -> np.ndarray:
    """``start_mask`` (True 셀, 비용 0)에서 모든 셀까지의 최단 이동 tick. float32 (H, W).

    속도 1.0 기준. 벽·물과 닿을 수 없는 셀은 inf. 512×384 에서 0.1~0.5초.
    """
    dist, h, w, _ = _solve(terrain, start_mask, mud_cost)
    return dist.reshape(h + 2 * _PAD, w + 2 * _PAD)[_PAD:-_PAD, _PAD:-_PAD].astype(np.float32)


def shortest_time(terrain, start_mask, goal_mask, mud_cost: float = 2.0) -> float:
    """``start_mask`` 에서 ``goal_mask`` 의 가장 가까운 셀까지 최단 이동 tick (닿을 수 없으면 inf)."""
    return _solve(terrain, start_mask, mud_cost, goal_mask)[3]


def dijkstra_field_ref(terrain, start_mask, mud_cost: float = 2.0) -> np.ndarray:
    """``dijkstra_field`` 와 같은 규칙의 heapq 참조 구현 (느림: 검증·작은 격자용)."""
    free, cost, wp, h, w = _padded(terrain, float(mud_cost))
    free_l = free.tolist()
    cost_l = cost.tolist()
    moves = []
    for dx, dy, length, via in _MOVES:
        off = dy * wp + dx
        if via is None:
            moves.append((off, length, 0, 0, 0))
        else:
            kind = 1 if length == _SQRT2 else 2
            moves.append((off, length, via[0][1] * wp + via[0][0], via[1][1] * wp + via[1][0], kind))
    dist = [math.inf] * len(free_l)
    heap = []
    for i in np.flatnonzero(_pad_mask(start_mask, h, w, "start_mask") & free).tolist():
        dist[i] = 0.0
        heap.append((0.0, i))
    heapq.heapify(heap)
    while heap:
        d, i = heapq.heappop(heap)
        if d > dist[i]:
            continue
        for off, length, o1, o2, kind in moves:
            j = i + off
            if not free_l[j]:
                continue
            if kind == 0:
                nd = d + length * cost_l[j]
            else:
                if not (free_l[i + o1] and free_l[i + o2]):
                    continue
                if kind == 1:
                    nd = d + length * cost_l[j]
                else:
                    nd = d + length * 0.25 * (cost_l[i + o1] + cost_l[i + o2] + 2.0 * cost_l[j])
            if nd < dist[j]:
                dist[j] = nd
                heapq.heappush(heap, (nd, j))
    out = np.asarray(dist, dtype=np.float64).reshape(h + 2 * _PAD, w + 2 * _PAD)
    return out[_PAD:-_PAD, _PAD:-_PAD].astype(np.float32)


def nest_mask(w: int, h: int, x: float, y: float, r: float = 6.0) -> np.ndarray:
    """둥지 원(중심 (x, y), 반지름 r) 안의 셀 bool (H, W)."""
    return mapio.shape_mask({"type": "circle", "x": x, "y": y, "r": r}, w, h)


def food_mask(food, min_amount: float = 0.25, source_id=None, source: int | None = None) -> np.ndarray:
    """먹이가 ``min_amount`` 이상 있는 셀 bool (H, W).

    ``source_id`` 배열과 ``source`` 번호를 주면 그 먹이원에 속한 셀만.
    """
    m = mapio._to_host(food) >= float(min_amount)
    if source is not None:
        if source_id is None:
            raise ValueError("source 를 고르려면 source_id 배열이 필요합니다")
        m = m & (mapio._to_host(source_id) == int(source))
    return m


def map_shortest_time(map_data, nest: int = 0, source: int | None = None, nest_radius: float = 6.0,
                      mud_cost: float = 2.0, terrain=None) -> float:
    """맵(dict 또는 프리셋 이름)에서 둥지 원 → 먹이 셀까지의 이론 최단 **편도** tick.

    ``source`` 가 None 이면 가장 가까운 먹이, 번호를 주면 그 먹이원. ``terrain`` 을 주면 맵의
    지형 대신 그 배열을 쓴다(과제의 gate/block 을 적용한 뒤 다시 잴 때).
    """
    d = mapio.load_map(map_data)
    ras = mapio.rasterize(d)
    t = ras["terrain"] if terrain is None else mapio._to_host(terrain)
    nx, ny = d["nests"][nest]["x"], d["nests"][nest]["y"]
    start = nest_mask(d["width"], d["height"], nx, ny, nest_radius)
    goal = food_mask(ras["food"], source_id=ras["source_id"], source=source)
    return shortest_time(t, start, goal, mud_cost)


def trace_path(terrain, field, goal_xy, mud_cost: float = 2.0) -> np.ndarray:
    """거리장 ``field`` (``dijkstra_field`` 결과)을 거슬러 출발 셀 → ``goal_xy`` 까지의 최단 경로 셀.

    int32 (K, 2) = [(x, y), …] (출발 쪽이 먼저). 닿을 수 없으면 길이 0.
    우회 과제에서 "경로 중간"을 자동으로 고를 때 쓴다.
    """
    free, cost, wp, h, w = _padded(terrain, float(mud_cost))
    f = np.full((h + 2 * _PAD, wp), np.inf, dtype=np.float64)
    f[_PAD:-_PAD, _PAD:-_PAD] = mapio._to_host(field)
    f = f.ravel()
    gx, gy = int(goal_xy[0]), int(goal_xy[1])
    if not (0 <= gx < w and 0 <= gy < h):
        return np.zeros((0, 2), dtype=np.int32)
    cur = (gy + _PAD) * wp + (gx + _PAD)
    if not math.isfinite(f[cur]):
        return np.zeros((0, 2), dtype=np.int32)
    path = [cur]
    for _ in range(free.size):
        if f[cur] <= 0.0:
            break
        best, best_err = -1, math.inf
        for dx, dy, length, via in _MOVES:
            prev = cur - (dy * wp + dx)            # prev → cur 가 (dx, dy) 이동
            if not free[prev] or not math.isfinite(f[prev]):
                continue
            if via is None:
                wgt = length * cost[cur]
            else:
                a = prev + via[0][1] * wp + via[0][0]
                b = prev + via[1][1] * wp + via[1][0]
                if not (free[a] and free[b]):
                    continue
                wgt = length * cost[cur] if length == _SQRT2 else length * 0.25 * (cost[a] + cost[b] + 2.0 * cost[cur])
            err = abs(f[prev] + wgt - f[cur])
            if err < best_err and f[prev] < f[cur]:
                best, best_err = prev, err
        if best < 0:
            break
        cur = best
        path.append(cur)
    arr = np.asarray(path[::-1], dtype=np.int64)
    return np.stack([arr % wp - _PAD, arr // wp - _PAD], axis=1).astype(np.int32)


def region_mask(region, w: int, h: int) -> np.ndarray:
    """과제의 구역 ``[x, y, w, h]`` (이중 다리의 short_region / long_region)가 덮는 셀 bool (H, W)."""
    x, y, rw, rh = region
    return mapio.shape_mask({"type": "rect", "x": x, "y": y, "w": rw, "h": rh}, w, h)


def detour_block_shape(path, length: float = 80.0, thickness: float = 4.0, at: float = 0.5) -> dict | None:
    """경로(``trace_path`` 결과)의 ``at`` (0~1) 지점을 경로와 수직으로 가로막는 벽 도형(``line``).

    우회 과제에서 맵에 ``challenge.block`` 이 없을 때 "경로 중간"을 자동으로 고르는 데 쓴다.
    돌려준 dict 는 ``mapio.shape_mask`` 에 그대로 넣을 수 있다. 경로가 너무 짧으면 None.
    """
    p = np.asarray(path, dtype=np.float64).reshape(-1, 2)
    k = len(p)
    if k < 3:
        return None
    i = min(k - 1, max(0, int(round(float(at) * (k - 1)))))
    a, b = p[max(0, i - 8)], p[min(k - 1, i + 8)]
    dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
    n = math.hypot(dx, dy)
    if n <= 0.0:
        return None
    ux, uy = -dy / n, dx / n                       # 진행 방향에 수직인 단위 벡터
    cx, cy = float(p[i][0]), float(p[i][1])
    half = 0.5 * float(length)
    return {"type": "line",
            "x1": round(cx - ux * half, 1), "y1": round(cy - uy * half, 1),
            "x2": round(cx + ux * half, 1), "y2": round(cy + uy * half, 1),
            "width": float(thickness)}


# ---------------------------------------------------------------------------
# 미로
# ---------------------------------------------------------------------------
def maze_layout(width: int, height: int, cols: int, rows: int, wall: int = 4,
                seed: int = 0, braid: float = 0.0) -> dict:
    """DFS(재귀 되돌아가기) 격자 미로의 배치.

    반환 dict:
      ``xs`` (cols+1,), ``ys`` (rows+1,) — 벽 줄의 왼쪽/위 좌표(두께 ``wall``),
      ``open_right`` bool (rows, cols-1), ``open_down`` bool (rows-1, cols) — 이웃 칸 사이가 뚫렸는가,
      ``rects`` — 벽을 그리는 ``{"type": "rect", …, "value": 1}`` 목록(이어진 벽은 하나로 합침),
      ``centers`` — 칸 (c, r) 의 중심 셀 좌표 함수용 표: ``centers[r][c] = (x, y)``.

    칸 (c, r) 의 안쪽은 ``xs[c]+wall <= x < xs[c+1]``, ``ys[r]+wall <= y < ys[r+1]``.
    ``braid`` (0~1)는 막다른 칸의 벽을 하나 더 뚫을 확률(고리가 생겨 길이 여러 개가 된다).
    같은 인자면 항상 같은 미로가 나온다.
    """
    width, height, cols, rows, wall = int(width), int(height), int(cols), int(rows), int(wall)
    if cols < 1 or rows < 1 or wall < 1:
        raise ValueError("cols, rows, wall 은 1 이상이어야 합니다")
    if (width - wall) // cols <= wall or (height - wall) // rows <= wall:
        raise ValueError("칸이 너무 작습니다: 통로 폭이 0 이하가 됩니다")
    xs = [int(round(k * (width - wall) / cols)) for k in range(cols + 1)]
    ys = [int(round(k * (height - wall) / rows)) for k in range(rows + 1)]
    rng = _pyrandom.Random(int(seed))

    def pick(n: int) -> int:                       # random() 만 써서 파이썬 버전과 무관하게 같은 수열
        return min(n - 1, int(rng.random() * n))

    open_right = [[False] * max(0, cols - 1) for _ in range(rows)]
    open_down = [[False] * cols for _ in range(max(0, rows - 1))]

    def neighbors(c: int, r: int):
        out = []
        if c + 1 < cols:
            out.append((c + 1, r))
        if c > 0:
            out.append((c - 1, r))
        if r + 1 < rows:
            out.append((c, r + 1))
        if r > 0:
            out.append((c, r - 1))
        return out

    def is_open(c: int, r: int, c2: int, r2: int) -> bool:
        if r == r2:
            return open_right[r][min(c, c2)]
        return open_down[min(r, r2)][c]

    def carve(c: int, r: int, c2: int, r2: int) -> None:
        if r == r2:
            open_right[r][min(c, c2)] = True
        else:
            open_down[min(r, r2)][c] = True

    visited = [[False] * cols for _ in range(rows)]
    visited[0][0] = True
    stack = [(0, 0)]
    while stack:
        c, r = stack[-1]
        fresh = [(c2, r2) for c2, r2 in neighbors(c, r) if not visited[r2][c2]]
        if not fresh:
            stack.pop()
            continue
        c2, r2 = fresh[pick(len(fresh))]
        carve(c, r, c2, r2)
        visited[r2][c2] = True
        stack.append((c2, r2))

    if braid > 0.0:
        for r in range(rows):
            for c in range(cols):
                nb = neighbors(c, r)
                closed = [(c2, r2) for c2, r2 in nb if not is_open(c, r, c2, r2)]
                if len(nb) - len(closed) == 1 and closed and rng.random() < braid:
                    c2, r2 = closed[pick(len(closed))]
                    carve(c, r, c2, r2)

    rects = []
    # 세로 벽 줄 k: 칸 (k-1, r) 과 (k, r) 사이. 닫힌 구간을 이어서 하나의 직사각형으로.
    for k in range(cols + 1):
        r = 0
        while r < rows:
            closed = k == 0 or k == cols or not open_right[r][k - 1]
            if not closed:
                r += 1
                continue
            r0 = r
            while r < rows and (k == 0 or k == cols or not open_right[r][k - 1]):
                r += 1
            rects.append({"type": "rect", "x": xs[k], "y": ys[r0], "w": wall,
                          "h": ys[r] - ys[r0] + wall, "value": int(WALL)})
    for k in range(rows + 1):
        c = 0
        while c < cols:
            closed = k == 0 or k == rows or not open_down[k - 1][c]
            if not closed:
                c += 1
                continue
            c0 = c
            while c < cols and (k == 0 or k == rows or not open_down[k - 1][c]):
                c += 1
            rects.append({"type": "rect", "x": xs[c0], "y": ys[k], "w": xs[c] - xs[c0] + wall,
                          "h": wall, "value": int(WALL)})
    centers = [[((xs[c] + wall + xs[c + 1] - 1) // 2, (ys[r] + wall + ys[r + 1] - 1) // 2)
                for c in range(cols)] for r in range(rows)]
    return {
        "xs": xs, "ys": ys, "wall": wall, "cols": cols, "rows": rows,
        "open_right": np.asarray(open_right, dtype=bool).reshape(rows, max(0, cols - 1)),
        "open_down": np.asarray(open_down, dtype=bool).reshape(max(0, rows - 1), cols),
        "rects": rects, "centers": centers,
        "corridor": (min(xs[i + 1] - xs[i] for i in range(cols)) - wall,
                     min(ys[i + 1] - ys[i] for i in range(rows)) - wall),
    }


def make_maze(width: int, height: int, cols: int, rows: int, wall: int = 4,
              seed: int = 0, braid: float = 0.0) -> np.ndarray:
    """DFS 격자 미로 지형 uint8 (H, W): 벽 1, 통로 0. 통로 폭 ≈ 칸 크기 − ``wall``.

    ``maze_layout`` 의 ``rects`` 를 그린 것과 같다(프리셋 JSON 은 그 직사각형 목록을 담는다).
    """
    lay = maze_layout(width, height, cols, rows, wall, seed, braid)
    terrain = np.zeros((int(height), int(width)), dtype=np.uint8)
    for s in lay["rects"]:
        terrain[mapio.shape_mask(s, int(width), int(height))] = WALL
    return terrain


# ===========================================================================
# 과제 러너 (명세 10장)
# ===========================================================================
# 경로 안정: 최근 ``cfg.path_window``(100)번 운반의 평균 왕복 tick ≤ ``cfg.path_ratio``(1.3) × 이론 최단 왕복.
#   이론 최단 왕복 = 2 × (둥지 원(nest_radius) → 집을 수 있는 먹이원 셀) 다익스트라, 진흙 ×mud_cost, 속도 1.0.
#   (시체 먹이처럼 먹이원에 속하지 않은 먹이는 목표에서 뺀다. 먹이원 먹이가 하나도 없으면 붓으로 칠한 먹이,
#    그것도 없을 때만 모든 먹이 셀.)
#   평균에는 **이론값의 목표와 같은 종류의 먹이**(보통 먹이원)를 집어 온 운반만 넣는다. 개미 슬롯마다
#   집은 곳의 종류를 기억했다가(uid 로 슬롯 재사용 구분) 전달 때 확인한다 — 둥지 옆 시체 먹이를 나른
#   짧은 왕복이 섞여 이론 최단보다 짧은 "불가능한 평균"으로 거짓 성공하던 문제를 막는다.
# 저장·되돌리기: ``get_state()`` / ``set_state()`` / ``from_state()`` 로 러너 상태 전체를 옮긴다. 러너는
#   시뮬레이션이 자동 스냅샷을 찍은 tick 마다 자기 상태 사본을 두었다가, 되돌리면 그 시점 상태로 돌아간다.
#   사본이 없으면(오래된 저장 파일, 도중에 붙인 러너) 지형을 바꾸지 않고 지형에서 단계를 추정해 이어서
#   재되, ``record_invalid`` 를 켜서 그 기록은 최고 기록으로 저장하지 않는다.
#   지형이 바뀌면(world.terrain_version) 다시 계산한다. 러너가 직접 바꾼 경우(문 열기·우회 벽)는 즉시,
#   UI 붓질처럼 밖에서 바뀐 경우는 ``RECALC_DELAY`` tick 동안 더 바뀌지 않을 때 한 번(붓질 중 연속 계산 방지).
#   먹이원이 바닥나거나 새로 생겨도(``SOURCE_RECHECK`` tick 마다 확인) 다시 잰다(가장 가까운 먹이가 바뀜).
#   우회 벽을 세운 뒤에는 "벽 이후에 출발한 운반"만 센다(벽 전에 지름길로 나간 개미의 짧은 왕복이 섞이지 않게).
# 이중 다리: 다리 구역(short_region / long_region)을 **끝까지 건넌** 개미 수를 tick 마다 센다(벡터화).
#   구역에 들어온 쪽 끝과 나간 쪽 끝이 다르면 1 번 통과다(구역의 긴 축 기준). 들어왔다가 되돌아 나가거나
#   구역 안에서 죽은 개미는 세지 않는다. ("새로 들어온 수"를 세면 둥지에서 더 가까운 짧은 다리 구역에
#   무작위로 헤매는 개미가 훨씬 자주 들어가, 길이 생기기도 전에 비율이 80% 를 넘는다 — 실측 189 tick.)
#   짧은 다리 비율 = 최근 ``cfg.bridge_window``(1,000) tick 동안 짧은 쪽 통과 ÷ 전체 통과.
#   성공 판정은 창이 다 찼고(측정 시작 뒤 1,000 tick 이상) 그 창 안 통과가 ``BRIDGE_MIN_COUNT``(50) 이상일 때만 한다.
CHALLENGE_TYPES = ("path", "double_bridge", "double_bridge_late", "maze", "detour")
CHALLENGE_LABELS = {
    "path": "경로 형성", "double_bridge": "이중 다리", "double_bridge_late": "이중 다리 (늦게 열림)",
    "maze": "미로 타임어택", "detour": "우회",
}
PHASES = ("forming", "stable", "gate_open", "blocked", "done")
PHASE_LABELS = {
    "forming": "경로 형성 중", "stable": "경로 안정", "gate_open": "짧은 다리 열림",
    "blocked": "우회 중", "done": "완료",
}
SERIES_EVERY = 10           # 그래프 점 간격 (tick)
SERIES_MAX = 4096           # 그래프 점 최대 개수 (넘으면 이웃 두 점 평균으로 절반)
RECALC_DELAY = 15           # 밖에서 지형이 바뀐 뒤 이 tick 동안 더 안 바뀌면 이론값을 다시 계산
SOURCE_RECHECK = 100        # 이 간격마다 살아 있는 먹이원 목록을 확인 (바뀌면 이론값 다시 계산)
BRIDGE_MIN_COUNT = 50       # 이중 다리 성공 판정에 필요한 창 안 최소 통과 수
BRIDGE_FULL_WINDOW = True   # 이중 다리 성공 판정은 이동평균 창이 다 찬 뒤에만
LATE_SWITCH_LIMIT = 30000   # 늦게 열림: 문이 열린 뒤 이 tick 안에 갈아타지 못하면 "전환 실패"
DETOUR_LENGTHS = (80.0, 60.0, 44.0, 30.0, 18.0)     # 자동 우회 벽 길이 후보 (먹이에 닿을 수 있는 가장 긴 것)
DETOUR_POSITIONS = (0.5, 0.4, 0.6, 0.3, 0.7)          # 자동 우회 벽 위치 후보 (경로 비율)


class _Series:
    """메모리 일정한 (tick, 값) 시계열: 점이 ``cap`` 을 넘으면 이웃 두 점씩 평균해 절반으로 줄인다."""

    def __init__(self, cap: int = SERIES_MAX):
        self.cap = int(cap) // 2 * 2
        self.t = np.zeros(self.cap, dtype=np.float64)
        self.v = np.zeros(self.cap, dtype=np.float64)
        self.n = 0

    def add(self, t: float, v: float) -> None:
        if self.n >= self.cap:
            h = self.n // 2
            self.t[:h] = 0.5 * (self.t[0:2 * h:2] + self.t[1:2 * h:2])
            self.v[:h] = 0.5 * (self.v[0:2 * h:2] + self.v[1:2 * h:2])
            self.n = h
        self.t[self.n] = t
        self.v[self.n] = v
        self.n += 1

    def get(self) -> tuple[np.ndarray, np.ndarray]:
        return self.t[:self.n].copy(), self.v[:self.n].copy()

    def clear(self) -> None:
        self.n = 0


def _jsonable(v):
    """NumPy 스칼라·배열·튜플이 섞인 값을 JSON 으로 쓸 수 있는 파이썬 값으로."""
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()]
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        v = float(v)
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def _fmt(v) -> str:
    """tick 수 표시용 (천 단위 쉼표, 없으면 '-')."""
    if v is None:
        return "-"
    if isinstance(v, float) and not math.isfinite(v):
        return "∞"
    return f"{int(round(float(v))):,}"


class ChallengeRunner:
    """시뮬레이션에 붙어 매 tick 과제를 측정·진행하는 러너.

    ``ChallengeRunner(sim, ctype=None)`` — ``ctype`` 이 None 이면 ``sim.map_data["challenge"]["type"]``
    (없으면 ``"path"``). 생성할 때 ``sim.callbacks`` 에 자신을 붙이고(``__call__(sim)`` 이 매 tick 호출됨),
    ``detach()`` 로 뗀다.

    단계(``phase``): ``"forming"`` 경로 형성 중 → (이중 다리) ``"stable"`` 경로는 안정, 비율 대기
    → (늦게 열림) ``"gate_open"`` 짧은 다리가 열림 → (우회) ``"blocked"`` 벽을 세움 → ``"done"`` 끝.
    기록(``record``, tick, 작을수록 좋음):
      path·maze = 시작 → 경로 안정, double_bridge = 시작 → 짧은 다리 비율 80%,
      double_bridge_late = 문 열림 → 짧은 다리 비율 80%, detour = 벽 설치 → 다시 경로 안정.
    시뮬레이션을 스냅샷으로 되돌리면(tick 이 줄면) 그 스냅샷 시점에 둔 러너 상태 사본으로 돌아간다
    (사본이 없으면 그 시점부터 다시 재고 ``record_invalid`` 를 켠다). ``state`` 를 주면 그 상태로 시작한다.
    """

    def __init__(self, sim, ctype: str | None = None, *, switch_limit: int | None = LATE_SWITCH_LIMIT,
                 attach: bool = True, state: dict | None = None):
        from .backend import xp
        from .world import PAD

        self.sim = sim
        md = sim.map_data or {}
        chal = dict(md.get("challenge") or {})
        if state is not None:
            ctype = state.get("ctype", ctype)
            switch_limit = state.get("switch_limit", switch_limit)
        if ctype is None:
            ctype = chal.get("type") or "path"
        if ctype not in CHALLENGE_TYPES:
            raise ValueError(f"알 수 없는 과제 종류: {ctype!r} (가능: {CHALLENGE_TYPES})")
        self.ctype: str = ctype
        self.label: str = CHALLENGE_LABELS[ctype]
        self.challenge = chal
        self.map_id: str = str(md.get("id") or md.get("name") or "map")
        self.switch_limit = None if switch_limit is None else int(switch_limit)
        cfg = sim.cfg
        self.window = max(1, int(cfg.path_window))
        self.ratio = float(cfg.path_ratio)
        self.mud_cost = float(cfg.mud_cost)
        self.bridge_window = max(1, int(cfg.bridge_window))
        self.bridge_success = float(cfg.bridge_success)
        world = sim.world
        W, H = world.W, world.H

        # 과제별 도형
        self._gate_mask = None
        self._bridge = ctype in ("double_bridge", "double_bridge_late")
        if self._bridge:
            if "short_region" not in chal or "long_region" not in chal:
                raise ValueError("이중 다리 과제에는 맵의 challenge.short_region / long_region 이 필요합니다")
            reg = np.zeros((world.Hp, world.Wp), dtype=np.int8)
            reg[PAD:PAD + H, PAD:PAD + W][region_mask(chal["long_region"], W, H)] = 2
            reg[PAD:PAD + H, PAD:PAD + W][region_mask(chal["short_region"], W, H)] = 1
            self._reg_flat = xp.asarray(reg.reshape(-1))
            # 구역별 긴 축(가로면 x, 세로면 y)과 그 축의 가운데 좌표 — 들어온 끝/나간 끝 판정용 (인덱스 0 = 구역 없음)
            axis_x, center = [True], [0.0]
            for key in ("short_region", "long_region"):
                rx, ry, rw, rh = (float(v) for v in chal[key])
                axis_x.append(rw >= rh)
                center.append(rx + 0.5 * rw if rw >= rh else ry + 0.5 * rh)
            self._axis_x = xp.asarray(axis_x)
            self._center = xp.asarray(center, dtype=xp.float32)
            cap = sim.ants.capacity
            self._in_r = xp.zeros(cap, dtype=xp.int8)            # 지금 들어가 있는 다리 구역 (0 없음, 1 짧음, 2 긺)
            self._in_side = xp.zeros(cap, dtype=xp.int8)         # 들어온 쪽 끝 (−1 / +1)
            self._in_uid = xp.full(cap, -1, dtype=xp.int64)      # 들어온 개미의 uid (같은 tick 슬롯 재사용 구분)
            self._n_prev = 0
        if ctype == "double_bridge_late":
            if "gate" not in chal:
                raise ValueError("늦게 열림 과제에는 맵의 challenge.gate 도형이 필요합니다")
            self._gate_mask = mapio.shape_mask(chal["gate"], W, H)
        self.block_shape = chal.get("block") if ctype == "detour" else None
        self._block_cells = None               # 우회 벽을 세운 셀 (평탄 인덱스, 호스트) — 되돌릴 때 확인용

        self._xp = xp
        cap = sim.ants.capacity
        self._pick_ok = xp.zeros(cap, dtype=bool)            # 지금 들고 있는 먹이를 "목표 종류" 셀에서 집었나
        self._pick_uid = xp.full(cap, -1, dtype=xp.int64)    # 집은 개미의 uid (슬롯 재사용 구분)
        self._snaps: dict[int, dict] = {}                    # 자동 스냅샷 tick → 그때 러너 상태 사본
        self.record_invalid = False
        self.invalid_reason: str | None = None
        if state is not None:
            self._reset(initial=True, touch_terrain=False)
            self.set_state(state)
        else:
            self._reset(initial=True)
            if int(sim.tick) > 0:
                # 이미 진행 중인 시뮬레이션에 붙인 러너: 과제 시작부터 잰 기록이 아니다
                self._invalidate("과제 도중부터 잰 측정 (불러온 상태에 러너 상태가 없음)")
        if attach:
            sim.callbacks.append(self)

    @classmethod
    def from_state(cls, sim, state: dict, *, attach: bool = True) -> "ChallengeRunner":
        """``get_state()`` 로 얻은 상태로 러너를 다시 만든다 (저장 파일 불러오기용)."""
        return cls(sim, state.get("ctype"), attach=attach, state=state)

    # ------------------------------------------------------------------
    # 상태 초기화
    # ------------------------------------------------------------------
    def _reset(self, initial: bool = False, touch_terrain: bool = True) -> None:
        """측정을 지금 tick 부터 새로 시작한다.

        지형은 새 시뮬레이션(tick 0)에서 처음 만들 때만 고친다(늦게 열림의 문 닫기). 그 밖(되돌리기·불러오기,
        도중에 붙임)에는 지형을 그대로 두고 지형에서 단계를 추정한다(문이 열려 있으면 "짧은 다리 열림",
        우회 벽이 서 있으면 "우회 중").
        """
        sim = self.sim
        self.start_tick: int = int(sim.tick)
        self._last_tick = int(sim.tick)
        self.phase: str = "forming"
        self.stable_tick: int | None = None
        self.record: int | None = None
        self.success: bool | None = None
        self.gate_tick: int | None = None
        self.block_tick: int | None = None
        self.restable_tick: int | None = None
        self.record_gene_mean: list[float] | None = None
        self.stable_trip_mean: float | None = None
        self.fail_reason: str | None = None
        self.events: list[tuple[int, str]] = []
        # 운반 왕복 링버퍼
        self._trip_buf = np.zeros(self.window, dtype=np.int64)
        self._trip_n = 0                # 지금까지 넣은 수 (링 인덱스 = n % window)
        self._trip_sum = 0
        self._epoch = -10 ** 9          # 이 tick 이후에 출발한 운반만 센다
        self._trip_series = _Series()
        self.deliveries = 0
        self.excluded_trips = 0         # 목표 밖 먹이(시체 등)를 나른 운반 — 평균에서 뺐다
        self._pick_ok[...] = False
        self._pick_uid[...] = -1
        # 이중 다리
        self._bs = np.zeros(self.bridge_window, dtype=np.int32)
        self._bl = np.zeros(self.bridge_window, dtype=np.int32)
        self._bs_sum = 0
        self._bl_sum = 0
        self.short_total = 0
        self.long_total = 0
        self._bridge_series = _Series()
        self._bridge_start = int(sim.tick)    # 비율 측정을 (다시) 시작한 tick
        self._bridge_last_t = int(sim.tick)   # 마지막으로 통과 수를 센 tick
        if self._bridge:
            self._in_r[...] = 0
            self._in_side[...] = 0
            self._in_uid[...] = -1
            self._n_prev = 0
        # 지형 준비: 늦게 열림은 처음에 문이 닫혀 있어야 한다 (새 시뮬레이션에서 처음 만들 때만)
        fresh = initial and touch_terrain and int(sim.tick) == 0
        if self._gate_mask is not None and fresh:
            terrain = self._terrain_host()
            if not bool((terrain[self._gate_mask] == WALL).all()):
                sim.world.apply_mask_terrain(self._gate_mask, WALL)
        self.best_round_trip: float = math.inf
        self._goal_kind = 2
        self._best_version = -1
        self._seen_version = -1
        self._seen_at = 0
        self._recompute_best()
        self.initial_best_round_trip: float = self.best_round_trip
        if not fresh and touch_terrain:
            self._infer_phase()
        if not math.isfinite(self.best_round_trip):
            self._event("둥지에서 먹이에 닿을 수 없습니다 (이론 최단 경로 없음)")

    def _block_mask_host(self):
        """우회 벽 마스크 (세운 셀 기록 > 맵의 challenge.block 도형). 모르면 None."""
        world = self.sim.world
        W, H = world.W, world.H
        if self._block_cells is not None:
            m = np.zeros(W * H, dtype=bool)
            m[np.asarray(self._block_cells, dtype=np.int64)] = True
            return m.reshape(H, W)
        if self.block_shape is not None:
            return mapio.shape_mask(self.block_shape, W, H) & ~self._protect_mask()
        return None

    def _infer_phase(self) -> None:
        """지형만 보고 과제 단계를 정한다 (되돌리기·불러오기 뒤 러너 상태가 없을 때)."""
        t = int(self.sim.tick)
        terrain = self._terrain_host()
        if self.ctype == "double_bridge_late" and self._gate_mask is not None and self._gate_mask.any():
            if not bool((terrain[self._gate_mask] == WALL).all()):
                self.phase = "gate_open"
                self.gate_tick = t
                self._bridge_start = t
        elif self.ctype == "detour":
            m = self._block_mask_host()
            if m is not None and m.any() and bool((terrain[m] == WALL).all()):
                self.phase = "blocked"
                self.block_tick = t
                self._epoch = t

    def _invalidate(self, reason: str) -> None:
        """이 측정의 기록은 최고 기록으로 저장하지 않는다 (되돌리기·불러오기로 이어 받은 측정)."""
        if not self.record_invalid:
            self.record_invalid = True
            self.invalid_reason = reason
            self._event(f"{reason} — 기록은 저장하지 않습니다")

    def _terrain_host(self) -> np.ndarray:
        from .backend import to_numpy
        return to_numpy(self.sim.world.terrain)

    # ------------------------------------------------------------------
    # 이론 최단 왕복
    # ------------------------------------------------------------------
    def _goal(self, terrain: np.ndarray):
        """이론 최단 경로의 목표 먹이 셀과 그 종류 (2 먹이원 / 1 붓으로 칠한 먹이 / 0 모든 먹이).

        먹이원 셀(source_id ≥ 0)만 목표로 한다: 시체 먹이(source_id −2)가 둥지 옆에 쌓였을 때 다시 재면
        이론값이 터무니없이 작아지는 것을 막는다. 먹이원 먹이가 없으면 칠한 먹이(−1), 그것도 없으면 모든 먹이.
        """
        from .backend import to_numpy
        from .world import CORPSE_SOURCE
        world = self.sim.world
        goal = food_mask(to_numpy(world.food), self.sim.cfg.pickup_min) & mapio.passable_mask(terrain)
        sid = to_numpy(world.source_id)
        src = goal & (sid >= 0)
        if src.any():
            return src, 2
        other = goal & (sid != CORPSE_SOURCE)
        if other.any():
            return other, 1
        return goal, 0

    def _one_way(self, terrain: np.ndarray) -> float:
        sim = self.sim
        world = sim.world
        nx, ny = world.nests[0]
        start = nest_mask(world.W, world.H, nx, ny, sim.cfg.nest_radius)
        goal, _ = self._goal(terrain)
        if not goal.any():
            return math.inf
        return shortest_time(terrain, start, goal, self.mud_cost)

    def _source_sig(self) -> tuple:
        """살아 있는 먹이원 목록 (바뀌면 이론값을 다시 잰다)."""
        return tuple((round(s["x"], 1), round(s["y"], 1)) for s in self.sim.world.sources if s.get("alive", True))

    def _recompute_best(self) -> None:
        world = self.sim.world
        terrain = self._terrain_host()
        self._goal_kind = self._goal(terrain)[1]
        self.best_round_trip = 2.0 * self._one_way(terrain)
        self._best_version = int(world.terrain_version)
        self._seen_version = self._best_version
        self._best_sources = self._source_sig()

    @property
    def threshold(self) -> float:
        """경로 안정 기준 왕복 tick (= path_ratio × 이론 최단 왕복)."""
        return self.ratio * self.best_round_trip

    @property
    def trip_mean(self) -> float | None:
        """최근 (최대) path_window 번 운반의 평균 왕복 tick. 운반이 없으면 None."""
        k = min(self._trip_n, self.window)
        return None if k == 0 else self._trip_sum / k

    @property
    def trip_count(self) -> int:
        """평균에 들어간 운반 수 (최대 path_window)."""
        return min(self._trip_n, self.window)

    @property
    def bridge_ratio(self) -> float | None:
        """최근 bridge_window tick 의 짧은 다리 통과 비율 (이중 다리 과제가 아니거나 통과가 없으면 None)."""
        tot = self._bs_sum + self._bl_sum
        if not self._bridge or tot == 0:
            return None
        return self._bs_sum / tot

    @property
    def bridge_window_count(self) -> int:
        return self._bs_sum + self._bl_sum

    def _is_stable(self) -> bool:
        if self._best_version != int(self.sim.world.terrain_version):
            return False                      # 지형이 바뀌었는데 이론값을 아직 다시 안 쟀다
        if self._trip_n < self.window or not math.isfinite(self.best_round_trip):
            return False
        return self._trip_sum / self.window <= self.threshold + 1e-9

    def _bridge_ok(self) -> bool:
        if BRIDGE_FULL_WINDOW and int(self.sim.tick) - self._bridge_start < self.bridge_window:
            return False
        tot = self._bs_sum + self._bl_sum
        return tot >= BRIDGE_MIN_COUNT and self._bs_sum >= self.bridge_success * tot - 1e-9

    # ------------------------------------------------------------------
    # 매 tick
    # ------------------------------------------------------------------
    def __call__(self, sim) -> None:
        t = int(sim.tick)
        if t < self._last_tick:
            # 스냅샷으로 되돌림: 그 시점(t − 1) 러너 상태 사본으로 돌아간다. 없으면 지금부터 다시 잰다.
            # (바로 다음 tick 으로 되돌린 경우처럼 tick 이 줄지 않으면 여기서 알 수 없다 → UI 는 on_restore() 를 부른다)
            if not self._restore_snap(t - 1):
                self._reset()
                self._invalidate(f"tick {t - 1:,} 으로 되돌림 (그 시점 과제 상태 없음)")
        self._last_tick = t
        world = sim.world
        if t % SOURCE_RECHECK == 0 and self._source_sig() != self._best_sources:
            self._recompute_best()             # 먹이원이 바닥나거나 새로 생겨 가장 가까운 먹이가 바뀜
        v = int(world.terrain_version)
        if v != self._best_version:
            if v != self._seen_version:
                self._seen_version = v
                self._seen_at = t
            elif t - self._seen_at >= RECALC_DELAY:
                self._recompute_best()
        # 운반 왕복 (이전에 기록해 둔 집은 곳으로 걸러서) → 이번 tick 집은 곳 기록
        if int(sim.deliveries_trip.size):
            self._push_trips(sim, t)
        if int(sim.pickups_idx.size):
            self._note_pickups(sim)
        # 이중 다리 통과
        if self._bridge:
            self._count_bridges(sim, t)
        if t % SERIES_EVERY == 0:
            m = self.trip_mean
            if m is not None:
                self._trip_series.add(t, m)
            r = self.bridge_ratio
            if r is not None:
                self._bridge_series.add(t, r)
        stable = self._is_stable()
        if stable and self.stable_tick is None:   # 첫 경로 안정은 단계와 무관하게 기록 (이중 다리는 비율로 먼저 끝날 수 있다)
            self.stable_tick = t
            self.stable_trip_mean = self.trip_mean
            self._event(f"경로 안정: 평균 왕복 {self.trip_mean:.0f} tick ≤ {self.threshold:.0f} tick "
                        f"(이론 최단 {self.best_round_trip:.0f} × {self.ratio:g})")
            if self.phase == "forming" and self.ctype == "double_bridge":
                self.phase = "stable"
        if self.phase != "done":
            self._advance(t, stable)
        snaps = getattr(sim, "snapshots", None)
        if snaps and snaps[-1][0] == t:
            # 시뮬레이션이 이 tick 에 자동 스냅샷을 찍었다 → 같은 시점의 러너 상태 사본 (되돌리기용)
            self._snaps[t] = self.get_state()
            self._prune_snaps()

    def _prune_snaps(self) -> None:
        keep = {int(k) for k, _ in (getattr(self.sim, "snapshots", None) or [])}
        for k in list(self._snaps):
            if k not in keep:
                del self._snaps[k]

    def _restore_snap(self, t: int) -> bool:
        """tick t 의 러너 상태 사본이 있으면 그 상태로 돌아가고 True."""
        st = self._snaps.get(int(t))
        if st is None:
            return False
        self.set_state(st)
        return True

    def on_restore(self) -> None:
        """시뮬레이션을 되돌리거나 불러온 직후 (UI 가 부른다): 그 tick 의 러너 상태로 맞춘다.

        부르지 않아도 다음 tick 에 tick 이 줄어든 것을 보고 같은 일을 한다. 미리 부르면 화면이 바로 맞는다.
        """
        t = int(self.sim.tick)
        if t == self._last_tick:
            return
        if not self._restore_snap(t):
            self._reset()
            self._invalidate(f"tick {t:,} 으로 되돌림 (그 시점 과제 상태 없음)")
        self._last_tick = t
        self._prune_snaps()

    def _valid_source(self, src):
        """집은 셀의 source_id 배열 → 평균에 넣을 운반인가 (이론값 목표와 같은 종류의 먹이)."""
        from .world import CORPSE_SOURCE
        if self._goal_kind == 2:
            return src >= 0
        if self._goal_kind == 1:
            return src != CORPSE_SOURCE
        return src > -32768

    def _note_pickups(self, sim) -> None:
        pk = sim.pickups_idx
        src = getattr(sim, "pickups_src", None)
        if src is None or int(src.size) != int(pk.size):
            src = sim.world._srcflat.take(sim.ants.pcell[pk])
        self._pick_ok[pk] = self._valid_source(src)
        self._pick_uid[pk] = sim.ants.uid[pk]

    def _push_trips(self, sim, t: int) -> None:
        from .backend import to_numpy
        trips = to_numpy(sim.deliveries_trip).astype(np.int64)
        dv = sim.deliveries_idx
        if int(dv.size) == trips.size:
            ok = to_numpy(self._pick_ok[dv] & (self._pick_uid[dv] == sim.ants.uid[dv])).astype(bool)
            self._pick_ok[dv] = False
            self.excluded_trips += int(ok.size - int(ok.sum()))
            trips = trips[ok]
        trips = trips[(t - trips) >= self._epoch]
        w = self.window
        buf = self._trip_buf
        for val in trips.tolist():            # 한 tick 운반 수는 많아야 수십 → 작은 루프
            i = self._trip_n % w
            if self._trip_n >= w:
                self._trip_sum -= int(buf[i])
            buf[i] = val
            self._trip_sum += val
            self._trip_n += 1
        self.deliveries += len(trips)

    def _side(self, r, x, y):
        """구역 r(배열) 의 긴 축에서 가운데보다 앞(−1)인지 뒤(+1)인지."""
        xp = self._xp
        a = xp.where(self._axis_x.take(r.astype(xp.intp)), x, y)
        return xp.where(a < self._center.take(r.astype(xp.intp)), xp.int8(-1), xp.int8(1))

    def _count_bridges(self, sim, t: int) -> None:
        xp = self._xp
        A = sim.ants
        n = max(A.n_hi, self._n_prev)          # n_hi 가 줄었어도 그 위에서 죽은 슬롯의 구역 표시를 지운다
        self._n_prev = A.n_hi
        bw = self.bridge_window
        gap = t - self._bridge_last_t
        if gap > 1:                            # tick 을 건너뛰었으면 그 사이 칸을 비운다 (보통은 매 tick 호출)
            if gap > bw:
                self._clear_bridge_window()
            else:
                for tt in range(self._bridge_last_t + 1, t):
                    j = tt % bw
                    self._bs_sum -= int(self._bs[j])
                    self._bl_sum -= int(self._bl[j])
                    self._bs[j] = 0
                    self._bl[j] = 0
        self._bridge_last_t = t
        i = t % bw
        self._bs_sum -= int(self._bs[i])
        self._bl_sum -= int(self._bl[i])
        ns = nl = 0
        if n:
            alive = A.alive[:n]
            cur = self._reg_flat.take(A.pcell[:n]) * alive               # 0 / 1 짧음 / 2 긺
            prev = self._in_r[:n]
            changed = cur != prev
            if bool(changed.any()):
                idx = xp.flatnonzero(changed)
                c = cur[idx]
                p = prev[idx]
                x = A.pos[idx, 0]
                y = A.pos[idx, 1]
                # 나감: 살아서 들어온 반대쪽 끝으로 나갔으면 통과 1
                out = (p != 0) & alive[idx]
                if bool(out.any()):
                    oi = xp.flatnonzero(out)
                    po = p[oi]
                    io = idx[oi]
                    crossed = (self._side(po, x[oi], y[oi]) != self._in_side[io]) & (A.uid[io] == self._in_uid[io])
                    ns = int(xp.count_nonzero(crossed & (po == 1)))
                    nl = int(xp.count_nonzero(crossed & (po == 2)))
                # 들어옴: 들어온 쪽 끝을 기억
                inn = c != 0
                if bool(inn.any()):
                    ii = xp.flatnonzero(inn)
                    self._in_side[idx[ii]] = self._side(c[ii], x[ii], y[ii])
                    self._in_uid[idx[ii]] = A.uid[idx[ii]]
                self._in_r[idx] = c
        self._bs[i] = ns
        self._bl[i] = nl
        self._bs_sum += ns
        self._bl_sum += nl
        self.short_total += ns
        self.long_total += nl

    def _clear_bridge_window(self) -> None:
        self._bs[...] = 0
        self._bl[...] = 0
        self._bs_sum = 0
        self._bl_sum = 0

    def _clear_trips(self, epoch: int) -> None:
        self._trip_buf[...] = 0
        self._trip_n = 0
        self._trip_sum = 0
        self._epoch = int(epoch)

    def _advance(self, t: int, stable: bool) -> None:
        ct = self.ctype
        if ct in ("path", "maze"):
            if stable:
                self._finish_success(t, t - self.start_tick, "경로 안정")
        elif ct == "double_bridge":
            if self._bridge_ok():
                self._finish_success(t, t - self.start_tick,
                                     f"짧은 다리 비율 {100 * self.bridge_ratio:.0f}% 달성 (최근 "
                                     f"{self.bridge_window:,} tick 통과 {self.bridge_window_count})")
        elif ct == "double_bridge_late":
            if self.phase == "forming" and stable:
                self._open_gate(t)
            elif self.phase == "gate_open":
                if self._bridge_ok():
                    self._finish_success(t, t - self.gate_tick,
                                         f"짧은 다리로 전환: 열린 뒤 {_fmt(t - self.gate_tick)} tick, 비율 "
                                         f"{100 * self.bridge_ratio:.0f}%")
                elif self.switch_limit is not None and t - self.gate_tick >= self.switch_limit:
                    self._finish_fail(t, f"전환 실패, 비율 {self._ratio_pct()}")
        elif ct == "detour":
            if self.phase == "forming" and stable:
                self._place_block(t)
            elif self.phase == "blocked" and stable:
                self.restable_tick = t
                self._finish_success(t, t - self.block_tick,
                                     f"다시 경로 안정: 평균 왕복 {self.trip_mean:.0f} tick ≤ {self.threshold:.0f} tick")

    # ------------------------------------------------------------------
    # 지형 조작 (늦게 열림의 문, 우회 벽)
    # ------------------------------------------------------------------
    def _open_gate(self, t: int) -> None:
        world = self.sim.world
        world.apply_mask_terrain(self._gate_mask, EMPTY)
        self._recompute_best()
        self.gate_tick = t
        self.phase = "gate_open"
        self._clear_bridge_window()            # 문이 열린 뒤의 통과만으로 비율을 잰다
        self._bridge_start = t
        ys, xs = np.nonzero(self._gate_mask)
        self._event(f"짧은 다리가 열렸습니다 (이론 최단 왕복 {self.best_round_trip:.0f} tick)",
                    float(xs.mean()) if xs.size else None, float(ys.mean()) if ys.size else None)

    def _protect_mask(self) -> np.ndarray:
        """우회 벽이 덮으면 안 되는 셀: 둥지 원(+여유)과 먹이 셀."""
        from .backend import to_numpy
        world = self.sim.world
        cfg = self.sim.cfg
        nx, ny = world.nests[0]
        keep = nest_mask(world.W, world.H, nx, ny, cfg.nest_radius + 2.0)
        keep |= food_mask(to_numpy(world.food), cfg.pickup_min)
        return keep

    def _choose_block(self, terrain: np.ndarray):
        """우회 벽 도형과 그 마스크. 맵의 challenge.block 이 없으면 최단 경로 중간을 자동으로 고른다.

        자동 선택은 먹이에 계속 닿을 수 있는(돌아갈 길이 남는) 가장 긴 벽을 고른다.
        """
        from .backend import to_numpy
        world = self.sim.world
        cfg = self.sim.cfg
        W, H = world.W, world.H
        keep = self._protect_mask()
        if self.block_shape is not None:
            m = mapio.shape_mask(self.block_shape, W, H) & ~keep
            return self.block_shape, m
        nx, ny = world.nests[0]
        field = dijkstra_field(terrain, nest_mask(W, H, nx, ny, cfg.nest_radius), self.mud_cost)
        goal = food_mask(to_numpy(world.food), cfg.pickup_min) & mapio.passable_mask(terrain)
        if not goal.any():
            return None, None
        fg = np.where(goal, field, np.inf)
        j = int(np.argmin(fg))
        if not math.isfinite(float(fg.reshape(-1)[j])):
            return None, None
        gy, gx = divmod(j, W)
        path = trace_path(terrain, field, (gx, gy), self.mud_cost)
        for at in DETOUR_POSITIONS:
            for length in DETOUR_LENGTHS:
                shape = detour_block_shape(path, length=length, thickness=4.0, at=at)
                if shape is None:
                    continue
                m = mapio.shape_mask(shape, W, H) & ~keep
                t2 = terrain.copy()
                t2[m] = WALL
                if math.isfinite(self._one_way(t2)):
                    return shape, m
        return None, None

    def _place_block(self, t: int) -> None:
        world = self.sim.world
        terrain = self._terrain_host()
        shape, m = self._choose_block(terrain)
        if shape is None or m is None or not m.any():
            self._finish_fail(t, "우회 벽을 세울 곳을 찾지 못했습니다")
            return
        self.block_shape = shape
        self._block_cells = [int(v) for v in np.flatnonzero(m.reshape(-1))]
        world.apply_mask_terrain(m, WALL)      # 그 자리 개미는 코어가 빠져나오게 해 준다(막힌 셀 위 이동 허용)
        self._recompute_best()
        self.block_tick = t
        self.phase = "blocked"
        self._clear_trips(epoch=t)             # 벽 이후에 출발한 운반만 센다
        ys, xs = np.nonzero(m)
        self._event(f"경로 중간을 벽으로 막았습니다 (새 이론 최단 왕복 {self.best_round_trip:.0f} tick)",
                    float(xs.mean()), float(ys.mean()))
        if not math.isfinite(self.best_round_trip):
            self._finish_fail(t, "벽을 세운 뒤 먹이에 닿을 수 없습니다")

    # ------------------------------------------------------------------
    # 결과
    # ------------------------------------------------------------------
    def _event(self, text: str, x=None, y=None) -> None:
        t = int(self.sim.tick)
        self.events.append((t, text))
        try:
            self.sim.log.add(t, f"[{self.label}] {text}", x=x, y=y, kind="challenge")
        except Exception:      # 로그는 부가 기능: 실패해도 측정은 계속
            pass

    def _finish_success(self, t: int, record: int, text: str) -> None:
        self.record = int(record)
        self.success = True
        self.phase = "done"
        self.record_gene_mean = self.gene_mean()
        self._event(f"{text} → 기록 {_fmt(self.record)} tick")

    def _finish_fail(self, t: int, reason: str) -> None:
        self.success = False
        self.phase = "done"
        self.fail_reason = reason
        self._event(reason)

    def _ratio_pct(self) -> str:
        r = self.bridge_ratio
        return "-" if r is None else f"{100 * r:.0f}%"

    def finish(self, reason: str | None = None) -> None:
        """시간 제한 등으로 과제를 끝낸다. 이미 끝났으면 아무것도 하지 않는다(실패로 기록)."""
        if self.phase == "done":
            return
        t = int(self.sim.tick)
        if reason is None:
            if self.ctype == "double_bridge_late" and self.phase == "gate_open":
                reason = f"전환 실패, 비율 {self._ratio_pct()}"
            elif self.ctype == "double_bridge_late":
                reason = "시간 초과: 긴 다리 경로가 안정되지 않아 문이 열리지 않았습니다"
            elif self.ctype == "double_bridge":
                reason = f"시간 초과: 짧은 다리 비율 {self._ratio_pct()} (목표 {100 * self.bridge_success:.0f}%)"
            elif self.ctype == "detour" and self.phase == "blocked":
                reason = "시간 초과: 벽을 세운 뒤 다시 안정되지 않았습니다"
            else:
                reason = "시간 초과: 경로 안정에 도달하지 못했습니다"
        self._finish_fail(t, reason)

    @property
    def status_text(self) -> str:
        """UI 표시용 한국어 한 줄."""
        s = self._status_core()
        if self.record_invalid:
            s += " (되돌리기/불러오기 후 — 기록 저장 안 함)"
        return s

    def _status_core(self) -> str:
        t = int(self.sim.tick)
        if self.phase == "done":
            if self.success:
                if self.ctype == "double_bridge_late":
                    return f"성공! 짧은 다리로 전환: {_fmt(self.record)} tick (문이 열린 뒤)"
                if self.ctype == "detour":
                    return f"성공! 우회 기록 {_fmt(self.record)} tick (벽 설치 뒤 다시 안정)"
                if self.ctype == "double_bridge":
                    return f"성공! 짧은 다리 비율 80% 달성: {_fmt(self.record)} tick"
                return f"성공! 경로 안정 기록 {_fmt(self.record)} tick"
            return f"실패: {self.fail_reason or '-'}"
        m = self.trip_mean
        trip = f"평균 왕복 {_fmt(m)}/{_fmt(self.threshold)} tick (운반 {self.trip_count}/{self.window})"
        if not math.isfinite(self.best_round_trip):
            return "먹이에 닿을 수 없습니다 — 맵을 확인하세요"
        if self.phase == "gate_open":
            return (f"짧은 다리 열림 +{_fmt(t - self.gate_tick)} tick — 짧은 다리 {self._ratio_pct()} "
                    f"(창 안 통과 {self.bridge_window_count}), 목표 {100 * self.bridge_success:.0f}%")
        if self.phase == "blocked":
            return f"우회 중 +{_fmt(t - self.block_tick)} tick — {trip}"
        head = f"{PHASE_LABELS[self.phase]} {_fmt(t - self.start_tick)} tick — {trip}"
        if self._bridge:
            head += f" | 짧은 다리 {self._ratio_pct()} (통과 {self.bridge_window_count})"
        return head

    # ------------------------------------------------------------------
    # 상태 저장·복원 (전체 상태 저장 파일, 되돌리기)
    # ------------------------------------------------------------------
    _STATE_SCALARS = (
        "ctype", "map_id", "switch_limit", "start_tick", "_last_tick", "phase", "stable_tick", "record",
        "success", "gate_tick", "block_tick", "restable_tick", "record_gene_mean", "stable_trip_mean",
        "fail_reason", "_trip_n", "_trip_sum", "_epoch", "deliveries", "excluded_trips", "_bs_sum", "_bl_sum",
        "short_total", "long_total", "_bridge_start", "_bridge_last_t", "block_shape", "_block_cells",
        "record_invalid", "invalid_reason",
    )
    STATE_FORMAT = "ant_kingdom.challenge_runner"

    def get_state(self) -> dict:
        """러너 상태 전체 (JSON 으로 쓸 수 있는 dict)."""
        from .backend import to_numpy
        d = {"format": self.STATE_FORMAT, "version": 1}
        for k in self._STATE_SCALARS:
            d[k] = _jsonable(getattr(self, k))
        ib = self.initial_best_round_trip
        d["initial_best_round_trip"] = float(ib) if math.isfinite(ib) else None
        d["events"] = [[int(t), str(s)] for t, s in self.events]
        d["trip_buf"] = [int(v) for v in self._trip_buf.tolist()]
        d["trip_series"] = [v.tolist() for v in self._trip_series.get()]
        d["bridge_series"] = [v.tolist() for v in self._bridge_series.get()]
        d["bs"] = [int(v) for v in self._bs.tolist()]
        d["bl"] = [int(v) for v in self._bl.tolist()]
        ok = np.flatnonzero(to_numpy(self._pick_ok))
        d["pick"] = [ok.tolist(), to_numpy(self._pick_uid)[ok].tolist()]
        if self._bridge:
            r = to_numpy(self._in_r)
            nz = np.flatnonzero(r)
            d["bridge_in"] = [nz.tolist(), r[nz].tolist(), to_numpy(self._in_side)[nz].tolist(),
                              to_numpy(self._in_uid)[nz].tolist()]
            d["n_prev"] = int(self._n_prev)
        return d

    def set_state(self, d: dict) -> None:
        """``get_state()`` 의 상태로 돌아간다. 저장 뒤 같은 tick 에 바꾼 지형(문 열기·우회 벽)은 다시 맞춘다."""
        xp = self._xp
        if d.get("ctype", self.ctype) != self.ctype:
            raise ValueError("과제 종류가 다른 러너 상태입니다")
        for k in self._STATE_SCALARS:
            if k in d:
                setattr(self, k, d[k])
        ib = d.get("initial_best_round_trip")
        self.initial_best_round_trip = math.inf if ib is None else float(ib)
        self.events = [(int(t), str(s)) for t, s in d.get("events", [])]
        buf = np.asarray(d.get("trip_buf", []), dtype=np.int64)
        if buf.size == self.window:
            self._trip_buf = buf.copy()
        else:                                   # 창 크기가 바뀐 설정 → 운반 평균만 새로
            self._trip_buf = np.zeros(self.window, dtype=np.int64)
            self._trip_n = 0
            self._trip_sum = 0
        for name, key in (("_trip_series", "trip_series"), ("_bridge_series", "bridge_series")):
            s = _Series()
            tv = d.get(key) or [[], []]
            for tt, vv in zip(tv[0], tv[1]):
                s.add(float(tt), float(vv))
            setattr(self, name, s)
        for name, key in (("_bs", "bs"), ("_bl", "bl")):
            arr = np.asarray(d.get(key, []), dtype=np.int32)
            if arr.size != self.bridge_window:
                arr = np.zeros(self.bridge_window, dtype=np.int32)
            setattr(self, name, arr.copy())
        self._bs_sum = int(self._bs.sum())
        self._bl_sum = int(self._bl.sum())
        self._pick_ok[...] = False
        self._pick_uid[...] = -1
        slots, uids = d.get("pick") or [[], []]
        if len(slots):
            si = xp.asarray(np.asarray(slots, dtype=np.int64))
            self._pick_ok[si] = True
            self._pick_uid[si] = xp.asarray(np.asarray(uids, dtype=np.int64))
        if self._bridge:
            self._in_r[...] = 0
            self._in_side[...] = 0
            self._in_uid[...] = -1
            bi = d.get("bridge_in") or [[], [], [], []]
            if len(bi[0]):
                si = xp.asarray(np.asarray(bi[0], dtype=np.int64))
                self._in_r[si] = xp.asarray(np.asarray(bi[1], dtype=np.int8))
                self._in_side[si] = xp.asarray(np.asarray(bi[2], dtype=np.int8))
                self._in_uid[si] = xp.asarray(np.asarray(bi[3], dtype=np.int64))
            self._n_prev = int(d.get("n_prev", 0))
        self._reconcile_terrain()
        self._recompute_best()

    def _reconcile_terrain(self) -> None:
        """상태가 말하는 단계와 지형을 맞춘다: 시뮬레이션 스냅샷은 러너가 그 tick 에 문을 열거나 벽을 세우기
        직전에 찍히므로, 그 tick 의 사본으로 되돌리면 같은 지형 변경을 한 번 더 해 준다."""
        world = self.sim.world
        terrain = self._terrain_host()
        if self.ctype == "double_bridge_late" and self._gate_mask is not None:
            if self.gate_tick is not None and bool((terrain[self._gate_mask] == WALL).any()):
                world.apply_mask_terrain(self._gate_mask, EMPTY)
        if self.ctype == "detour" and self.block_tick is not None:
            m = self._block_mask_host()
            if m is not None and m.any() and not bool((terrain[m] == WALL).all()):
                world.apply_mask_terrain(m, WALL)

    # ------------------------------------------------------------------
    # 그래프·조회
    # ------------------------------------------------------------------
    def trip_series(self) -> tuple[np.ndarray, np.ndarray]:
        """(tick, 최근 100번 운반 평균 왕복 tick) — SERIES_EVERY tick 마다 한 점."""
        return self._trip_series.get()

    def bridge_series(self) -> tuple[np.ndarray, np.ndarray]:
        """(tick, 짧은 다리 통과 비율 1,000 tick 이동평균 0~1) — 이중 다리 과제만, 아니면 빈 배열."""
        if not self._bridge:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        return self._bridge_series.get()

    def gene_mean(self) -> list[float]:
        """군집 0 의 현재 유전자 평균 (8개, GENE_NAMES 순서)."""
        mean, _ = self.sim.colony_gene_stats(0)
        return [float(v) for v in mean]

    def detach(self) -> None:
        """시뮬레이션 콜백에서 뗀다 (여러 번 불러도 된다)."""
        cbs = self.sim.callbacks
        while self in cbs:
            cbs.remove(self)

    def summary(self) -> dict:
        """결과 dict (JSON 가능한 값만)."""
        def fin(v):
            return None if v is None or not math.isfinite(float(v)) else float(v)
        return {
            "map_id": self.map_id, "ctype": self.ctype, "label": self.label, "phase": self.phase,
            "success": self.success, "record": self.record, "stable_tick": self.stable_tick,
            "gate_tick": self.gate_tick, "block_tick": self.block_tick, "restable_tick": self.restable_tick,
            "start_tick": self.start_tick, "ticks": int(self.sim.tick),
            "best_round_trip": fin(self.best_round_trip),
            "initial_best_round_trip": fin(self.initial_best_round_trip),
            "threshold": fin(self.threshold), "trip_mean": fin(self.trip_mean), "deliveries": int(self.deliveries),
            "excluded_trips": int(self.excluded_trips), "record_invalid": bool(self.record_invalid),
            "stable_trip_mean": self.stable_trip_mean,
            "bridge_ratio": self.bridge_ratio, "bridge_window_count": self.bridge_window_count,
            "short_total": int(self.short_total), "long_total": int(self.long_total),
            "block_shape": self.block_shape, "fail_reason": self.fail_reason,
            "status_text": self.status_text, "events": [[int(t), s] for t, s in self.events],
            "gene_mean": self.gene_mean(), "record_gene_mean": self.record_gene_mean,
        }

    def save_record(self, path=None) -> bool:
        """성공했으면 이 맵·과제의 최고 기록으로 저장을 시도한다 (갱신하면 True).

        되돌리기·불러오기로 과제 상태를 잃고 이어 받은 측정(``record_invalid``)은 저장하지 않는다.
        """
        if not self.success or self.record is None or self.record_invalid:
            return False
        return save_record(self.map_id, self.ctype, self.record, self.record_gene_mean or self.gene_mean(),
                           bool(self.sim.cfg.evolution), path=path)


# ---------------------------------------------------------------------------
# 최고 기록 (작을수록 좋음)
# ---------------------------------------------------------------------------
RECORDS_FORMAT = "ant_kingdom.records"


def records_path(path=None):
    """기록 파일 경로: 인자 > $ANT_KINGDOM_HOME/records.json > ~/.ant_kingdom/records.json."""
    import os
    from pathlib import Path
    if path is not None:
        return Path(path)
    home = os.environ.get("ANT_KINGDOM_HOME")
    base = Path(home) if home else Path.home() / ".ant_kingdom"
    return base / "records.json"


def load_records(path=None) -> dict:
    """최고 기록 표: ``{map_id: {ctype: entry}}``.

    entry = ``{"record": tick, "gene_mean": [8], "gene_names": [...], "evolution": bool, "saved_at": "…",
    "modes": {"evo": {...}, "noevo": {...}}}`` — 위쪽 값은 진화 켜기/끄기를 가리지 않은 최고 기록,
    ``modes`` 는 모드별 최고 기록. 파일이 없거나 깨졌으면 빈 dict.
    """
    import json
    p = records_path(path)
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    recs = data.get("records", data if data.get("format") != RECORDS_FORMAT else {})
    return recs if isinstance(recs, dict) else {}


def save_record(map_id, ctype, record_ticks, gene_mean, evolution, path=None) -> bool:
    """맵·과제의 최고 기록(작을수록 좋음)이면 저장하고 True. 모드(진화 켬/끔)별 최고 기록도 함께 갱신한다."""
    import datetime
    import json
    import os
    from .config import GENE_NAMES
    if record_ticks is None:
        return False
    rec = int(record_ticks)
    p = records_path(path)
    recs = load_records(p)
    by_map = recs.setdefault(str(map_id), {})
    if not isinstance(by_map, dict):
        by_map = recs[str(map_id)] = {}
    cur = by_map.get(str(ctype))
    genes = [float(v) for v in (gene_mean if gene_mean is not None else [])]
    entry = {"record": rec, "gene_mean": genes, "gene_names": list(GENE_NAMES), "evolution": bool(evolution),
             "saved_at": datetime.datetime.now().isoformat(timespec="seconds")}
    mode = "evo" if evolution else "noevo"
    modes = dict(cur.get("modes", {})) if isinstance(cur, dict) else {}
    changed = False
    old_mode = modes.get(mode)
    if not isinstance(old_mode, dict) or rec < int(old_mode.get("record", 1 << 62)):
        modes[mode] = {k: entry[k] for k in ("record", "gene_mean", "saved_at")}
        changed = True
    best = not isinstance(cur, dict) or rec < int(cur.get("record", 1 << 62))
    if best:
        new = dict(entry)
        new["modes"] = modes
        by_map[str(ctype)] = new
        changed = True
    elif changed:
        cur["modes"] = modes
    if changed:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"format": RECORDS_FORMAT, "version": 1, "records": recs}, f, ensure_ascii=False, indent=2)
        os.replace(tmp, p)
    return bool(best)


# ---------------------------------------------------------------------------
# 헤드리스 실행
# ---------------------------------------------------------------------------
def run_challenge(map_data, ctype=None, seed=1, evolution=False, max_ticks=20000, cfg=None,
                  initial_ants=300, *, switch_limit=LATE_SWITCH_LIMIT) -> dict:
    """과제 하나를 화면 없이 끝까지(또는 ``max_ticks`` 까지) 돌리고 결과 dict 를 돌려준다.

    결과: ``ChallengeRunner.summary()`` 의 키(stable_tick, record, success, best_round_trip, threshold,
    trip_mean, bridge_ratio, events, status_text, gene_mean …) + seed, evolution, initial_ants, map_name,
    trip_series / bridge_series (리스트), elapsed_sec, tps. ``elapsed_sec``·``tps`` 만 실행마다 다르다.
    """
    import time
    from .config import Config
    from .sim import Simulation

    c = (cfg.copy() if cfg is not None else Config())
    c.evolution = bool(evolution)
    c.initial_ants = int(initial_ants)
    c.snapshot_interval = 0                    # 헤드리스: 자동 스냅샷 끔 (속도·메모리)
    sim = Simulation(c, map_data, mode="challenge", seed=int(seed))
    runner = ChallengeRunner(sim, ctype, switch_limit=switch_limit)
    if isinstance(map_data, str):
        runner.map_id = map_data
    t0 = time.perf_counter()
    limit = int(max_ticks)
    while runner.phase != "done" and sim.tick < limit:
        sim.step()                             # 끝난 tick 에서 정확히 멈추도록 한 tick 씩
    if runner.phase != "done":
        runner.finish()
    dt = time.perf_counter() - t0
    out = runner.summary()
    ts, tv = runner.trip_series()
    bs, bv = runner.bridge_series()
    out.update({
        "seed": int(seed), "evolution": bool(evolution), "initial_ants": int(initial_ants),
        "max_ticks": limit, "map_name": str(sim.map_data.get("name", "")),
        "trip_series": [ts.tolist(), tv.tolist()], "bridge_series": [bs.tolist(), bv.tolist()],
        "elapsed_sec": round(dt, 3), "tps": round(sim.tick / dt, 1) if dt > 0 else None,
    })
    runner.detach()
    return out
