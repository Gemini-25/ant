"""도전 과제 (명세 10장): 다익스트라·경로 유틸 + 과제 러너.

이 파일의 **현재 내용은 순수 유틸 부분만**이다(지형 배열만 다루는 NumPy 코드, backend 불필요):
  ``dijkstra_field`` / ``shortest_time`` / ``map_shortest_time`` — 이론 최단 이동 tick,
  ``nest_mask`` / ``food_mask`` / ``region_mask`` — 출발·도착·구역 마스크,
  ``trace_path`` / ``detour_block_shape`` — 최단 경로 셀과 그 중간을 막는 벽 도형,
  ``make_maze`` / ``maze_layout`` — DFS 격자 미로.
경로 안정 추적기와 과제 4종의 러너 클래스는 다음 단계에서 다른 담당이 **이 파일 아래쪽에 추가**한다.
(유틸 함수의 이름·시그니처는 프리셋 생성 스크립트와 테스트가 쓰므로 바꾸지 않는다.)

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
from .config import MUD, WALL, WATER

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
