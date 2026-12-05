"""월드 뷰 RGBA 합성 (명세 2장·9장).

프레임마다 한 번, 시뮬레이션 배열이 있는 곳(xp: CuPy 또는 NumPy)에서 화면 크기 RGBA 이미지를
합성하고 마지막에 `backend.to_numpy` 로 CPU 에 한 번만 옮긴다. Dear PyGui 를 import 하지 않으므로
화면 없이도 테스트할 수 있다.

합성 순서
---------
1. 격자 해상도(H, W) 바탕: 지형 색(계절별 바탕색, 물웅덩이) → 먹이(양에 따른 진하기)
   → 페로몬(FOOD 초록, HOME 파랑, ALARM 빨강, 1 − e^(−kP) 매핑, 가법 혼합) → 영역 지도.
2. 카메라(중심, 줌)로 뷰 픽셀 → 셀 인덱스 표를 만들어 두고(카메라·크기가 바뀔 때만 다시 계산)
   바탕을 한 번에 모은다(gather).
3. 화면 해상도에서 벡터 산포로 그린다: 둥지·여왕, 알, 개미(점 / 방향 선 / 계급 모양,
   유전자 색칠, 먹이 든 개미 강조), 선택 개미 꼬리, 개미핥기, 빗줄, 붓 테두리.

좌표: 줌 = 셀 하나가 차지하는 화면 픽셀 수(0.5~8). 뷰 픽셀 (sx, sy) 의 중심은 월드
``(cx + (sx + 0.5 − vw/2)/zoom, cy + (sy + 0.5 − vh/2)/zoom)`` 이다(셀 (i, j) 는 [i, i+1)×[j, j+1)).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .backend import IS_GPU, to_numpy, xp
from .config import ALARM, FOOD, GENE_MAX, GENE_MIN, HOME, MUD, SCOUT, SOLDIER, WALL, WATER

ZOOM_MIN = 0.5
ZOOM_MAX = 8.0

# ---------------------------------------------------------------------------
# 색 (0..1)
# ---------------------------------------------------------------------------
BACKGROUND = (0.05, 0.05, 0.06)            # 맵 바깥
GROUND_DEFAULT = (0.20, 0.18, 0.14)        # 계절 끔
SEASON_GROUND = (                          # 봄·여름·가을·겨울 바탕색
    (0.19, 0.21, 0.13),
    (0.25, 0.21, 0.11),
    (0.27, 0.17, 0.09),
    (0.30, 0.32, 0.36),
)
TERRAIN_COLORS = {
    WALL: (0.36, 0.36, 0.38),
    WATER: (0.13, 0.30, 0.66),
    MUD: (0.40, 0.27, 0.13),
}
PUDDLE_COLOR = (0.30, 0.50, 0.85)
FOOD_COLOR = (0.98, 0.70, 0.18)
FOOD_FULL = 30.0                            # 이 양 이상이면 가장 진하게
PHERO_COLORS = {                            # 가법 혼합
    FOOD: (0.10, 0.95, 0.25),
    HOME: (0.20, 0.45, 1.00),
    ALARM: (1.00, 0.18, 0.12),
}
PHERO_K = 1.3                               # 1 − exp(−k·P)
PHERO_GAIN = 0.78
# 길 위 페로몬은 상한(10) 근처까지 차므로 FOOD 는 덜 가파르게(k 0.8) 매핑해 길의 진하기 차이가 보이고
# 길 위 개미(빨강·노랑 점)가 묻히지 않게 밝기 상한을 낮춘다. 집 페로몬은 거의 모든 개미가 늘 뿌려
# 맵 전체를 덮으므로 더 약하게 (먹이 길이 묻히지 않게).
PHERO_KIND_K = {FOOD: 0.8, HOME: 0.6, ALARM: PHERO_K}
PHERO_KIND_GAIN = {FOOD: 0.62, HOME: 0.42, ALARM: PHERO_GAIN}
TERRITORY_ALPHA = 0.33
CARRY_COLOR = (1.00, 0.95, 0.40)
CARRY_HALO = (1.00, 1.00, 1.00)            # 유전자 색칠 중 먹이 든 개미의 테두리
OUTLINE_COLOR = (0.03, 0.03, 0.03)         # 개미 테두리 (점·계급 모양)
OUTLINE_ALPHA = 0.55
EGG_COLOR = (0.96, 0.93, 0.80)
TRAIL_COLOR = (1.0, 0.35, 0.95)          # 자홍: 페로몬 색(청록·초록·파랑)과 겹치지 않는다
SELECT_COLOR = (1.0, 1.0, 1.0)
ANTEATER_COLOR = (0.42, 0.28, 0.20)
ANTEATER_RING = (0.95, 0.35, 0.25)
RAIN_COLOR = (0.75, 0.82, 0.95)
CURSOR_COLOR = (1.0, 1.0, 1.0)
GENE_LOW = (0.15, 0.30, 1.00)               # 유전자 색칠: 낮음 파랑 → 높음 노랑
GENE_MID = (0.20, 0.80, 0.70)
GENE_HIGH = (1.00, 0.90, 0.10)

ANT_MODES = ("dot", "dir", "caste")
ANT_MODE_LABELS = ("점", "방향 선", "계급 모양")


def gene_colormap(v):
    """0..1 값 배열 → (…, 3) 색 (파랑 → 청록 → 노랑). xp/np 배열 모두 받는다."""
    m = np if isinstance(v, np.ndarray) else xp
    v = m.clip(v, 0.0, 1.0).astype(m.float32)
    lo = m.asarray(GENE_LOW, dtype=m.float32)
    mid = m.asarray(GENE_MID, dtype=m.float32)
    hi = m.asarray(GENE_HIGH, dtype=m.float32)
    t1 = m.clip(v * 2.0, 0.0, 1.0)[..., None]
    t2 = m.clip(v * 2.0 - 1.0, 0.0, 1.0)[..., None]
    first = lo + (mid - lo) * t1
    return m.where(v[..., None] < 0.5, first, mid + (hi - mid) * t2).astype(m.float32)


# ---------------------------------------------------------------------------
# 카메라
# ---------------------------------------------------------------------------
class Camera:
    """월드 뷰 카메라: 중심(cx, cy, 셀 단위)과 줌(셀당 화면 픽셀, 0.5~8)."""

    def __init__(self, cx: float = 256.0, cy: float = 192.0, zoom: float = 1.0):
        self.cx = float(cx)
        self.cy = float(cy)
        self.zoom = float(min(ZOOM_MAX, max(ZOOM_MIN, zoom)))

    def key(self) -> tuple:
        return (round(self.cx, 4), round(self.cy, 4), round(self.zoom, 6))

    def screen_to_world(self, sx, sy, vw: int, vh: int):
        """뷰 픽셀 좌표(왼쪽 위 0,0, 실수 가능) → 월드 좌표(셀 단위 실수)."""
        z = self.zoom
        return self.cx + (sx - vw * 0.5) / z, self.cy + (sy - vh * 0.5) / z

    def world_to_screen(self, wx, wy, vw: int, vh: int):
        """월드 좌표 → 뷰 픽셀 좌표(실수)."""
        z = self.zoom
        return (wx - self.cx) * z + vw * 0.5, (wy - self.cy) * z + vh * 0.5

    def set_zoom(self, zoom: float) -> None:
        self.zoom = float(min(ZOOM_MAX, max(ZOOM_MIN, zoom)))

    def zoom_at(self, factor: float, sx: float, sy: float, vw: int, vh: int) -> None:
        """마우스 위치 (sx, sy) 아래의 월드 점이 그대로 있도록 줌을 factor 배 한다."""
        wx, wy = self.screen_to_world(sx, sy, vw, vh)
        self.set_zoom(self.zoom * float(factor))
        z = self.zoom
        self.cx = wx - (sx - vw * 0.5) / z
        self.cy = wy - (sy - vh * 0.5) / z

    def pan(self, dx_px: float, dy_px: float) -> None:
        """화면을 (dx, dy) 픽셀만큼 끌었다: 내용이 같은 방향으로 움직이게 중심을 반대로 옮긴다."""
        self.cx -= dx_px / self.zoom
        self.cy -= dy_px / self.zoom

    def center_on(self, wx: float, wy: float) -> None:
        self.cx = float(wx)
        self.cy = float(wy)

    def fit(self, W: int, H: int, vw: int, vh: int, margin: float = 0.98) -> None:
        """월드 전체가 뷰에 들어오게 맞춘다."""
        z = min(vw / max(1, W), vh / max(1, H)) * margin
        self.set_zoom(z)
        self.cx = W * 0.5
        self.cy = H * 0.5

    def clamp(self, W: int, H: int) -> None:
        """중심이 맵 밖으로 너무 나가지 않게 한다."""
        self.cx = float(min(max(self.cx, 0.0), float(W)))
        self.cy = float(min(max(self.cy, 0.0), float(H)))


# ---------------------------------------------------------------------------
# 그리기 옵션
# ---------------------------------------------------------------------------
@dataclass
class RenderOptions:
    pheromone: bool = True
    phero_colony: int = -1              # −1 = 모든 군집 합, 그 외 군집 번호
    phero_kinds: tuple = (True, True, True)     # FOOD, HOME, ALARM
    territory: bool = False
    show_food: bool = True
    ant_mode: str = "dot"               # "dot" | "dir" | "caste"
    show_ants: bool = True
    ant_outline: bool = True            # 점·계급 모양 개미에 어두운 테두리
    gene_color: bool = False
    gene_index: int = 2
    highlight_carry: bool = True
    show_eggs: bool = True
    show_nests: bool = True
    show_predators: bool = True
    rain_fx: bool = True
    selected_slot: int = -1
    trail: object = None                # (k, 2) 월드 좌표 (오래된 것부터)
    cursor: object = None               # (wx, wy, 반지름 셀) 붓 테두리
    time: float = 0.0                   # 애니메이션 시각 (초, 빗줄용)


# ---------------------------------------------------------------------------
# 스텐실 (화면 픽셀 오프셋)
# ---------------------------------------------------------------------------
def _disc_offsets(r: float):
    ri = int(math.ceil(r))
    pts = [(dx, dy) for dy in range(-ri, ri + 1) for dx in range(-ri, ri + 1)
           if dx * dx + dy * dy <= r * r + 0.25]
    if not pts:
        pts = [(0, 0)]
    a = np.asarray(pts, dtype=np.int64)
    return a[:, 0], a[:, 1]


def _block_offsets(s: int):
    """s×s 정사각형 (왼쪽 위 기준)."""
    g = np.arange(s, dtype=np.int64)
    dx, dy = np.meshgrid(g, g)
    return dx.reshape(-1), dy.reshape(-1)


def _triangle_offsets(size: float, angle: float):
    """꼭짓점이 angle 방향을 향하는 삼각형 (중심 기준)."""
    c, s = math.cos(angle), math.sin(angle)
    tip = (size * c, size * s)
    bx, by = -0.6 * size * c, -0.6 * size * s
    px, py = -s * 0.75 * size, c * 0.75 * size
    p0, p1, p2 = tip, (bx + px, by + py), (bx - px, by - py)
    ri = int(math.ceil(size)) + 1
    pts = []

    def cross(a, b, p):
        return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])

    for dy in range(-ri, ri + 1):
        for dx in range(-ri, ri + 1):
            p = (dx, dy)
            d1, d2, d3 = cross(p0, p1, p), cross(p1, p2, p), cross(p2, p0, p)
            neg = d1 < -0.3 or d2 < -0.3 or d3 < -0.3
            pos = d1 > 0.3 or d2 > 0.3 or d3 > 0.3
            if not (neg and pos):
                pts.append(p)
    if not pts:
        pts = [(0, 0)]
    a = np.asarray(pts, dtype=np.int64)
    return a[:, 0], a[:, 1]


def _ring_points(r: float):
    """반지름 r 픽셀 원둘레의 오프셋 (실수 → 반올림, 중복 제거)."""
    n = max(8, int(2 * math.pi * r * 1.5))
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    pts = np.stack([np.round(r * np.cos(t)), np.round(r * np.sin(t))], axis=1).astype(np.int64)
    pts = np.unique(pts, axis=0)
    return pts[:, 0], pts[:, 1]


class Renderer:
    """시뮬레이션 상태를 화면 RGBA(float32, 0..1)로 합성한다.

    ``channels=3`` 이면 알파 없이 RGB 로 합성한다 (텍스처 전송량이 25% 줄어 소프트웨어 GL 에서 빠르다).
    """

    TRI_BINS = 16

    def __init__(self, channels: int = 4):
        if channels not in (3, 4):
            raise ValueError("channels 는 3 또는 4")
        self.channels = int(channels)
        self._map_key = None
        self._region = None          # (sy0, sy1, sx0, sx1) 맵이 보이는 화면 영역
        self._idx = None             # (rh, rw) 영역 픽셀 → 셀 평탄 인덱스 (xp, intp)
        self._out = None             # (vh, vw, 4) xp float32
        self._gbuf = None            # (rh, rw, 4) gather 버퍼
        self._terrain_key = None
        self._terrain_rgb = None     # (3, H, W) xp float32
        self._planar = None          # (3, H, W) 작업 버퍼
        self._base4 = None           # (H, W, 4) 바탕 RGBA
        self._stencil_cache: dict = {}
        rs = np.random.default_rng(12345)      # 화면 효과 전용 (시뮬레이션 난수와 무관)
        self._rain_uv = rs.random((700, 2)).astype(np.float32)
        self._rain_len = (6 + rs.random(700) * 8).astype(np.float32)
        self.last_stats: dict = {}

    # ------------------------------------------------------------------
    # 캐시
    # ------------------------------------------------------------------
    def _stencil(self, kind: str, size: float, extra: int = 0):
        key = (kind, round(float(size), 2), extra)
        st = self._stencil_cache.get(key)
        if st is None:
            if kind == "disc":
                dx, dy = _disc_offsets(size)
            elif kind == "block":
                dx, dy = _block_offsets(int(size))
            elif kind == "tri":
                dx, dy = _triangle_offsets(size, extra * 2 * math.pi / self.TRI_BINS)
            elif kind == "ring":
                dx, dy = _ring_points(size)
            else:
                raise ValueError(kind)
            st = (xp.asarray(dx), xp.asarray(dy))
            if len(self._stencil_cache) > 256:
                self._stencil_cache.clear()
            self._stencil_cache[key] = st
        return st

    def _ensure_map(self, camera: Camera, vw: int, vh: int, W: int, H: int) -> None:
        key = (camera.key(), vw, vh, W, H)
        if key == self._map_key:
            return
        self._map_key = key
        if self._out is None or self._out.shape[:2] != (vh, vw):
            self._out = xp.ones((vh, vw, self.channels), dtype=xp.float32)
        z = camera.zoom
        sx = np.arange(vw, dtype=np.float64) + 0.5
        sy = np.arange(vh, dtype=np.float64) + 0.5
        ix = np.floor(camera.cx + (sx - vw * 0.5) / z).astype(np.int64)
        iy = np.floor(camera.cy + (sy - vh * 0.5) / z).astype(np.int64)
        okx = np.flatnonzero((ix >= 0) & (ix < W))
        oky = np.flatnonzero((iy >= 0) & (iy < H))
        if okx.size == 0 or oky.size == 0:
            self._region = None
            self._idx = None
            self._gbuf = None
            return
        sx0, sx1 = int(okx[0]), int(okx[-1]) + 1
        sy0, sy1 = int(oky[0]), int(oky[-1]) + 1
        self._region = (sy0, sy1, sx0, sx1)
        idx = iy[sy0:sy1, None] * W + ix[None, sx0:sx1]
        self._idx = xp.asarray(idx.astype(np.intp))
        self._gbuf = xp.zeros((sy1 - sy0, sx1 - sx0, self.channels), dtype=xp.float32)

    def _terrain_layer(self, sim) -> None:
        world = sim.world
        ev = sim.events
        season = int(ev.season) if sim.cfg.season_enabled else -1
        key = (id(world), world.terrain_version, season, world.W, world.H)
        if key == self._terrain_key and self._terrain_rgb is not None:
            return
        self._terrain_key = key
        lut = np.zeros((256, 3), dtype=np.float32)
        lut[:, :] = SEASON_GROUND[season] if season >= 0 else GROUND_DEFAULT
        for v, c in TERRAIN_COLORS.items():
            lut[v] = c
        lut_x = xp.asarray(lut)
        t = world.terrain
        rgb = lut_x[t.astype(xp.intp)]                      # (H, W, 3)
        pud = world.puddle & (t == WATER)
        if bool(pud.any()):
            rgb[pud] = xp.asarray(PUDDLE_COLOR, dtype=xp.float32)
        self._terrain_rgb = xp.ascontiguousarray(xp.moveaxis(rgb, -1, 0)).astype(xp.float32)
        H, W = world.H, world.W
        if self._planar is None or self._planar.shape != (3, H, W):
            self._planar = xp.zeros((3, H, W), dtype=xp.float32)
            self._base4 = xp.ones((H, W, self.channels), dtype=xp.float32)

    # ------------------------------------------------------------------
    # 격자 해상도 바탕
    # ------------------------------------------------------------------
    def _compose_grid(self, sim, opts: RenderOptions) -> None:
        world = sim.world
        self._terrain_layer(sim)
        P = self._planar
        P[...] = self._terrain_rgb
        f32 = xp.float32
        if opts.show_food:
            # 먹이 셀은 드물다: 먹이가 있는 셀만 골라 섞는다
            food = world.food
            cells = xp.flatnonzero(food > 0.02)
            if int(cells.size):
                amt = food.reshape(-1)[cells] if food.flags.c_contiguous else food[cells // world.W, cells % world.W]
                a = xp.minimum(amt * f32(0.65 / FOOD_FULL), f32(0.65)) + f32(0.35)
                Pf = P.reshape(3, -1)
                for ch in range(3):
                    v = Pf[ch, cells]
                    Pf[ch, cells] = v + (f32(FOOD_COLOR[ch]) - v) * a
        if opts.pheromone:
            C = world.C
            cols = range(C) if opts.phero_colony < 0 else [int(opts.phero_colony)]
            cols = [c for c in cols if 0 <= c < C]
            for kind in (FOOD, HOME, ALARM):
                if not opts.phero_kinds[kind]:
                    continue
                active = [c for c in cols if world.layer_active[c][kind]]
                if not active:
                    continue
                v = world.phero[active[0], kind]
                if len(active) > 1:
                    v = v + sum(world.phero[c, kind] for c in active[1:])
                g = xp.exp(v * f32(-PHERO_KIND_K[kind]))
                g = (f32(1.0) - g) * f32(PHERO_KIND_GAIN[kind])
                col = PHERO_COLORS[kind]
                for ch in range(3):
                    if col[ch] > 0:
                        P[ch] += g * f32(col[ch])
        if opts.territory and len(sim.colonies) >= 1:
            terr = sim.territory()
            lut = np.zeros((len(sim.colonies) + 1, 3), dtype=np.float32)
            for i, col in enumerate(sim.colonies):
                lut[i] = np.asarray(col.color, dtype=np.float32) / 255.0
            lut_x = xp.asarray(lut)
            ti = terr.astype(xp.intp)
            ti = xp.where(ti < 0, len(sim.colonies), ti)
            a = xp.where(terr >= 0, f32(TERRITORY_ALPHA), f32(0.0))
            tc = lut_x[ti]
            for ch in range(3):
                pc = P[ch]
                pc *= (1.0 - a)
                pc += a * tc[..., ch]
        xp.clip(P, 0.0, 1.0, out=P)
        b4 = self._base4
        b4[..., 0] = P[0]
        b4[..., 1] = P[1]
        b4[..., 2] = P[2]

    # ------------------------------------------------------------------
    # 화면 해상도 산포
    # ------------------------------------------------------------------
    @staticmethod
    def _put(out, xs, ys, color, dx=None, dy=None, alpha: float | None = None) -> None:
        """정수 화면 좌표(xs, ys)마다 스텐실(dx, dy)을 찍는다. color (3,) 또는 (n, 3)."""
        if int(xs.size) == 0:
            return
        vh, vw = out.shape[:2]
        col = xp.asarray(color, dtype=xp.float32)
        if dx is not None:
            k = int(dx.size)
            xx = (xs[:, None] + dx[None, :]).reshape(-1)
            yy = (ys[:, None] + dy[None, :]).reshape(-1)
            if col.ndim == 2:
                col = xp.repeat(col, k, axis=0)
        else:
            xx, yy = xs, ys
        ok = (xx >= 0) & (xx < vw) & (yy >= 0) & (yy < vh)
        xx = xx[ok]
        yy = yy[ok]
        if col.ndim == 2:
            col = col[ok]
        if alpha is None:
            out[yy, xx, 0:3] = col
        else:
            a = xp.float32(alpha)
            out[yy, xx, 0:3] = out[yy, xx, 0:3] * (1.0 - a) + col * a

    def _ant_outline(self, out, xi, yi, z: float, mode: str, caste=None) -> None:
        """개미 모양보다 1픽셀쯤 큰 어두운 반투명 바탕 (점·계급 모양)."""
        col, a = OUTLINE_COLOR, OUTLINE_ALPHA

        def small(sel, r):
            if z < 2.6:
                dx, dy = self._stencil("block", 4)          # 2×2 점 둘레 1픽셀
                self._put(out, xi[sel] - 1, yi[sel] - 1, col, dx, dy, alpha=a)
            else:
                dx, dy = self._stencil("disc", r + 1.2)
                self._put(out, xi[sel], yi[sel], col, dx, dy, alpha=a)

        if mode != "caste" or caste is None:
            small(slice(None), 0.55 * z)
            return
        w_m = xp.flatnonzero(caste == 0)
        s_m = xp.flatnonzero(caste == SOLDIER)
        c_m = xp.flatnonzero(caste == SCOUT)
        if int(w_m.size):
            small(w_m, max(0.8, 0.5 * z))
        if int(s_m.size):
            dx, dy = self._stencil("disc", max(1.6, 0.9 * z) + 1.2)
            self._put(out, xi[s_m], yi[s_m], col, dx, dy, alpha=a)
        if int(c_m.size):
            dx, dy = self._stencil("disc", max(2.5, 1.1 * z) * 0.75 + 1.0)
            self._put(out, xi[c_m], yi[c_m], col, dx, dy, alpha=a)

    def _ant_layer(self, out, sim, camera: Camera, vw: int, vh: int, opts: RenderOptions) -> int:
        A = sim.ants
        n = A.n_hi
        if n == 0 or A.count == 0:
            return 0
        z = camera.zoom
        f32 = xp.float32
        pos = A.pos[:n]
        sx = (pos[:, 0] - f32(camera.cx)) * f32(z) + f32(vw * 0.5)
        sy = (pos[:, 1] - f32(camera.cy)) * f32(z) + f32(vh * 0.5)
        margin = 6.0 + 2.0 * z
        vis = A.alive[:n] & (sx > -margin) & (sx < vw + margin) & (sy > -margin) & (sy < vh + margin)
        idx = xp.flatnonzero(vis)
        m = int(idx.size)
        if m == 0:
            return 0
        sx = sx[idx]
        sy = sy[idx]
        # 색
        if opts.gene_color:
            gi = int(opts.gene_index) % len(GENE_MIN)
            lo, hi = GENE_MIN[gi], GENE_MAX[gi]
            v = (A.genes[idx, gi] - f32(lo)) * f32(1.0 / max(1e-9, hi - lo))
            colors = gene_colormap(v)
        else:
            lut = np.zeros((max(1, len(sim.colonies)), 3), dtype=np.float32)
            for i, col in enumerate(sim.colonies):
                lut[i] = np.asarray(col.color, dtype=np.float32) / 255.0
            colors = xp.asarray(lut)[A.colony[idx].astype(xp.intp)]
        xi = xp.floor(sx).astype(xp.int64)
        yi = xp.floor(sy).astype(xp.int64)
        mode = opts.ant_mode if opts.ant_mode in ANT_MODES else "dot"
        if opts.ant_outline and mode != "dir":
            # 어두운 테두리: 같은 색 페로몬 길(초록 군집 + 초록 FOOD 길 등) 위에서도 개미가 보이게
            self._ant_outline(out, xi, yi, z, mode, A.caste[idx] if mode == "caste" else None)
        if opts.highlight_carry:
            carry = A.carrying[idx] > 0
            if opts.gene_color:
                # 유전자 색칠 중에는 노랑이 "높은 값"이므로 색을 덮지 않고 흰 테두리(후광)로 강조한다
                cm = xp.flatnonzero(carry)
                if int(cm.size):
                    if z < 2.6:
                        hdx, hdy = self._stencil("block", 4)
                        self._put(out, xi[cm] - 1, yi[cm] - 1, CARRY_HALO, hdx, hdy)
                    else:
                        hdx, hdy = self._stencil("disc", 0.55 * z + 1.3)
                        self._put(out, xi[cm], yi[cm], CARRY_HALO, hdx, hdy)
            else:
                colors = xp.where(carry[:, None], xp.asarray(CARRY_COLOR, dtype=f32), colors)
        r_dot = 0.55 * z
        if mode == "dot":
            if z < 2.6:
                dx, dy = self._stencil("block", 2)
            else:
                dx, dy = self._stencil("disc", r_dot)
            self._put(out, xi, yi, colors, dx, dy)
        elif mode == "dir":
            L = max(4.0, 1.8 * z)
            h = A.heading[idx]
            hx = xp.cos(h)
            hy = xp.sin(h)
            steps = int(math.ceil(L)) + 1
            t = xp.linspace(-0.5 * L, 0.5 * L, steps, dtype=f32)
            px = xp.floor(sx[:, None] + hx[:, None] * t[None, :]).astype(xp.int64).reshape(-1)
            py = xp.floor(sy[:, None] + hy[:, None] * t[None, :]).astype(xp.int64).reshape(-1)
            cc = xp.repeat(colors * f32(0.85), steps, axis=0)
            if z >= 3.0:
                bdx, bdy = self._stencil("block", 2)
                self._put(out, px, py, cc, bdx, bdy)
            else:
                self._put(out, px, py, cc)
            # 머리 쪽 끝은 밝게
            hxp = xp.floor(sx + hx * f32(0.5 * L)).astype(xp.int64)
            hyp = xp.floor(sy + hy * f32(0.5 * L)).astype(xp.int64)
            self._put(out, hxp, hyp, xp.minimum(colors * f32(1.3), f32(1.0)))
        else:   # caste
            caste = A.caste[idx]
            r_w = max(0.8, 0.5 * z)
            r_s = max(1.6, 0.9 * z)
            w_m = xp.flatnonzero(caste == 0)
            s_m = xp.flatnonzero(caste == SOLDIER)
            c_m = xp.flatnonzero(caste == SCOUT)
            if int(w_m.size):
                if z < 2.6:
                    dx, dy = self._stencil("block", 2)
                else:
                    dx, dy = self._stencil("disc", r_w)
                self._put(out, xi[w_m], yi[w_m], colors[w_m], dx, dy)
            if int(s_m.size):
                dx, dy = self._stencil("disc", r_s)
                self._put(out, xi[s_m], yi[s_m], colors[s_m], dx, dy)
            if int(c_m.size):
                tri = max(2.5, 1.1 * z)
                h = A.heading[idx][c_m]
                bins = (xp.floor((h % f32(2 * math.pi)) * f32(self.TRI_BINS / (2 * math.pi)) + 0.5)
                        .astype(xp.int64) % self.TRI_BINS)
                bins_h = to_numpy(bins)
                for b in np.unique(bins_h).tolist():
                    sel = c_m[xp.asarray(np.flatnonzero(bins_h == b))]
                    dx, dy = self._stencil("tri", tri, int(b))
                    self._put(out, xi[sel], yi[sel], colors[sel], dx, dy)
        return m

    def _eggs_layer(self, out, sim, camera, vw, vh) -> None:
        z = camera.zoom
        dx, dy = self._stencil("disc", max(0.5, 0.35 * z))
        for col in sim.colonies:
            if col.n_eggs <= 0:
                continue
            e = np.flatnonzero(col.egg_alive)
            if e.size == 0:
                continue
            ex, ey = camera.world_to_screen(col.egg_pos[e, 0], col.egg_pos[e, 1], vw, vh)
            xs = xp.asarray(np.floor(ex).astype(np.int64))
            ys = xp.asarray(np.floor(ey).astype(np.int64))
            self._put(out, xs, ys, EGG_COLOR, dx, dy)

    def _nest_layer(self, out, sim, camera, vw, vh) -> None:
        z = camera.zoom
        r = float(sim.cfg.nest_radius) * z
        for col in sim.colonies:
            nx, ny = col.nest
            sx, sy = camera.world_to_screen(nx, ny, vw, vh)
            if sx < -r - 4 or sy < -r - 4 or sx > vw + r + 4 or sy > vh + r + 4:
                continue
            c = np.asarray(col.color, dtype=np.float32) / 255.0
            xs = xp.asarray(np.asarray([int(math.floor(sx))], dtype=np.int64))
            ys = xp.asarray(np.asarray([int(math.floor(sy))], dtype=np.int64))
            dx, dy = self._stencil("ring", max(2.0, r))
            self._put(out, xs, ys, np.minimum(c * 1.25, 1.0), dx, dy)
            if r > 5:
                dx, dy = self._stencil("ring", max(2.0, r - 1))
                self._put(out, xs, ys, c * 0.7, dx, dy)
            # 여왕: 살아 있으면 큰 점 + 밝은 테두리, 죽었으면 회색 점
            qr = max(2.5, 1.4 * z)
            dx, dy = self._stencil("disc", qr + 1)
            self._put(out, xs, ys, (0.05, 0.05, 0.05), dx, dy)
            dx, dy = self._stencil("disc", qr)
            qc = np.minimum(c * 1.2 + 0.15, 1.0) if col.queen_alive else np.asarray((0.45, 0.45, 0.45))
            self._put(out, xs, ys, qc, dx, dy)

    def _predator_layer(self, out, sim, camera, vw, vh) -> None:
        ev = sim.events
        if not ev.n_pred_alive:
            return
        z = camera.zoom
        alive = np.flatnonzero(ev.pred_alive)
        for p in alive.tolist():
            sx, sy = camera.world_to_screen(float(ev.pred_pos[p, 0]), float(ev.pred_pos[p, 1]), vw, vh)
            xs = xp.asarray(np.asarray([int(math.floor(sx))], dtype=np.int64))
            ys = xp.asarray(np.asarray([int(math.floor(sy))], dtype=np.int64))
            body = max(6.0, 2.8 * z)
            dx, dy = self._stencil("disc", body + 1.5)
            self._put(out, xs, ys, (0.95, 0.85, 0.60), dx, dy)          # 밝은 테두리: 어두운 땅에서도 보이게
            dx, dy = self._stencil("disc", body)
            self._put(out, xs, ys, ANTEATER_COLOR, dx, dy)
            # 주둥이: 이동 방향(목표 쪽)으로 짧은 선
            tx, ty = float(ev.pred_target[p, 0]), float(ev.pred_target[p, 1])
            ang = math.atan2(ty - float(ev.pred_pos[p, 1]), tx - float(ev.pred_pos[p, 0]))
            L = body * 1.9
            t = np.linspace(body * 0.6, L, max(3, int(L)))
            px = np.floor(sx + np.cos(ang) * t).astype(np.int64)
            py = np.floor(sy + np.sin(ang) * t).astype(np.int64)
            sdx, sdy = self._stencil("disc", max(0.6, 0.35 * z))
            self._put(out, xp.asarray(px), xp.asarray(py), ANTEATER_COLOR, sdx, sdy)
            # 포식 반경
            dx, dy = self._stencil("ring", max(3.0, float(sim.cfg.anteater_radius) * z))
            self._put(out, xs, ys, ANTEATER_RING, dx, dy, alpha=0.7)

    def _trail_layer(self, out, camera, vw, vh, trail) -> None:
        tr = np.asarray(trail, dtype=np.float64)
        if tr.ndim != 2 or tr.shape[0] < 2:
            return
        sx, sy = camera.world_to_screen(tr[:, 0], tr[:, 1], vw, vh)
        k = tr.shape[0]
        seg = max(2, int(math.ceil(2.2 * camera.zoom)))
        t = np.linspace(0.0, 1.0, seg, endpoint=False)
        x0, y0 = sx[:-1, None], sy[:-1, None]
        x1, y1 = sx[1:, None], sy[1:, None]
        # 순간이동(둥지 재배치 등)처럼 긴 구간은 잇지 않는다
        jump = (np.abs(x1 - x0) + np.abs(y1 - y0))[:, 0] > 40 * max(1.0, camera.zoom)
        px = (x0 + (x1 - x0) * t[None, :])
        py = (y0 + (y1 - y0) * t[None, :])
        keep = ~jump
        px = np.floor(px[keep]).astype(np.int64).reshape(-1)
        py = np.floor(py[keep]).astype(np.int64).reshape(-1)
        if px.size == 0:
            return
        # 오래된 쪽은 흐리게: 세 구간으로 나눠 알파를 달리한다
        n = px.size
        bdx, bdy = self._stencil("block", 2)
        for lo, hi, a in ((0, n // 3, 0.35), (n // 3, 2 * n // 3, 0.6), (2 * n // 3, n, 0.9)):
            if hi > lo:
                self._put(out, xp.asarray(px[lo:hi]), xp.asarray(py[lo:hi]), TRAIL_COLOR, bdx, bdy, alpha=a)
        del k

    def _selected_layer(self, out, sim, camera, vw, vh, slot: int) -> None:
        A = sim.ants
        if not (0 <= slot < A.capacity) or not bool(A.alive[slot]):
            return
        x, y = float(A.pos[slot, 0]), float(A.pos[slot, 1])
        sx, sy = camera.world_to_screen(x, y, vw, vh)
        xs = xp.asarray(np.asarray([int(math.floor(sx))], dtype=np.int64))
        ys = xp.asarray(np.asarray([int(math.floor(sy))], dtype=np.int64))
        r = max(4.0, 1.8 * camera.zoom)
        dx, dy = self._stencil("ring", r)
        self._put(out, xs, ys, SELECT_COLOR, dx, dy)
        dx, dy = self._stencil("ring", r + 1.5)
        self._put(out, xs, ys, (0.0, 0.0, 0.0), dx, dy, alpha=0.6)

    def _rain_layer(self, out, vw, vh, t: float) -> None:
        uv = self._rain_uv
        L = self._rain_len
        # 빗줄은 오른쪽 아래로 비스듬히 떨어진다 (초당 화면 높이의 1.4배)
        speed = 1.4 * vh
        x0 = (uv[:, 0] * (vw + 200) + t * speed * 0.25) % (vw + 200) - 100
        y0 = (uv[:, 1] * (vh + 200) + t * speed) % (vh + 200) - 100
        steps = 10
        s = np.linspace(0.0, 1.0, steps)
        px = np.floor(x0[:, None] + (L[:, None] * 0.25) * s[None, :]).astype(np.int64).reshape(-1)
        py = np.floor(y0[:, None] + L[:, None] * s[None, :]).astype(np.int64).reshape(-1)
        self._put(out, xp.asarray(px), xp.asarray(py), RAIN_COLOR, alpha=0.45)

    def _cursor_layer(self, out, camera, vw, vh, cursor) -> None:
        wx, wy, r = cursor
        sx, sy = camera.world_to_screen(float(wx), float(wy), vw, vh)
        rp = max(1.5, float(r) * camera.zoom)
        xs = xp.asarray(np.asarray([int(math.floor(sx))], dtype=np.int64))
        ys = xp.asarray(np.asarray([int(math.floor(sy))], dtype=np.int64))
        dx, dy = self._stencil("ring", rp)
        self._put(out, xs, ys, CURSOR_COLOR, dx, dy, alpha=0.6)

    # ------------------------------------------------------------------
    def compose(self, sim, camera: Camera, vw: int, vh: int, opts: RenderOptions | None = None) -> np.ndarray:
        """뷰 크기 (vh, vw, channels) float32 RGBA/RGB(0..1) 이미지를 만든다 (CPU NumPy 배열; 버퍼는 재사용된다)."""
        opts = opts or RenderOptions()
        vw = max(1, int(vw))
        vh = max(1, int(vh))
        world = sim.world
        W, H = world.W, world.H
        self._ensure_map(camera, vw, vh, W, H)
        out = self._out
        bg = xp.asarray(BACKGROUND, dtype=xp.float32)
        if self._region is None:
            out[..., 0:3] = bg
        else:
            # 맵이 보이지 않는 가장자리만 바탕색으로 (알파는 버퍼를 만들 때 1 로 채워 두고 건드리지 않는다)
            sy0, sy1, sx0, sx1 = self._region
            if sy0 > 0:
                out[:sy0, :, 0:3] = bg
            if sy1 < vh:
                out[sy1:, :, 0:3] = bg
            if sx0 > 0:
                out[sy0:sy1, :sx0, 0:3] = bg
            if sx1 < vw:
                out[sy0:sy1, sx1:, 0:3] = bg
            self._compose_grid(sim, opts)
            flat = self._base4.reshape(-1, self.channels)
            if IS_GPU:
                xp.take(flat, self._idx, axis=0, out=self._gbuf)
            else:
                np.take(flat, self._idx, axis=0, out=self._gbuf, mode="clip")
            sy0, sy1, sx0, sx1 = self._region
            out[sy0:sy1, sx0:sx1] = self._gbuf
        n_drawn = 0
        if opts.show_nests:
            self._nest_layer(out, sim, camera, vw, vh)
        if opts.show_eggs:
            self._eggs_layer(out, sim, camera, vw, vh)
        if opts.show_ants:
            n_drawn = self._ant_layer(out, sim, camera, vw, vh, opts)
        if opts.trail is not None:
            self._trail_layer(out, camera, vw, vh, opts.trail)       # 개미 위에: 개미 떼 속에서도 보이게
        if opts.selected_slot is not None and int(opts.selected_slot) >= 0:
            self._selected_layer(out, sim, camera, vw, vh, int(opts.selected_slot))
        if opts.show_predators:
            self._predator_layer(out, sim, camera, vw, vh)
        if opts.rain_fx and sim.events.rain_active:
            self._rain_layer(out, vw, vh, float(opts.time))
        if opts.cursor is not None:
            self._cursor_layer(out, camera, vw, vh, opts.cursor)
        self.last_stats = {"ants_drawn": n_drawn}
        return to_numpy(out)


__all__ = [
    "Camera", "RenderOptions", "Renderer", "ANT_MODES", "ANT_MODE_LABELS", "ZOOM_MIN", "ZOOM_MAX",
    "gene_colormap",
]
