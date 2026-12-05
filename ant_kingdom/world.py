"""세계: 지형, 먹이, 둥지, 페로몬 필드 (명세 3장, 계약서 4.1).

내부 배치
---------
격자 배열은 사방에 `PAD` 칸의 테두리를 둔 (H+2·PAD, W+2·PAD) 배열로 저장하고, 계약서의
`food`, `phero`, `blocked` … 는 그 안쪽 (H, W) 를 가리키는 **뷰**다(값을 고치면 내부 배열이 바뀐다).
테두리 덕분에
- 개미의 센서·충돌 검사가 맵 밖 좌표를 분기 없이 읽고(테두리 = 막힘, 페로몬 0),
- 페로몬 확산을 1차원으로 편 연속 배열 연산으로 처리한다(행 사이에 0 테두리가 끼어 있어
  좌우 이웃이 다음 행으로 번지지 않는다).

뷰는 연속 배열이 아니므로 `food.ravel()[i] = v` 처럼 평탄화한 복사본에 쓰면 반영되지 않는다.
`food[y, x] = v` 같은 일반 인덱싱은 그대로 동작한다. 그리기 API 를 거치지 않고 `terrain`/`food`
를 직접 고쳤다면 `World.refresh()` 를 불러 파생 맵(막힘, 먹이 색인)을 다시 만든다.
"""
from __future__ import annotations

import math

import numpy as np

from .backend import bincount, scatter_add, to_numpy, xp
from .config import ALARM, EMPTY, FOOD, HOME, MUD, WALL, WATER  # noqa: F401

PAD = 5                 # 테두리 폭 (먹이 감지 스텐실 반경 이상이어야 한다)
CORPSE_SOURCE = -2      # source_id 값: 먹이원 밖에 떨어진 시체 먹이(들고 있던 먹이 포함). −1 은 붓으로 칠한 먹이
PHERO_EPS = 1e-18       # 이 값 미만의 페로몬은 0 으로 내린다 (비정규수(denormal) 연산 지연 방지)
PHERO_FLUSH_EVERY = 8   # 위 내림을 몇 번의 갱신마다 할지
SOURCE_CHECK_EVERY = 30  # 먹이원 잔량 확인 간격 (tick)


def disc_offsets(radius: float):
    """반지름 안 정수 오프셋 (dx, dy) 를 거리 오름차순으로. 호스트 int 배열 2개."""
    r = int(math.floor(radius))
    pts = [(dx * dx + dy * dy, dy, dx) for dy in range(-r, r + 1) for dx in range(-r, r + 1)
           if dx * dx + dy * dy <= radius * radius + 1e-9]
    pts.sort()
    dx = np.asarray([p[2] for p in pts], dtype=np.intp)
    dy = np.asarray([p[1] for p in pts], dtype=np.intp)
    return dx, dy


class World:
    def __init__(self, cfg, width: int, height: int, n_colonies: int = 1):
        self.cfg = cfg
        self.W = W = int(width)
        self.H = H = int(height)
        self.C = C = int(n_colonies)
        self.Wp = Wp = W + 2 * PAD
        self.Hp = Hp = H + 2 * PAD
        self.plane = Wp * Hp
        inner = (slice(PAD, PAD + H), slice(PAD, PAD + W))
        self._inner = inner

        self.terrain = xp.zeros((H, W), dtype=xp.uint8)
        self._foodp = xp.zeros((Hp, Wp), dtype=xp.float32)
        self.food = self._foodp[inner]
        self._infp = xp.zeros((Hp, Wp), dtype=bool)
        self.food_infinite = self._infp[inner]
        self._srcp = xp.full((Hp, Wp), -1, dtype=xp.int16)
        self.source_id = self._srcp[inner]
        self._pp = xp.zeros((C, 3, Hp, Wp), dtype=xp.float32)
        self.phero = self._pp[:, :, PAD:PAD + H, PAD:PAD + W]
        self._blockp = xp.ones((Hp, Wp), dtype=bool)          # 테두리 = 막힘
        self._blockp[inner] = False
        self.blocked = self._blockp[inner]
        self._speedp = xp.ones((Hp, Wp), dtype=xp.float32)    # 진흙 = cfg.mud_speed
        self.puddle = xp.zeros((H, W), dtype=bool)
        self._hasfp = xp.zeros((Hp, Wp), dtype=bool)          # 집을 수 있는 먹이가 있는 셀
        self._nearp = xp.zeros((Hp, Wp), dtype=xp.int16)      # 감지 반경 안의 먹이 셀 수

        # 평탄화 뷰 (모두 연속 배열이라 복사 없이 뷰가 된다)
        self._foodflat = self._foodp.reshape(-1)
        self._infflat = self._infp.reshape(-1)
        self._srcflat = self._srcp.reshape(-1)
        self._pflat = self._pp.reshape(-1)
        self._blockflat = self._blockp.reshape(-1)
        self._speedflat = self._speedp.reshape(-1)
        self._hasflat = self._hasfp.reshape(-1)
        self._nearflat = self._nearp.reshape(-1)
        self._layers = [[self._pp[c, k].reshape(-1) for k in range(3)] for c in range(C)]

        # 페로몬 갱신용 버퍼·계수
        self._hbuf = xp.zeros(self.plane, dtype=xp.float32)
        self._mbuf = xp.zeros(self.plane, dtype=bool)
        self._capf = xp.zeros(self.plane, dtype=xp.float32)   # 통과 가능 셀 = 상한, 그 외 0
        self._cap_val = None
        self._cap_dirty = True
        self.layer_active = [[False, False, False] for _ in range(C)]
        self._upd_count = 0

        # 먹이 감지 스텐실 (거리 오름차순)
        self.stencil_r = float(min(cfg.detect_radius, PAD))
        dx, dy = disc_offsets(self.stencil_r)
        self.disc_dx = xp.asarray(dx)
        self.disc_dy = xp.asarray(dy)
        self.disc_off = xp.asarray(dy * Wp + dx)
        self._disc_off_np = dy * Wp + dx
        self._food_dirty = True
        self.has_mud = False

        self.nests: list[tuple[float, float]] = []
        self.sources: list[dict] = []
        self.regen_queue: list[int] = []        # 새 먹이원이 생길 tick 들
        self.depleted_events: list[dict] = []   # 마지막 update_sources 에서 고갈된 먹이원
        self.terrain_version = 0

    # ------------------------------------------------------------------
    # 맵 불러오기
    # ------------------------------------------------------------------
    def load_raster(self, raster: dict, food_sources: list | None = None) -> None:
        """mapio.rasterize 결과(terrain, food, source_id, infinite)를 세계에 올린다."""
        self.terrain[...] = xp.asarray(raster["terrain"], dtype=xp.uint8)
        self.food[...] = xp.minimum(xp.asarray(raster["food"], dtype=xp.float32),
                                    self.cfg.food_cell_max)
        self.source_id[...] = xp.asarray(raster["source_id"], dtype=xp.int16)
        self.food_infinite[...] = xp.asarray(raster["infinite"], dtype=bool)
        self.sources = []
        for s in (food_sources or []):
            self.sources.append({
                "x": float(s["x"]), "y": float(s["y"]), "r": float(s.get("r", 5)),
                "amount": float(s.get("amount", 30)), "infinite": bool(s.get("infinite", False)),
                "alive": True, "found": False,
            })
        self.puddle[...] = False
        self._pp[...] = 0
        self.layer_active = [[False, False, False] for _ in range(self.C)]
        self.regen_queue = []
        self._terrain_changed()

    # ------------------------------------------------------------------
    # 파생 맵
    # ------------------------------------------------------------------
    def _terrain_changed(self) -> None:
        t = self.terrain
        blocked = (t == WALL) | (t == WATER)
        self._blockp[self._inner] = blocked
        self._speedp[self._inner] = xp.where(t == MUD, xp.float32(self.cfg.mud_speed), xp.float32(1.0))
        self.has_mud = bool((t == MUD).any())
        self.terrain_version += 1
        self._cap_dirty = True
        self._food_dirty = True

    def refresh(self) -> None:
        """terrain / food 를 직접 고친 뒤 파생 맵(막힘, 진흙, 먹이 색인, 상한 마스크)을 다시 만든다."""
        self._terrain_changed()

    def _rebuild_cap(self) -> None:
        cap = float(self.cfg.phero_cap)
        self._capf[...] = xp.where(self._blockflat, xp.float32(0.0), xp.float32(cap))
        self._cap_val = cap
        self._cap_dirty = False

    def ensure_food_index(self) -> None:
        """먹이 색인(has-food, 감지 반경 안 먹이 셀 수)이 낡았으면 통째로 다시 만든다."""
        if not self._food_dirty:
            return
        pmin = self.cfg.pickup_min
        has = (self._foodflat >= pmin) & ~self._blockflat
        self._hasflat[...] = has
        near = self._nearflat
        near[...] = 0
        M = self.plane
        h16 = has.astype(xp.int16)
        for o in self._disc_off_np.tolist():
            # near[i] = Σ has[i + o]  (스텐실이 대칭이라 부호는 무관하지만 정의대로 쓴다)
            if o == 0:
                near += h16
            elif o > 0:
                near[:M - o] += h16[o:]
            else:
                near[-o:] += h16[:M + o]
        self._food_dirty = False

    def presence_changed(self, cells) -> None:
        """먹이량이 바뀐 셀(패딩 평탄 인덱스, **중복 없음**)의 먹이 색인을 증분 갱신한다."""
        if self._food_dirty:
            return
        new = (self._foodflat.take(cells) >= self.cfg.pickup_min) & ~self._blockflat.take(cells)
        ch = new != self._hasflat.take(cells)
        if not bool(ch.any()):
            return
        cc = cells[ch]
        nv = new[ch]
        self._hasflat[cc] = nv
        delta = xp.where(nv, 1, -1).astype(xp.int16)
        k = int(self.disc_off.shape[0])
        idx = (cc[:, None] + self.disc_off[None, :]).reshape(-1)
        scatter_add(self._nearflat, idx, xp.repeat(delta, k))

    # ------------------------------------------------------------------
    # 좌표 도우미
    # ------------------------------------------------------------------
    def is_free(self, x, y) -> bool:
        xi, yi = int(math.floor(x)), int(math.floor(y))
        if not (0 <= xi < self.W and 0 <= yi < self.H):
            return False
        return not bool(self._blockp[yi + PAD, xi + PAD])

    def _brush(self, x, y, radius):
        """원형 붓이 덮는 영역: (y 슬라이스, x 슬라이스, 불리언 마스크) 또는 None."""
        r = max(0.0, float(radius))
        x0 = max(0, int(math.floor(x - r)))
        x1 = min(self.W, int(math.floor(x + r)) + 1)
        y0 = max(0, int(math.floor(y - r)))
        y1 = min(self.H, int(math.floor(y + r)) + 1)
        if x0 >= x1 or y0 >= y1:
            return None
        yy = xp.arange(y0, y1, dtype=xp.float32)[:, None]
        xx = xp.arange(x0, x1, dtype=xp.float32)[None, :]
        # 셀 인덱스 = 점 규약(mapio 와 같음). 반지름 1 미만이어도 가운데 한 칸은 칠한다.
        m = (xx - float(x)) ** 2 + (yy - float(y)) ** 2 <= max(r, 0.5) ** 2
        return slice(y0, y1), slice(x0, x1), m

    # ------------------------------------------------------------------
    # 그리기 API
    # ------------------------------------------------------------------
    def paint_terrain(self, x, y, radius, value) -> None:
        """원형 붓으로 지형을 칠한다. 벽/물을 칠하면 그 셀의 먹이·페로몬은 0."""
        b = self._brush(x, y, radius)
        if b is None:
            return
        ys, xs, m = b
        value = int(value)
        self.terrain[ys, xs][m] = value
        self.puddle[ys, xs][m] = False
        if value in (WALL, WATER):
            self.food[ys, xs][m] = 0
            self.food_infinite[ys, xs][m] = False
            self.source_id[ys, xs][m] = -1
            self.phero[:, :, ys, xs][:, :, m] = 0
        self._terrain_changed()

    def apply_mask_terrain(self, mask, value) -> None:
        """불리언 (H, W) 마스크 전체에 지형 값을 쓴다 (과제의 문/차단물, 좌우 대칭 복사 등)."""
        m = xp.asarray(mask, dtype=bool)
        value = int(value)
        self.terrain[m] = value
        self.puddle[m] = False
        if value in (WALL, WATER):
            self.food[m] = 0
            self.food_infinite[m] = False
            self.source_id[m] = -1
            self.phero[:, :, m] = 0
        self._terrain_changed()

    def paint_food(self, x, y, radius, amount) -> None:
        """통과 가능한 셀의 먹이를 amount 로 설정한다(셀당 상한 적용). 먹이원에는 속하지 않는다."""
        b = self._brush(x, y, radius)
        if b is None:
            return
        ys, xs, m = b
        m = m & ~self.blocked[ys, xs]
        amt = float(min(max(float(amount), 0.0), self.cfg.food_cell_max))
        self.food[ys, xs][m] = amt
        if amt <= 0:
            self.food_infinite[ys, xs][m] = False
        src = self.source_id[ys, xs]
        src[m & (src == CORPSE_SOURCE)] = -1         # 칠한 자리는 더 이상 시체 먹이가 아니다
        self._food_dirty = True

    def erase_pheromone(self, x, y, radius, colony=None) -> None:
        b = self._brush(x, y, radius)
        if b is None:
            return
        ys, xs, m = b
        if colony is None:
            self.phero[:, :, ys, xs][:, :, m] = 0
        else:
            self.phero[int(colony), :, ys, xs][:, m] = 0

    def mirror_left_to_right(self) -> None:
        """"좌우 대칭": 왼쪽 절반의 지형·먹이·물웅덩이를 오른쪽에 거울로 복사하고 먹이원 목록도 맞춘다.

        열 ``x`` (``x < W//2``)의 내용이 열 ``W-1-x`` 로 간다(폭이 홀수면 가운데 열은 그대로).
        먹이원: 중심이 오른쪽 절반에 있던 것은 없애고, 왼쪽 먹이원마다 거울 위치에 새 번호의 먹이원을
        만든다. 가운데 축 위의 먹이원은 하나로 남는다. 둥지는 호출하는 쪽이 옮긴다(연속 좌표 거울 W - x).
        """
        W = self.W
        half = W // 2
        if half <= 0:
            return
        for a in (self.terrain, self.food, self.food_infinite, self.puddle):
            a[:, W - half:] = a[:, :half][:, ::-1]
        axis = (W - 1) / 2.0
        old = self.sources
        new: list[dict] = []
        keep: dict[int, int] = {}       # 왼쪽·축 위 먹이원: 옛 번호 → 새 번호
        for i, s in enumerate(old):
            if float(s["x"]) <= axis + 1e-6:
                keep[i] = len(new)
                new.append(dict(s))
        mirror: dict[int, int] = {}     # 왼쪽 먹이원: 옛 번호 → 거울 먹이원의 새 번호
        for i, s in enumerate(old):
            if float(s["x"]) < axis - 1e-6 and s.get("alive", True):
                mirror[i] = len(new)
                new.append(dict(s, x=(W - 1) - float(s["x"]), found=False))
        n = len(old)
        lut_l = np.arange(-2, n, dtype=np.int16)        # 음수(-1 붓 먹이, -2 시체)는 그대로
        lut_r = lut_l.copy()
        for i in range(n):
            lut_l[i + 2] = keep.get(i, -1)
            lut_r[i + 2] = mirror.get(i, keep.get(i, -1))
        sid = to_numpy(self.source_id).astype(np.int32)
        sid = np.clip(sid, -2, n - 1)
        out = np.empty(sid.shape, dtype=np.int16)
        out[:, :W - half] = lut_l[sid[:, :W - half] + 2]
        out[:, W - half:] = lut_r[sid[:, :half][:, ::-1] + 2]
        self.source_id[...] = xp.asarray(out)
        self.sources = new
        self._terrain_changed()

    def add_food_source(self, x, y, r, amount, infinite: bool = False) -> int:
        """원(반지름 r) 안 통과 가능 셀에 먹이를 amount 씩 채우고 먹이원으로 등록한다. 번호를 돌려준다."""
        sid = -1
        for i, s in enumerate(self.sources):
            if not s["alive"]:
                sid = i
                break
        entry = {"x": float(x), "y": float(y), "r": float(r), "amount": float(amount),
                 "infinite": bool(infinite), "alive": True, "found": False}
        if sid < 0:
            if len(self.sources) >= 32000:           # int16 source_id 한계 보호
                return -1
            sid = len(self.sources)
            self.sources.append(entry)
        else:
            self.sources[sid] = entry
        b = self._brush(x, y, r)
        if b is not None:
            ys, xs, m = b
            m = m & ~self.blocked[ys, xs]
            amt = float(min(max(float(amount), 0.0), self.cfg.food_cell_max))
            f = self.food[ys, xs]
            f[m] = xp.maximum(f[m], xp.float32(amt))
            self.source_id[ys, xs][m] = sid
            self.food_infinite[ys, xs][m] = bool(infinite)
        self._food_dirty = True
        return sid

    # ------------------------------------------------------------------
    # 페로몬
    # ------------------------------------------------------------------
    def deposit(self, flat_idx, amounts) -> None:
        """페로몬 평탄 배열(_pflat)의 인덱스에 분비량을 누적한다 (층 활성 표시는 호출자가 한다)."""
        scatter_add(self._pflat, flat_idx, amounts)

    def update_pheromones(self, rain: bool = False) -> None:
        """증발 → 확산(3×3 평균, 분리형 3-탭) → 상한. 벽·물 셀은 0 으로 고정.

        P ← min(cap, k(1−d)·P + k·d/9·Σ3×3(P)),  k = 1 − 증발률(비가 오면 ×rain_evap_mult).
        전부 0 인 층은 건너뛴다(0 은 갱신해도 0 이라 결과가 같다).
        """
        cfg = self.cfg
        if self._cap_dirty or self._cap_val != float(cfg.phero_cap):
            self._rebuild_cap()
        mult = float(cfg.rain_evap_mult) if rain else 1.0
        d = float(cfg.diffusion)
        evs = (cfg.evap_food, cfg.evap_home, cfg.evap_alarm)
        Wp = self.Wp
        h = self._hbuf
        hm = h[1:-1]
        h_up = h[:-2 * Wp]
        h_mid = h[Wp:-Wp]
        h_dn = h[2 * Wp:]
        capf = self._capf
        self._upd_count += 1
        flush = (self._upd_count % PHERO_FLUSH_EVERY) == 0
        for c in range(self.C):
            act = self.layer_active[c]
            for k in range(3):
                if not act[k]:
                    continue
                keep = min(1.0, max(0.0, 1.0 - float(evs[k]) * mult))
                a = keep * (1.0 - d)
                b = keep * d / 9.0
                P = self._layers[c][k]
                xp.add(P[:-2], P[2:], out=hm)          # 가로 3-탭 (행 사이 테두리는 0)
                xp.add(hm, P[1:-1], out=hm)
                xp.multiply(h, b, out=h)
                xp.multiply(P, a, out=P)
                mid = P[Wp:-Wp]
                xp.add(mid, h_up, out=mid)             # 세로 3-탭
                xp.add(mid, h_mid, out=mid)
                xp.add(mid, h_dn, out=mid)
                xp.minimum(P, capf, out=P)             # 상한 + 벽·물·테두리 0
                if flush:
                    m = self._mbuf
                    xp.less(P, PHERO_EPS, out=m)
                    P[m] = 0
                    if float(P.max()) <= 0.0:
                        act[k] = False

    # ------------------------------------------------------------------
    # 먹이원 고갈·재생성
    # ------------------------------------------------------------------
    def _nest_clear(self, x, y, margin) -> bool:
        for nx, ny in self.nests:
            if (x - nx) ** 2 + (y - ny) ** 2 < margin * margin:
                return False
        return True

    def _random_source_pos(self, rng):
        """새 먹이원 위치: 통과 가능한 빈 땅, 둥지와 겹치지 않음, 둥지 거리 제한(cfg.regen_dist_*)."""
        cfg = self.cfg
        r = int(cfg.food_src_radius)
        W, H = self.W, self.H
        lo_x, hi_x = min(r + 1, W // 2), max(W - r - 1, W // 2 + 1)
        lo_y, hi_y = min(r + 1, H // 2), max(H - r - 1, H // 2 + 1)
        margin = cfg.nest_radius + r + 4.0
        terrain = self.terrain
        for _ in range(64):
            x = rng.rand_int(lo_x, hi_x)
            y = rng.rand_int(lo_y, hi_y)
            if int(terrain[y, x]) != EMPTY:
                continue
            if not self._nest_clear(x, y, margin):
                continue
            if self.nests:
                dmin = min(math.hypot(x - nx, y - ny) for nx, ny in self.nests)
                if dmin < cfg.regen_dist_min or dmin > cfg.regen_dist_max:
                    continue
            return x, y
        return None

    def update_sources(self, tick: int, rng, regen_mult: float = 1.0) -> list:
        """먹이원 고갈 감지와 재생성. 이번에 새로 생긴 먹이원 dict 목록을 돌려준다.

        고갈된 먹이원은 `self.depleted_events` 에 담긴다(로그용).
        """
        cfg = self.cfg
        self.depleted_events = []
        new_sources = []
        if tick % SOURCE_CHECK_EVERY == 0 and self.sources:
            finite = [i for i, s in enumerate(self.sources) if s["alive"] and not s["infinite"]]
            if finite:
                cells = xp.flatnonzero(self._srcflat >= 0)       # 먹이원에 속한 셀만 모아서 합산
                rem = to_numpy(bincount(self._srcflat.take(cells).astype(xp.intp),
                                        weights=self._foodflat.take(cells),
                                        minlength=len(self.sources)))
                dead = [i for i in finite if float(rem[i]) < 0.5]
                for i in dead:
                    s = self.sources[i]
                    cells = self._srcp == i
                    self._foodp[cells] = 0
                    self._infp[cells] = False
                    self._srcp[cells] = -1
                    s["alive"] = False
                    self.depleted_events.append({"id": i, "x": s["x"], "y": s["y"]})
                    if cfg.food_regen:
                        self.regen_queue.append(int(tick + cfg.regen_delay))
                if dead:
                    self._food_dirty = True
        if self.regen_queue and min(self.regen_queue) <= tick:
            if not cfg.food_regen:
                self.regen_queue = []
            else:
                keep = []
                amount = min(cfg.food_cell_max, cfg.food_src_amount * float(regen_mult))
                for t in self.regen_queue:
                    if t > tick:
                        keep.append(t)
                        continue
                    pos = self._random_source_pos(rng)
                    if pos is None:
                        keep.append(int(tick + SOURCE_CHECK_EVERY))      # 자리가 없으면 잠시 뒤 다시
                        continue
                    sid = self.add_food_source(pos[0], pos[1], cfg.food_src_radius, amount)
                    if sid < 0:
                        continue
                    new_sources.append(dict(self.sources[sid], id=sid))
                self.regen_queue = keep
        return new_sources

    # ------------------------------------------------------------------
    # 상태 저장/복원
    # ------------------------------------------------------------------
    def get_state(self) -> tuple[dict, dict]:
        """(meta, arrays). arrays 값은 복사본."""
        meta = {
            "W": self.W, "H": self.H, "C": self.C,
            "nests": [[float(x), float(y)] for x, y in self.nests],
            "sources": [dict(s) for s in self.sources],
            "regen_queue": [int(t) for t in self.regen_queue],
            "terrain_version": int(self.terrain_version),
            "layer_active": [[bool(v) for v in row] for row in self.layer_active],
            "upd_count": int(self._upd_count),
        }
        arrays = {
            "terrain": self.terrain.copy(),
            "food": self._foodp.copy(),
            "food_infinite": self._infp.copy(),
            "source_id": self._srcp.copy(),
            "phero": self._pp.copy(),
            "puddle": self.puddle.copy(),
        }
        return meta, arrays

    def set_state(self, meta: dict, arrays: dict) -> None:
        self.terrain[...] = xp.asarray(arrays["terrain"])
        self._foodp[...] = xp.asarray(arrays["food"])
        self._infp[...] = xp.asarray(arrays["food_infinite"])
        self._srcp[...] = xp.asarray(arrays["source_id"])
        self._pp[...] = xp.asarray(arrays["phero"])
        self.puddle[...] = xp.asarray(arrays["puddle"])
        self.nests = [(float(x), float(y)) for x, y in meta["nests"]]
        self.sources = [dict(s) for s in meta["sources"]]
        self.regen_queue = [int(t) for t in meta["regen_queue"]]
        self._terrain_changed()
        self.terrain_version = int(meta["terrain_version"])
        self.layer_active = [[bool(v) for v in row] for row in meta["layer_active"]]
        self._upd_count = int(meta["upd_count"])
        self.depleted_events = []
