"""개미 배열(SoA)과 매 tick 행동: 센서 → 조향 → 이동 → 상호작용 → 분비 → 대사 (명세 4장, 계약서 4.2·6장).

개미별 Python 루프는 없다. 모든 처리는 `[:n_hi]` 구간의 배열 연산과 마스크/인덱스로 한다.
죽은 슬롯은 `alive=False` 이고 `speed`, `cost`, `depd0` 를 0 으로 만들어 움직이지도, 분비하지도,
에너지를 쓰지도 않게 한다(다음 탄생 때 슬롯을 재사용하면서 모두 덮어쓴다).
"""
from __future__ import annotations

import math

from . import genetics
from .backend import bincount, scatter_add, to_numpy, xp
from .config import (
    ALARM, ALERT, DEATH_AGE, DEATH_NONE, DEATH_STARVE, FIGHT, FOOD, HOME, HUNGRY, N_GENES, RETURN,
    SCOUT, SCOUT_DISCOVERY_DEPOSIT_MULT, SEARCH, SOLDIER,
)
from .world import CORPSE_SOURCE, PAD

PI = math.pi
TWO_PI = 2.0 * math.pi

# (이름, dtype, 꼬리 모양) — 전부 스냅샷에 저장한다
_FIELDS = [
    ("pos", "float32", (2,)), ("heading", "float32", ()), ("state", "int8", ()),
    ("prev_state", "int8", ()), ("colony", "int8", ()), ("caste", "int8", ()),
    ("genes", "float32", (N_GENES,)), ("energy", "float32", ()), ("hp", "float32", ()),
    ("age", "int32", ()), ("lifespan", "int32", ()), ("carrying", "float32", ()),
    ("contribution", "float32", ()), ("alive", "bool", ()),
    ("last_source_t", "int32", ()), ("trip_start_t", "int32", ()), ("search_start_t", "int32", ()),
    ("threat_t", "int32", ()), ("no_fight_until", "int32", ()),
    ("discovered", "bool", ()), ("raider", "bool", ()), ("uid", "int64", ()),
    ("death_cause", "int8", ()), ("death_t", "int32", ()),
    # 파생값 (탄생 때 유전자·계급으로 계산)
    ("speed", "float32", ()), ("max_hp", "float32", ()), ("attack", "float32", ()),
    ("cost", "float32", ()), ("sens_range", "float32", ()), ("sens_angle", "float32", ()),
    ("p_rand", "float32", ()), ("deposit", "float32", ()), ("sensitivity", "float32", ()),
    ("aggression", "float32", ()), ("prod_cost", "float32", ()),
    # 내부용 파생값
    ("sens_lc", "float32", ()),      # L·cos θ
    ("sens_ls", "float32", ()),      # L·sin θ
    ("sens_gain", "float32", ()),    # 민감도 × turn_gain
    ("turn_cap", "float32", ()),     # min(최대 회전, θ)
    ("rand_scale", "float32", ()),   # 2·무작위 회전 각 / p_rand
    ("depd0", "float32", ()),        # D0 × 분비량 유전자
    ("dep_mult", "float32", ()),     # 정찰이 "첫 발견" 뒤 귀환 중이면 2, 아니면 1
    ("nestx", "float32", ()), ("nesty", "float32", ()),
    ("lay_base", "int64", ()),       # colony × 3 × plane (페로몬 평탄 배열에서 자기 군집 시작 위치)
    ("pcell", "int64", ()),          # 현재 셀의 패딩 평탄 인덱스
    ("is_soldier", "bool", ()),
]
FIELD_NAMES = tuple(f[0] for f in _FIELDS)


class Ants:
    def __init__(self, cfg, world):
        self.cfg = cfg
        self.capacity = N = int(cfg.max_ants)
        for name, dt, tail in _FIELDS:
            setattr(self, name, xp.zeros((N,) + tail, dtype=dt))
        self.dep_mult[...] = 1.0
        self.n_hi = 0           # 지금까지 쓴 최고 슬롯 + 1
        self.count = 0          # 살아 있는 개미 수
        self.next_uid = 0
        self.alert_possible = False     # 경계·전투 상태 개미가 있을 수 있음
        # 이번 tick 위협 정보 (combat.sense_threats 가 채움; 저장하지 않음)
        self.thr_idx = None
        self._tk = xp.zeros(N, dtype=xp.int8)        # 0 없음, 1 적 개미, 2 포식자, 3 적 여왕(둥지)
        self._tang = xp.zeros(N, dtype=xp.float32)   # 위협/표적 방향
        self._tdist = xp.zeros(N, dtype=xp.float32)  # 거리
        self._tslot = xp.zeros(N, dtype=xp.intp)     # 적 슬롯 / 포식자 번호 / 군집 번호
        self._dmg = xp.zeros(N, dtype=xp.float32)    # 이번 tick 받은 피해 누적
        self._last_att = xp.zeros(N, dtype=xp.intp)  # 마지막으로 때린 개미 슬롯
        self._bind_luts(world)

    def _bind_luts(self, world) -> None:
        plane = world.plane
        # 상태별: 따라가는 페로몬 층 오프셋 / 분비 층 오프셋 / 분비 여부 / 귀환 중인가
        self.FOLLOW_OFF = xp.asarray([FOOD, HOME, HOME, ALARM, ALARM], dtype=xp.intp) * plane
        self.DEP_OFF = xp.asarray([HOME, FOOD, HOME, ALARM, ALARM], dtype=xp.intp) * plane
        self.DEP_KIND = xp.asarray([HOME, FOOD, HOME, ALARM, ALARM], dtype=xp.intp)
        self.DEP_ON = xp.asarray([1.0, 1.0, 0.0, 0.0, 0.0], dtype=xp.float32)
        self.IS_HOMING = xp.asarray([False, True, True, False, False])

    # ------------------------------------------------------------------
    def derive(self, slots, cfg) -> None:
        """슬롯들의 파생값을 유전자·계급에서 다시 계산한다 (탄생 때, 설정이 바뀌었을 때)."""
        st = genetics.derive_stats(self.genes[slots], self.caste[slots], cfg)
        for k in ("speed", "max_hp", "attack", "cost", "sens_range", "sens_angle", "p_rand",
                  "deposit", "sensitivity", "aggression", "prod_cost"):
            getattr(self, k)[slots] = st[k]
        L = st["sens_range"]
        th = st["sens_angle"]
        self.sens_lc[slots] = L * xp.cos(th)
        self.sens_ls[slots] = L * xp.sin(th)
        self.sens_gain[slots] = st["sensitivity"] * float(cfg.turn_gain)
        self.turn_cap[slots] = xp.minimum(th, xp.float32(math.radians(cfg.max_turn_deg)))
        self.rand_scale[slots] = (2.0 * math.radians(cfg.rand_turn_deg)) / xp.maximum(st["p_rand"], 1e-6)
        self.depd0[slots] = float(cfg.deposit_d0) * st["deposit"]
        self.is_soldier[slots] = self.caste[slots] == SOLDIER

    def rederive_all(self, cfg) -> None:
        """설정(turn_gain, D0, 소모 계수 …)이 바뀐 뒤 모든 개미의 파생값을 다시 계산한다."""
        n = self.n_hi
        if n == 0:
            return
        sl = slice(0, n)
        self.derive(sl, cfg)
        dead = ~self.alive[:n]
        self.speed[:n][dead] = 0
        self.cost[:n][dead] = 0
        self.depd0[:n][dead] = 0

    def spawn(self, sim, colony: int, caste, genes, x, y, heading, age, lifespan, raider=None):
        """개미 m 마리를 가장 낮은 빈 슬롯부터 채운다. 실제로 쓴 슬롯 배열을 돌려준다(용량 초과분은 버림)."""
        m = int(genes.shape[0])
        n = self.n_hi
        if m == 0:
            return xp.zeros(0, dtype=xp.intp)
        free = xp.flatnonzero(~self.alive[:n])
        k = min(m, int(free.size))
        slots = free[:k]
        if k < m:
            extra = min(m - k, self.capacity - n)
            if extra > 0:
                slots = xp.concatenate([slots, xp.arange(n, n + extra, dtype=xp.intp)])
                self.n_hi = n + extra
        m2 = int(slots.size)
        if m2 == 0:
            return slots
        cfg = sim.cfg
        world = sim.world
        tick = sim.tick
        f32 = xp.float32

        def arr(v, dt):
            a = xp.asarray(v, dtype=dt)
            return a[:m2] if a.ndim > 0 and a.shape[0] != m2 else a

        gx = xp.clip(arr(x, f32), 0.0, world.W - 0.01)
        gy = xp.clip(arr(y, f32), 0.0, world.H - 0.01)
        self.pos[slots, 0] = gx
        self.pos[slots, 1] = gy
        self.heading[slots] = arr(heading, f32)
        self.state[slots] = SEARCH
        self.prev_state[slots] = SEARCH
        self.colony[slots] = colony
        self.caste[slots] = arr(caste, xp.int8)
        self.genes[slots] = xp.asarray(genes, dtype=f32)[:m2]
        self.energy[slots] = float(cfg.energy_max)
        self.age[slots] = arr(age, xp.int32)
        self.lifespan[slots] = arr(lifespan, xp.int32)
        self.carrying[slots] = 0
        self.contribution[slots] = 0
        self.alive[slots] = True
        self.last_source_t[slots] = tick
        self.trip_start_t[slots] = tick
        self.search_start_t[slots] = tick
        self.threat_t[slots] = -1000000
        self.no_fight_until[slots] = 0
        self.discovered[slots] = False
        self.raider[slots] = False if raider is None else arr(raider, bool)
        self.uid[slots] = xp.arange(self.next_uid, self.next_uid + m2, dtype=xp.int64)
        self.next_uid += m2
        self.death_cause[slots] = DEATH_NONE
        self.death_t[slots] = 0
        self.dep_mult[slots] = 1.0
        nx, ny = world.nests[colony]
        self.nestx[slots] = nx
        self.nesty[slots] = ny
        self.lay_base[slots] = colony * 3 * world.plane
        self.pcell[slots] = (gy.astype(xp.intp) + PAD) * world.Wp + (gx.astype(xp.intp) + PAD)
        self.derive(slots, cfg)
        self.hp[slots] = self.max_hp[slots]
        self.count += m2
        world.layer_active[colony][HOME] = True
        return slots

    def compact_hi(self) -> None:
        """n_hi 를 마지막 살아 있는 슬롯 + 1 로 줄인다."""
        n = self.n_hi
        if n == 0:
            return
        nz = xp.flatnonzero(self.alive[:n])
        self.n_hi = int(nz[-1]) + 1 if int(nz.size) else 0

    # ------------------------------------------------------------------
    def get_state(self) -> tuple[dict, dict]:
        n = self.n_hi
        meta = {"n_hi": int(n), "count": int(self.count), "next_uid": int(self.next_uid),
                "alert_possible": bool(self.alert_possible)}
        arrays = {name: getattr(self, name)[:n].copy() for name in FIELD_NAMES}
        return meta, arrays

    def set_state(self, meta: dict, arrays: dict) -> None:
        n = int(meta["n_hi"])
        self.alive[...] = False
        for name in FIELD_NAMES:
            getattr(self, name)[:n] = xp.asarray(arrays[name])
        self.n_hi = n
        self.count = int(meta["count"])
        self.next_uid = int(meta["next_uid"])
        self.alert_possible = bool(meta["alert_possible"])
        self.thr_idx = None


# ======================================================================
# 4. 센서 → 조향 → 무작위 회전 → 직진 예외 → 이동 → 충돌
# ======================================================================
def move(sim) -> None:
    A = sim.ants
    n = A.n_hi
    sim._near_food_idx = None
    sim._nest_cand = None
    if n == 0:
        return
    world = sim.world
    cfg = sim.cfg
    rng = sim.rng
    tick = sim.tick
    world.ensure_food_index()
    Wp = world.Wp
    W, H = world.W, world.H
    intp = xp.intp

    x = A.pos[:n, 0]
    y = A.pos[:n, 1]
    h = A.heading[:n]
    st = A.state[:n]
    pc = A.pcell[:n]
    alive = A.alive[:n]

    ch = xp.cos(h)
    sh = xp.sin(h)

    # --- 센서: 왼쪽(h−θ)·가운데·오른쪽(h+θ), 거리 L -------------------------
    lc = A.sens_lc[:n]
    ls = A.sens_ls[:n]
    a = ch * lc
    b = sh * ls
    c = sh * lc
    d = ch * ls
    sx = xp.empty((3, n), dtype=xp.float32)
    sy = xp.empty((3, n), dtype=xp.float32)
    xa = x + a
    yc = y + c
    xp.add(xa, b, out=sx[0])
    xp.subtract(yc, d, out=sy[0])
    L = A.sens_range[:n]
    xp.add(x, ch * L, out=sx[1])
    xp.add(y, sh * L, out=sy[1])
    xp.subtract(xa, b, out=sx[2])
    xp.add(yc, d, out=sy[2])
    sx += PAD
    sy += PAD
    xi = sx.astype(intp)
    yi = sy.astype(intp)
    xp.clip(xi, PAD - 1, PAD + W, out=xi)       # 맵 밖 → 테두리(막힘)
    xp.clip(yi, PAD - 1, PAD + H, out=yi)
    yi *= Wp
    yi += xi                                    # 센서 지점의 패딩 평탄 셀 인덱스 (3, n)
    cidx = yi
    base = A.FOLLOW_OFF.take(st)
    if not sim._single:
        base = base + A.lay_base[:n]
    pflat = world._pflat
    cb = cidx + base
    v = pflat.take(cb)
    blur = int(cfg.sensor_blur)
    if blur:
        # 센서가 한 셀이 아니라 주변 셀 평균을 읽는다 (1 = 십자 5칸, 2 = 3×3)
        offs = (1, -1, Wp, -Wp) if blur == 1 else (1, -1, Wp, -Wp, Wp + 1, Wp - 1, 1 - Wp, -1 - Wp)
        for o in offs:
            v += pflat.take(cb + o)
        v *= xp.float32(1.0 / (len(offs) + 1))
    blockflat = world._blockflat
    blk = blockflat.take(cidx)

    # --- 특수 센서: 경계 중인 겁쟁이(ALARM 내리막), 병정(순찰·ALARM 우선·습격) ----
    if A.alert_possible:
        cow = xp.flatnonzero((st == ALERT) & (A.no_fight_until[:n] > tick))
        if int(cow.size):
            v[:, cow] = -v[:, cow]
    if sim._n_soldiers > 0:
        _soldier_sensors(sim, v, cidx, st, n)
    cast = None
    if cfg.cast_ticks > 0:
        # 먹이를 집은 직후인데 HOME 을 전혀 못 느끼는 귀환 개미 → 주변을 맴돌며 길을 찾는다
        vmax = xp.maximum(v[0], v[1])
        xp.maximum(vmax, v[2], out=vmax)
        cast = (st == RETURN) & (vmax < cfg.cast_min) & ((tick - A.last_source_t[:n]) < cfg.cast_ticks)
    xp.subtract(v, blk, out=v)                  # 벽·물·맵 밖 지점은 −1

    # --- 조향 -----------------------------------------------------------------
    vc = v[1]
    dl = v[0] - vc
    dr = v[2] - vc
    best = xp.maximum(dl, dr)
    diff = dr - dl
    gain = A.sens_gain[:n]
    tcap = A.turn_cap[:n]
    if cfg.tie_steer:
        # 가장 큰 값이 가운데와 한쪽에서 같으면(포화 고원의 가장자리, 벽 옆) 그 둘 사이로 돈다.
        tie = best == 0.0
        mag_tie = xp.abs(diff)
        mag_tie *= gain
        xp.minimum(mag_tie, tcap * 0.5, out=mag_tie)
    best *= gain
    xp.clip(best, 0.0, tcap, out=best)                   # 회전 크기 = min(최대 회전, θ, 민감도×차이×gain)
    if cfg.tie_steer:
        best = xp.where(tie, mag_tie, best)
    u = rng.random(n)
    u2 = rng.random(n)
    u2 -= 0.5
    u2 *= 1e-6                                           # 좌우가 같으면 무작위로 한쪽
    diff += u2
    turn = xp.copysign(best, diff)
    # --- 무작위 회전: 확률 p_rand 로 그 tick 은 페로몬 대신 ±rand_turn_deg 균등 회전 ----
    rnd = u * A.rand_scale[:n]
    rnd -= math.radians(cfg.rand_turn_deg)
    if cfg.rand_turn_add:
        turn = xp.where(u < A.p_rand[:n], turn + rnd, turn)
    else:
        turn = xp.where(u < A.p_rand[:n], rnd, turn)
    if cast is not None:
        ci = xp.flatnonzero(cast)
        if int(ci.size):
            turn[ci] = (u[ci] - 0.5) * (2.0 * math.radians(cfg.cast_turn_deg))
    hn = h + turn

    # --- 직진 예외: 둥지 (귀환·배고픔) ---------------------------------------------
    dxn = A.nestx[:n] - x
    dyn = A.nesty[:n] - y
    d2n = dxn * dxn + dyn * dyn
    reach = cfg.nest_radius + cfg.detect_radius
    near_nest = d2n <= reach * reach
    idx_h = xp.flatnonzero(near_nest & A.IS_HOMING.take(st) & alive)
    if int(idx_h.size):
        hx = dxn[idx_h]
        hy = dyn[idx_h]
        # 사이에 벽이 있는지 1/3, 2/3 지점을 가볍게 검사
        px = x[idx_h]
        py = y[idx_h]
        ok = ~(_blocked_at(world, px + hx * (1 / 3), py + hy * (1 / 3))
               | _blocked_at(world, px + hx * (2 / 3), py + hy * (2 / 3)))
        tgt = idx_h[ok]
        hn[tgt] = xp.arctan2(hy[ok], hx[ok])
    # 둥지 도착 후보 (이동 뒤 interact 에서 정확히 판정)
    arrive = cfg.nest_radius + 3.0
    sim._nest_cand = xp.flatnonzero((d2n <= arrive * arrive) & alive)

    # --- 직진 예외: 먹이 (탐색 중인 일개미·정찰) -----------------------------------
    cand = (world._nearflat.take(pc) > 0) & (st == SEARCH) & alive
    if sim._n_soldiers > 0:
        cand &= ~A.is_soldier[:n]
    idx_f = xp.flatnonzero(cand)
    if int(idx_f.size):
        sim._near_food_idx = idx_f
        pcf = pc[idx_f]
        has = world._hasflat.take(pcf[:, None] + world.disc_off[None, :])
        j = has.argmax(axis=1)                           # 거리 오름차순 → 첫 True 가 가장 가까운 먹이 셀
        found = has.any(axis=1) & (j > 0)                # j == 0 은 이미 먹이 셀 위
        if bool(found.any()):
            fi = idx_f[found]
            jf = j[found]
            pcs = pcf[found]
            cyp = pcs // Wp
            cxp = pcs - cyp * Wp
            tx = (cxp + world.disc_dx.take(jf) - PAD).astype(xp.float32) + 0.5
            ty = (cyp + world.disc_dy.take(jf) - PAD).astype(xp.float32) + 0.5
            px = x[fi]
            py = y[fi]
            fx = tx - px
            fy = ty - py
            ok = ~_blocked_at(world, px + fx * 0.5, py + fy * 0.5)
            hn[fi[ok]] = xp.arctan2(fy[ok], fx[ok])

    step = A.speed[:n]
    if world.has_mud:
        step = step * world._speedflat.take(pc)

    # --- 위협에 따른 이동: 다가가기 / 도망 / 전투 중 표적에 붙기 ---------------------
    ti = A.thr_idx
    if ti is not None and int(ti.size):
        s_t = st[ti]
        fight = s_t == FIGHT
        coward = (s_t == ALERT) & (A.no_fight_until[ti] > tick)
        ang = A._tang[ti]
        hn[ti] = xp.where(coward, ang + PI, ang)
        # 표적에 붙을 때는 지나치지 않게 걸음을 줄인다
        stop = sim._stop_dist.take(A._tk[ti].astype(intp))
        lim = xp.maximum(A._tdist[ti] - stop, 0.0)
        step = xp.array(step)                            # 뷰일 수 있으므로 복사한 뒤 고친다
        step[ti] = xp.where(coward, step[ti], xp.minimum(step[ti], lim))

    # --- 이동과 충돌 ------------------------------------------------------------
    c2 = xp.cos(hn)
    s2 = xp.sin(hn)
    dx = c2 * step
    dy = s2 * step
    nx = x + dx
    ny = y + dy
    nxi = (nx + PAD).astype(intp)
    nyi = (ny + PAD).astype(intp)
    npc = nyi * Wp + nxi
    hit = blockflat.take(npc)
    # 한 걸음이 1칸을 넘을 수 있으므로 중간 지점도 검사 (벽 뚫기 방지)
    mxi = (nx - 0.5 * dx + PAD).astype(intp)
    myi = (ny - 0.5 * dy + PAD).astype(intp)
    hit |= blockflat.take(myi * Wp + mxi)
    idx_hit = xp.flatnonzero(hit)
    if int(idx_hit.size):
        # 이미 막힌 셀 위에 있는 개미(그 위에 벽을 그렸거나 물웅덩이가 생김)는 맵 안에서 이동 허용
        hx_i = nxi[idx_hit]
        hy_i = nyi[idx_hit]
        inside = (hx_i >= PAD) & (hx_i < PAD + W) & (hy_i >= PAD) & (hy_i < PAD + H)
        allow = blockflat.take(pc[idx_hit]) & inside
        rev = idx_hit[~allow]
        k = int(rev.size)
        if k:
            nx[rev] = x[rev]
            ny[rev] = y[rev]
            npc[rev] = pc[rev]
            r = rng.random(k) * 2.0 - 1.0                # 부호 = 방향, 크기 = 90~180°
            hn[rev] += xp.copysign(0.5 * PI + xp.abs(r) * (0.5 * PI), r)
    A.pos[:n, 0] = nx
    A.pos[:n, 1] = ny
    A.pcell[:n] = npc
    # 각도는 매 tick [−π, π) 로 감는다
    turns = xp.floor((hn + PI) * (1.0 / TWO_PI))
    turns *= TWO_PI
    hn -= turns
    A.heading[:n] = hn


def _blocked_at(world, px, py):
    """실수 좌표(배열)가 막힌 셀(또는 맵 밖)인가."""
    xi = (px + PAD).astype(xp.intp)
    yi = (py + PAD).astype(xp.intp)
    xp.clip(xi, PAD - 1, PAD + world.W, out=xi)
    xp.clip(yi, PAD - 1, PAD + world.H, out=yi)
    return world._blockflat.take(yi * world.Wp + xi)


def _soldier_sensors(sim, v, cidx, st, n) -> None:
    """병정의 센서 값 조정 (탐색=순찰 상태만).

    - 자기 군집 FOOD 길은 약하게(×0.5) 따라간다.
    - 센서 중 하나라도 ALARM 이 기준 이상이면 ALARM 을 우선 따라간다.
    - 습격 병정(raider)은 적 군집 페로몬(HOME + 0.5·FOOD)이 감지되면 그것을 따라 적 둥지 쪽으로 간다.
    - 경비 반경을 벗어난 (습격이 아닌) 병정은 둥지 쪽 센서에 가산점을 줘 둥지 쪽으로 돈다.
    """
    A = sim.ants
    world = sim.world
    cfg = sim.cfg
    sold = xp.flatnonzero(A.is_soldier[:n] & (st == SEARCH) & A.alive[:n])
    if not int(sold.size):
        return
    plane = world.plane
    pflat = world._pflat
    cs = cidx[:, sold]
    vs = v[:, sold] * 0.5
    lay = A.lay_base[sold]
    al = pflat.take(cs + (lay + ALARM * plane))
    use_al = al.max(axis=0) >= cfg.alarm_follow_min
    vs = xp.where(use_al[None, :], al, vs)
    C = len(sim.colonies)
    raid = A.raider[sold]
    if C >= 2 and bool(raid.any()):
        ri = xp.flatnonzero(raid & ~use_al)
        if int(ri.size):
            enemy = (A.colony[sold[ri]].astype(xp.intp) + 1) % C
            eb = enemy * (3 * plane)
            cr = cs[:, ri]
            ev = pflat.take(cr + (eb + HOME * plane)) + 0.5 * pflat.take(cr + (eb + FOOD * plane))
            use_e = ev.max(axis=0) >= cfg.raid_follow_min
            vs[:, ri] = xp.where(use_e[None, :], ev, vs[:, ri])
            if cfg.raid_out_bias > 0:
                # 적 페로몬을 아직 못 찾은 습격 병정은 자기 둥지에서 멀어지는 쪽으로 나간다(적 영역을 찾아서)
                no = xp.flatnonzero(~use_e)
                if int(no.size):
                    rj = ri[no]
                    sj = sold[rj]
                    dxo = A.pos[sj, 0] - A.nestx[sj]
                    dyo = A.pos[sj, 1] - A.nesty[sj]
                    rel = xp.arctan2(dyo, dxo) - A.heading[sj]
                    rel = xp.remainder(rel + PI, TWO_PI) - PI
                    th = A.sens_angle[sj] * 0.5
                    bonus = xp.zeros((3, int(no.size)), dtype=xp.float32)
                    bonus[0] = rel < -th
                    bonus[1] = xp.abs(rel) <= th
                    bonus[2] = rel > th
                    vs[:, rj] = vs[:, rj] + bonus * xp.float32(cfg.raid_out_bias)
    # 경비 반경 밖: 둥지 방향과 가장 가까운 센서에 큰 값을 더한다
    x = A.pos[sold, 0]
    y = A.pos[sold, 1]
    dxn = A.nestx[sold] - x
    dyn = A.nesty[sold] - y
    d2 = dxn * dxn + dyn * dyn
    guard = sim._guard_r2.take(A.colony[sold].astype(xp.intp))
    out = (d2 > guard) & ~raid
    if bool(out.any()):
        oi = xp.flatnonzero(out)
        rel = xp.arctan2(dyn[oi], dxn[oi]) - A.heading[sold[oi]]
        rel = xp.remainder(rel + PI, TWO_PI) - PI           # 둥지 방향 − 진행 방향 ∈ [−π, π)
        th = A.sens_angle[sold[oi]] * 0.5
        bonus = xp.zeros((3, int(oi.size)), dtype=xp.float32)
        bonus[0] = rel < -th
        bonus[1] = xp.abs(rel) <= th
        bonus[2] = rel > th
        vs[:, oi] = bonus * 100.0
    v[:, sold] = vs


# ======================================================================
# 5. 상호작용: 먹이 집기, 둥지 도착(전달·충전), 배고픔·길 잃음
# ======================================================================
def interact(sim) -> None:
    A = sim.ants
    n = A.n_hi
    world = sim.world
    cfg = sim.cfg
    tick = sim.tick
    empty = sim._empty_idx
    sim.pickups_idx = empty
    sim.pickups_src = sim._empty_i16
    sim.deliveries_idx = empty
    sim.deliveries_trip = sim._empty_i32
    if n == 0:
        return

    # --- 먹이 집기 -----------------------------------------------------------------
    idx_f = sim._near_food_idx
    if idx_f is not None:
        pcs = A.pcell[idx_f]
        ok = world._hasflat.take(pcs) & (A.carrying[idx_f] <= 0)
        if bool(ok.any()):
            pick = idx_f[ok]
            cells = pcs[ok]
            uniq, inv, cnt = xp.unique(cells, return_inverse=True, return_counts=True)
            avail = world._foodflat.take(uniq)
            inf = world._infflat.take(uniq)
            cntf = cnt.astype(xp.float32)
            # 같은 셀의 동시 수요로 나눠 초과 인출을 막는다 (무한 먹이원은 줄지 않음)
            share = xp.where(inf, xp.minimum(avail, 1.0), xp.minimum(avail / cntf, 1.0))
            left = xp.where(inf, avail, xp.maximum(avail - share * cntf, 0.0))
            world._foodflat[uniq] = left
            got = share[inv.reshape(-1)]
            A.carrying[pick] = got
            A.state[pick] = RETURN
            A.heading[pick] += PI
            A.last_source_t[pick] = tick
            # 새 먹이원 첫 발견: 그 셀의 자기 군집 FOOD 페로몬이 기준 미만 (먹이원 밖 시체 먹이는 발견이 아니다)
            ph = world._pflat.take(A.lay_base[pick] + cells)
            src = world._srcflat.take(cells)
            corpse = src == CORPSE_SOURCE
            disc = (ph < cfg.discovery_threshold) & ~corpse
            A.discovered[pick] = disc
            A.contribution[pick] += disc * xp.float32(cfg.contrib_discovery)
            # 귀환 때 FOOD 분비 배수: 정찰의 첫 발견 ×2, 시체 먹이 × corpse_trail (흩어진 시체로 가는
            # 헛길이 먹이원 길을 덮어 군집이 굶는 순환을 막는다 — 튜닝 기록)
            mult = xp.where(disc & (A.caste[pick] == SCOUT), xp.float32(SCOUT_DISCOVERY_DEPOSIT_MULT),
                            xp.float32(1.0))
            A.dep_mult[pick] = xp.where(corpse, xp.float32(cfg.corpse_trail), mult)
            world.presence_changed(uniq)
            sim.pickups_idx = pick
            sim.pickups_src = src               # 집은 셀의 source_id (도전 과제가 운반 출처를 가린다)
            sim._on_pickups(pick, cells, disc, got)

    # --- 둥지 도착 -----------------------------------------------------------------
    cand = sim._nest_cand
    if cand is not None and int(cand.size):
        dx = A.pos[cand, 0] - A.nestx[cand]
        dy = A.pos[cand, 1] - A.nesty[cand]
        inn = cand[(dx * dx + dy * dy) <= cfg.nest_radius * cfg.nest_radius]
        if int(inn.size):
            _nest_arrival(sim, inn)

    # --- 배고픔·길 잃음 (4 tick 마다 검사) ------------------------------------------
    if tick % 4 == 0:
        st = A.state[:n]
        low = A.energy[:n] < cfg.hungry_frac * cfg.energy_max
        if sim._single:
            if sim.colonies[0].storage <= 0:
                low = None
        else:
            low &= sim._storage_ok().take(A.colony[:n].astype(xp.intp))
        lost = (tick - A.search_start_t[:n]) > cfg.lost_ticks
        lost &= st == SEARCH
        if sim._n_soldiers > 0:
            lost &= ~A.is_soldier[:n]
        if low is not None:
            low &= st <= RETURN
            lost |= low
        lost &= A.alive[:n]
        idx = xp.flatnonzero(lost)
        if int(idx.size):
            A.state[idx] = HUNGRY
            A.heading[idx] += PI                 # 돌아서서 자기가 뿌린 HOME 흔적을 되짚는다


def _nest_arrival(sim, inn) -> None:
    """둥지 원 안에 있는 개미: 전달 → 상태 전이 → 충전·회복 → 출발 시각 갱신."""
    A = sim.ants
    cfg = sim.cfg
    tick = sim.tick
    C = len(sim.colonies)
    col = A.colony[inn].astype(xp.intp)
    car = A.carrying[inn]
    s = A.state[inn]
    has = car > 0
    if bool(has.any()):
        deliv = inn[has]
        amt = car[has]
        per = to_numpy(bincount(col[has], weights=amt, minlength=C))
        for ci in range(C):
            a = float(per[ci])
            if a > 0:
                colony = sim.colonies[ci]
                colony.storage += a
                colony.delivered_total += a
                colony.income_acc += a
        A.contribution[deliv] += amt * xp.float32(cfg.contrib_deliver)
        A.carrying[deliv] = 0
        A.discovered[deliv] = False
        A.dep_mult[deliv] = 1.0
        sim.deliveries_idx = deliv
        sim.deliveries_trip = (tick - A.trip_start_t[deliv]).astype(xp.int32)
    # 귀환 → 180° 돌아 탐색, 배고픔 → 탐색. 경계·전투 중이면 상태는 두고 복귀 상태만 탐색으로.
    # 밖에서 막 들어온 개미(직전 tick 에 둥지 안이 아니었음)는 상태와 무관하게 왔던 길로 돌아 나간다:
    # FOOD 길을 거꾸로 따라 둥지에 온 탐색 개미가 그대로 반대편으로 빠져나가지 않고 길로 되돌아가게 한다.
    homing = (s == RETURN) | (s == HUNGRY)
    A.state[inn] = xp.where(homing, xp.int8(SEARCH), s)
    A.prev_state[inn] = SEARCH
    if cfg.nest_turnaround:
        entered = (A.last_source_t[inn] != tick - 1) & (s <= HUNGRY)
    else:
        entered = s == RETURN
    A.heading[inn] += entered * xp.float32(PI)
    # 충전: 저장고가 허락하는 만큼 (먹이 1 단위 = food_energy)
    need = xp.maximum(cfg.energy_max - A.energy[inn], 0.0)
    need_food = to_numpy(bincount(col, weights=need, minlength=C)) / cfg.food_energy
    frac = [1.0] * C
    for ci in range(C):
        nf = float(need_food[ci])
        if nf <= 0:
            continue
        colony = sim.colonies[ci]
        f = min(1.0, max(colony.storage, 0.0) / nf)
        frac[ci] = f
        colony.storage = max(0.0, colony.storage - nf * f)
    if C == 1:
        if frac[0] >= 1.0:
            A.energy[inn] = float(cfg.energy_max)
        elif frac[0] > 0:
            A.energy[inn] += need * xp.float32(frac[0])
    else:
        A.energy[inn] += need * xp.asarray(frac, dtype=xp.float32).take(col)
    A.hp[inn] = A.max_hp[inn]
    if cfg.stagger_start:
        # 처음부터 둥지 안에 있던 초기 개미(아직 한 번도 밖에 나간 적 없음)의 탐색 경과 시간은 건드리지 않는다
        fresh = (A.last_source_t[inn] == tick - 1) & (A.search_start_t[inn] < 0) & (s == SEARCH)
        A.search_start_t[inn] = xp.where(fresh, A.search_start_t[inn], tick)
    else:
        A.search_start_t[inn] = tick
    A.last_source_t[inn] = tick
    A.trip_start_t[inn] = tick


# ======================================================================
# 7. 페로몬 분비
# ======================================================================
def deposit(sim) -> None:
    A = sim.ants
    n = A.n_hi
    if n == 0:
        return
    world = sim.world
    cfg = sim.cfg
    tick = sim.tick
    st = A.state[:n]
    pc = A.pcell[:n]
    # 탐색 → HOME, 귀환 → FOOD. 양 = D0 × 분비량 × exp(−t/τ), t = 마지막으로 둥지/먹이를 떠난 뒤 시간
    dt = (A.last_source_t[:n] - tick).astype(xp.float32)
    dt *= 1.0 / float(cfg.deposit_tau)
    amt = xp.exp(dt)
    amt *= A.depd0[:n]                  # 죽은 슬롯은 depd0 = 0
    amt *= A.DEP_ON.take(st)
    amt *= A.dep_mult[:n]
    idx = A.DEP_OFF.take(st)
    idx += pc
    if sim._single:
        kind = A.DEP_KIND.take(st)
    else:
        idx += A.lay_base[:n]
        kind = A.DEP_KIND.take(st) + A.colony[:n].astype(xp.intp) * 3
    scatter_add(world._pflat, idx, amt)
    C = world.C
    tot = to_numpy(bincount(kind, weights=amt, minlength=3 * C))
    for c in range(C):
        act = world.layer_active[c]
        if tot[3 * c + FOOD] > 0:
            act[FOOD] = True
        if tot[3 * c + HOME] > 0:
            act[HOME] = True
    # 경계·전투 → ALARM. 양 = alarm_deposit × 분비량 × exp(−(위협 마지막 감지 뒤 시간)/alarm_tau)
    if A.alert_possible:
        ia = xp.flatnonzero((st >= ALERT) & A.alive[:n])
        if int(ia.size):
            dta = (A.threat_t[ia] - tick).astype(xp.float32) * (1.0 / float(cfg.alarm_tau))
            aa = xp.exp(dta) * A.deposit[ia] * xp.float32(cfg.alarm_deposit)
            scatter_add(world._pflat, A.lay_base[ia] + ALARM * world.plane + A.pcell[ia], aa)
            if C == 1:
                world.layer_active[0][ALARM] = True
            else:
                present = to_numpy(bincount(A.colony[ia].astype(xp.intp), minlength=C))
                for c in range(C):
                    if present[c] > 0:
                        world.layer_active[c][ALARM] = True


# ======================================================================
# 8. 에너지 소모·나이·사망, 기여도 감쇠
# ======================================================================
def metabolism(sim) -> None:
    A = sim.ants
    n = A.n_hi
    if n == 0:
        return
    cfg = sim.cfg
    cost = A.cost[:n]                   # 죽은 슬롯은 0
    mult = sim.events.cost_mult()
    en = A.energy[:n]
    if mult != 1.0:
        cost = cost * xp.float32(mult)
    en -= cost
    A.age[:n] += 1
    A.contribution[:n] *= xp.float32(cfg.contrib_decay)
    # 군집별 소비량(먹이 단위) 누적 → 먹이 부족도 S
    if sim._single:
        sim.colonies[0].consume_acc += float(cost.sum()) / cfg.food_energy
    else:
        per = to_numpy(bincount(A.colony[:n].astype(xp.intp), weights=cost, minlength=len(sim.colonies)))
        for ci, colony in enumerate(sim.colonies):
            colony.consume_acc += float(per[ci]) / cfg.food_energy
    starve = en <= 0
    dead = starve | (A.age[:n] > A.lifespan[:n])
    dead &= A.alive[:n]
    idx = xp.flatnonzero(dead)
    if int(idx.size):
        cause = xp.where(starve[idx], xp.int8(DEATH_STARVE), xp.int8(DEATH_AGE))
        sim.kill_ants(idx, cause)
