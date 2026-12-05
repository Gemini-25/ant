"""환경 이벤트: 비·물웅덩이, 계절, 개미핥기 (명세 8장, 계약서 4.4).

포식자는 최대 4마리라 작은 Python 루프로 다룬다. 개미와의 상호작용(포식·밀도 누적)은 배열 연산.
가정: 개미핥기는 지형(벽·물)을 무시하고 걷는다. 먹힌 개미는 시체를 남기지 않는다.
"""
from __future__ import annotations

import math

import numpy as np

from .backend import bincount, to_numpy, xp
from .config import DEATH_PREDATOR, EMPTY, SEASON_NAMES, WATER

MAX_PREDATORS = 4
DRY_EVERY = 25              # 물웅덩이 마름 갱신 간격 (tick)
RETARGET_EVERY = 8          # 개미핥기 목표 재선정 간격 (tick)
DENSITY_DECAY = 0.98


class Events:
    P = MAX_PREDATORS

    def __init__(self, sim):
        self.sim = sim
        cfg = sim.cfg
        world = sim.world
        self.rain_active = False
        self.rain_end_t = 0
        self.puddles: list[dict] = []           # {"x","y","r","dry_start_t"(-1 = 아직 비 오는 중)}
        self.season = 0
        self.year = 0
        P = self.P
        self.pred_pos = np.zeros((P, 2), dtype=np.float32)
        self.pred_alive = np.zeros(P, dtype=bool)
        self.pred_damage = np.zeros(P, dtype=np.float32)
        self.pred_leave_t = np.zeros(P, dtype=np.int32)
        self.pred_state = np.zeros(P, dtype=np.int8)        # 0 접근, 1 떠남
        self.pred_target = np.zeros((P, 2), dtype=np.float32)
        self.n_pred_alive = 0
        self.cell = int(max(1, cfg.density_cell))
        self.BW = (world.W + self.cell - 1) // self.cell
        self.BH = (world.H + self.cell - 1) // self.cell
        self.density = xp.zeros((self.BH, self.BW), dtype=xp.float32)

    # ------------------------------------------------------------------
    def regen_mult(self) -> float:
        cfg = self.sim.cfg
        return float(cfg.season_regen[self.season]) if cfg.season_enabled else 1.0

    def cost_mult(self) -> float:
        cfg = self.sim.cfg
        return float(cfg.winter_cost_mult) if (cfg.season_enabled and self.season == 3) else 1.0

    # ------------------------------------------------------------------
    # 비
    # ------------------------------------------------------------------
    def trigger_rain(self) -> None:
        """비를 지금 시작한다 (이미 오는 중이면 지속 시간만 다시 채운다)."""
        sim = self.sim
        cfg = sim.cfg
        tick = sim.tick
        if self.rain_active:
            self.rain_end_t = tick + int(cfg.rain_duration)
            return
        self.rain_active = True
        self.rain_end_t = tick + int(cfg.rain_duration)
        world = sim.world
        rng = sim.rng
        lo, hi = int(cfg.rain_puddles_min), int(cfg.rain_puddles_max)
        n = rng.rand_int(lo, max(lo, hi) + 1)
        made = 0
        for _ in range(n):
            r = rng.rand_int(int(cfg.puddle_r_min), max(int(cfg.puddle_r_min), int(cfg.puddle_r_max)) + 1)
            pos = None
            for _try in range(32):
                x = rng.rand_int(0, world.W)
                y = rng.rand_int(0, world.H)
                if int(world.terrain[y, x]) != EMPTY:
                    continue
                if not world._nest_clear(x, y, cfg.nest_radius + r + 4.0):
                    continue
                pos = (x, y)
                break
            if pos is None:
                continue
            b = world._brush(pos[0], pos[1], r)
            if b is None:
                continue
            ys, xs, m = b
            m = m & (world.terrain[ys, xs] == EMPTY)        # 빈 땅만 물이 된다 (벽·진흙·기존 물은 그대로)
            world.terrain[ys, xs][m] = WATER
            world.puddle[ys, xs][m] = True
            self.puddles.append({"x": float(pos[0]), "y": float(pos[1]), "r": float(r), "dry_start_t": -1})
            made += 1
        if made:
            world._terrain_changed()
        sim.stats.add_marker(tick, "rain")
        sim.log.add(tick, f"비가 내리기 시작했습니다 (물웅덩이 {made}곳)", kind="rain")

    def _update_rain(self, tick: int) -> None:
        sim = self.sim
        cfg = sim.cfg
        if self.rain_active and tick >= self.rain_end_t:
            self.rain_active = False
            for p in self.puddles:
                if p["dry_start_t"] < 0:
                    p["dry_start_t"] = tick
            sim.log.add(tick, "비가 그쳤습니다", kind="rain")
        if self.puddles and tick % DRY_EVERY == 0:
            world = sim.world
            changed = False
            keep = []
            dry_ticks = max(1, int(cfg.puddle_dry_ticks))
            for p in self.puddles:
                if p["dry_start_t"] < 0:
                    keep.append(p)
                    continue
                frac = (tick - p["dry_start_t"]) / dry_ticks
                r_now = p["r"] * (1.0 - frac) if frac < 1.0 else -1.0
                b = world._brush(p["x"], p["y"], p["r"])
                if b is not None:
                    ys, xs, m = b
                    yy = xp.arange(ys.start, ys.stop, dtype=xp.float32)[:, None]
                    xx = xp.arange(xs.start, xs.stop, dtype=xp.float32)[None, :]
                    d2 = (xx - p["x"]) ** 2 + (yy - p["y"]) ** 2
                    outer = m & (d2 > r_now * r_now if r_now >= 0 else True)
                    dry = outer & world.puddle[ys, xs] & (world.terrain[ys, xs] == WATER)
                    if bool(dry.any()):
                        world.terrain[ys, xs][dry] = EMPTY
                        world.puddle[ys, xs][dry] = False
                        changed = True
                if frac < 1.0:
                    keep.append(p)
            self.puddles = keep
            if changed:
                world._terrain_changed()

    # ------------------------------------------------------------------
    # 개미핥기
    # ------------------------------------------------------------------
    def spawn_anteater(self, x=None, y=None) -> int:
        """개미핥기를 등장시킨다. x, y 가 없으면 맵 가장자리 무작위 위치. 번호(빈 자리가 없으면 −1)."""
        sim = self.sim
        cfg = sim.cfg
        world = sim.world
        free = np.flatnonzero(~self.pred_alive)
        if free.size == 0:
            return -1
        p = int(free[0])
        if x is None or y is None:
            rng = sim.rng
            side = rng.rand_int(0, 4)
            u = rng.rand_float()
            if side == 0:
                x, y = 1.0, u * (world.H - 2) + 1
            elif side == 1:
                x, y = world.W - 2.0, u * (world.H - 2) + 1
            elif side == 2:
                x, y = u * (world.W - 2) + 1, 1.0
            else:
                x, y = u * (world.W - 2) + 1, world.H - 2.0
        x = float(min(max(float(x), 0.0), world.W - 1.0))
        y = float(min(max(float(y), 0.0), world.H - 1.0))
        if self.n_pred_alive == 0:
            self.density[...] = 0
        self.pred_pos[p] = (x, y)
        self.pred_target[p] = (x, y)
        self.pred_alive[p] = True
        self.pred_damage[p] = 0.0
        self.pred_leave_t[p] = sim.tick + int(cfg.anteater_stay)
        self.pred_state[p] = 0
        self.n_pred_alive = int(self.pred_alive.sum())
        sim.stats.add_marker(sim.tick, "anteater")
        sim.log.add(sim.tick, "개미핥기가 나타났습니다", x=x, y=y, kind="anteater")
        return p

    def _retarget(self, p: int, dens: np.ndarray) -> None:
        """주변 칸(5×5) 중 밀도가 가장 높은 칸으로. 주변이 비었으면 전체에서 가장 높은 칸, 그것도 없으면 맵 가운데."""
        world = self.sim.world
        cs = self.cell
        bx = int(min(self.BW - 1, max(0, self.pred_pos[p, 0] // cs)))
        by = int(min(self.BH - 1, max(0, self.pred_pos[p, 1] // cs)))
        x0, x1 = max(0, bx - 2), min(self.BW, bx + 3)
        y0, y1 = max(0, by - 2), min(self.BH, by + 3)
        win = dens[y0:y1, x0:x1]
        j = int(np.argmax(win))
        if float(win.reshape(-1)[j]) > 0.5:
            ty, tx = divmod(j, win.shape[1])
            ty += y0
            tx += x0
        else:
            j = int(np.argmax(dens))
            if float(dens.reshape(-1)[j]) > 0.0:
                ty, tx = divmod(j, self.BW)
            else:
                self.pred_target[p] = (world.W * 0.5, world.H * 0.5)
                return
        self.pred_target[p] = ((tx + 0.5) * cs, (ty + 0.5) * cs)

    def _update_predators(self, tick: int) -> None:
        sim = self.sim
        cfg = sim.cfg
        world = sim.world
        A = sim.ants
        n = A.n_hi
        # 밀도 격자 누적 (지수 감쇠)
        self.density *= DENSITY_DECAY
        if n > 0:
            cs = self.cell
            bx = (A.pos[:n, 0] * (1.0 / cs)).astype(xp.intp)
            by = (A.pos[:n, 1] * (1.0 / cs)).astype(xp.intp)
            cnt = bincount(by * self.BW + bx, weights=A.alive[:n].astype(xp.float32),
                           minlength=self.BH * self.BW)
            self.density += cnt.reshape(self.BH, self.BW).astype(xp.float32)
        dens = None
        for p in range(self.P):
            if not self.pred_alive[p]:
                continue
            px, py = float(self.pred_pos[p, 0]), float(self.pred_pos[p, 1])
            if self.pred_state[p] == 0:
                if self.pred_damage[p] >= cfg.anteater_hp:
                    self.pred_state[p] = 1
                    sim.log.add(tick, "개미핥기가 공격을 견디지 못하고 도망칩니다", x=px, y=py, kind="anteater")
                elif tick >= self.pred_leave_t[p]:
                    self.pred_state[p] = 1
                    sim.log.add(tick, "개미핥기가 떠납니다", x=px, y=py, kind="anteater")
            if self.pred_state[p] == 0:
                if tick % RETARGET_EVERY == 0:
                    if dens is None:
                        dens = to_numpy(self.density)
                    self._retarget(p, dens)
                tx, ty = float(self.pred_target[p, 0]), float(self.pred_target[p, 1])
                dx, dy = tx - px, ty - py
                dist = math.hypot(dx, dy)
                sp = float(cfg.anteater_speed)
                if dist > 1e-6:
                    stp = min(sp, dist)
                    px += dx / dist * stp
                    py += dy / dist * stp
                px = min(max(px, 0.0), world.W - 1.0)
                py = min(max(py, 0.0), world.H - 1.0)
                self.pred_pos[p] = (px, py)
                # 포식: 반경 안 개미를 tick당 확률로 먹는다
                if n > 0:
                    ddx = A.pos[:n, 0] - px
                    ddy = A.pos[:n, 1] - py
                    near = xp.flatnonzero((ddx * ddx + ddy * ddy <= cfg.anteater_radius ** 2) & A.alive[:n])
                    k = int(near.size)
                    if k:
                        eaten = near[sim.rng.random(k) < cfg.anteater_eat_prob]
                        if int(eaten.size):
                            sim.kill_ants(eaten, DEATH_PREDATOR, corpse=False)
            else:
                # 가장 가까운 가장자리로 빠르게 나간다
                d_edge = (px, world.W - 1 - px, py, world.H - 1 - py)
                side = int(np.argmin(d_edge))
                sp = 2.0 * float(cfg.anteater_speed)
                if side == 0:
                    px -= sp
                elif side == 1:
                    px += sp
                elif side == 2:
                    py -= sp
                else:
                    py += sp
                if px <= 0.0 or py <= 0.0 or px >= world.W - 1.0 or py >= world.H - 1.0:
                    self.pred_alive[p] = False
                    self.n_pred_alive = int(self.pred_alive.sum())
                    sim.log.add(tick, "개미핥기가 사라졌습니다", kind="anteater")
                    continue
                self.pred_pos[p] = (px, py)

    # ------------------------------------------------------------------
    def update(self, sim) -> None:
        """매 tick: 계절 → 비(자동 발생·종료·물웅덩이 마름) → 개미핥기(자동 등장·이동·포식)."""
        cfg = sim.cfg
        tick = sim.tick
        if cfg.season_enabled:
            L = max(1, int(cfg.season_length))
            s = (tick // L) % 4
            self.year = tick // (4 * L)
            if s != self.season:
                self.season = int(s)
                sim.stats.add_marker(tick, "season")
                sim.log.add(tick, f"계절이 {SEASON_NAMES[self.season]}(으)로 바뀌었습니다 ({self.year + 1}년째)",
                            kind="season")
        elif self.season != 0:
            self.season = 0
        if cfg.rain_enabled and not self.rain_active:
            if sim.rng.rand_float() < 1.0 / max(1, int(cfg.rain_interval)):
                self.trigger_rain()
        if self.rain_active or self.puddles:
            self._update_rain(tick)
        if cfg.anteater_enabled:
            if sim.rng.rand_float() < 1.0 / max(1, int(cfg.anteater_interval)):
                self.spawn_anteater()
        if self.n_pred_alive > 0:
            self._update_predators(tick)

    # ------------------------------------------------------------------
    def get_state(self) -> tuple[dict, dict]:
        meta = {
            "rain_active": bool(self.rain_active), "rain_end_t": int(self.rain_end_t),
            "puddles": [dict(p) for p in self.puddles],
            "season": int(self.season), "year": int(self.year),
            "n_pred_alive": int(self.n_pred_alive),
        }
        arrays = {
            "pred_pos": self.pred_pos.copy(), "pred_alive": self.pred_alive.copy(),
            "pred_damage": self.pred_damage.copy(), "pred_leave_t": self.pred_leave_t.copy(),
            "pred_state": self.pred_state.copy(), "pred_target": self.pred_target.copy(),
            "density": self.density.copy(),
        }
        return meta, arrays

    def set_state(self, meta: dict, arrays: dict) -> None:
        self.rain_active = bool(meta["rain_active"])
        self.rain_end_t = int(meta["rain_end_t"])
        self.puddles = [dict(p) for p in meta["puddles"]]
        self.season = int(meta["season"])
        self.year = int(meta["year"])
        self.n_pred_alive = int(meta["n_pred_alive"])
        for k in ("pred_pos", "pred_alive", "pred_damage", "pred_leave_t", "pred_state", "pred_target"):
            getattr(self, k)[...] = np.asarray(arrays[k])
        self.density[...] = xp.asarray(arrays["density"])
