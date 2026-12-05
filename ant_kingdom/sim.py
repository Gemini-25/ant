"""Simulation: 세계·개미·군집·이벤트를 모두 소유하고 `step()` 으로 tick 하나를 진행한다 (계약서 4.5·5장).

UI·리그·도전 과제·테스트는 이 클래스만 통해 시뮬레이션을 다룬다. 시뮬레이션은 UI 를 모른다.
tick 순서:
  1 tick += 1 → 2 이벤트 → 3 위협 탐지 → 4 이동 → 5 상호작용 → 6 전투 → 7 분비
  → 8 대사·사망 → 9 페로몬 갱신·먹이원 → 10 군집(부화·산란·창) → 11 승패·통계·스냅샷·로그·콜백
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np

from . import ants as ants_mod
from . import combat, genetics, mapio
from .ants import Ants
from .backend import BACKEND_NAME, Rng, bincount, scatter_add, to_numpy, xp
from .colony import Blueprint, Colony
from .config import (
    ALARM, CASTE_NAMES, DEATH_NAMES, FOOD, SOLDIER, STATE_NAMES, Config,
)
from .events import Events
from .stats import EventLog, Stats
from .world import CORPSE_SOURCE, World

STATE_FORMAT = "ant_kingdom.state"
STATE_VERSION = 1
_PALETTE = ((220, 70, 60), (70, 120, 230), (80, 190, 90), (230, 190, 60))
_COLOR_NAMES = ("빨강", "파랑", "초록", "노랑")


def default_map_dict(width: int = 512, height: int = 384) -> dict:
    """프리셋이 없을 때 쓰는 기본 생태계 맵: 둥지 1개, 먹이원 3개(거리 약 110~190셀)."""
    w, h = int(width), int(height)
    nx, ny = w * 0.25, h * 0.5
    return {
        "format": "ant_kingdom.map", "version": 1, "name": "기본 맵", "description": "코드로 만든 기본 맵",
        "kind": "ecosystem", "width": w, "height": h, "terrain_shapes": [],
        "nests": [{"x": nx, "y": ny}],
        "food_sources": [
            {"x": min(w - 8.0, nx + w * 0.30), "y": ny, "r": 5, "amount": 30, "infinite": False},
            {"x": min(w - 8.0, nx + w * 0.20), "y": max(8.0, ny - h * 0.30), "r": 5, "amount": 30, "infinite": False},
            {"x": min(w - 8.0, nx + w * 0.16), "y": min(h - 8.0, ny + h * 0.32), "r": 5, "amount": 30, "infinite": False},
        ],
        "settings": {},
    }


class Simulation:
    def __init__(self, cfg: Config | None = None, map_data: dict | str | None = None,
                 blueprints: list | None = None, mode: str = "ecosystem", seed: int | None = None):
        cfg = (cfg or Config()).copy()
        self.mode = mode if mode in ("ecosystem", "battle", "challenge") else "ecosystem"
        md = self._resolve_map(map_data, self.mode, cfg)
        cfg.update(md.get("settings", {}) or {})
        cfg.width, cfg.height = int(md["width"]), int(md["height"])
        if seed is not None:
            cfg.seed = int(seed)
        self.cfg = cfg
        self.map_data = md
        self.rng = Rng(cfg.seed)
        self.tick = 0
        self.finished = False
        self.result = None
        self.callbacks: list[Callable[["Simulation"], None]] = []
        self.snapshots: list[tuple[int, dict]] = []
        # 저장 파일에 함께 넣을 부가 정보 (JSON 가능한 값만; 예: UI 가 넣는 도전 과제 러너 상태)
        self.extra: dict = {}

        # --- 군집 설계도 -----------------------------------------------------
        if self.mode == "battle":
            bps = list(blueprints) if blueprints else []
            while len(bps) < 2:
                bps.append(bps[0].copy() if bps else Blueprint.load("basic"))
            bps = bps[:4]
        else:
            bps = [blueprints[0] if blueprints else Blueprint.default(cfg)]
        C = len(bps)

        # --- 세계 ------------------------------------------------------------
        self.world = World(cfg, cfg.width, cfg.height, C)
        raster = mapio.rasterize(md)
        self.world.load_raster(raster, md.get("food_sources", []))
        nests = [(float(n["x"]), float(n["y"])) for n in md.get("nests", [])]
        W, H = cfg.width, cfg.height
        fallback = [(W * 0.15, H * 0.5), (W * 0.85, H * 0.5), (W * 0.5, H * 0.15), (W * 0.5, H * 0.85)]
        while len(nests) < C:
            nests.append(fallback[len(nests) % 4] if len(nests) or C > 1 else (W * 0.25, H * 0.5))
        self.world.nests = nests[:C]

        # --- 개미·군집 ---------------------------------------------------------
        self.ants = Ants(cfg, self.world)
        self.colonies = [Colony(i, bps[i], self.world.nests[i], cfg) for i in range(C)]
        used = set()
        for i, col in enumerate(self.colonies):     # 같은 설계도끼리 붙어도 색이 구분되게
            if col.color in used:
                col.color = next((p for p in _PALETTE if p not in used), _PALETTE[i % 4])
            used.add(col.color)
        names = [col.name for col in self.colonies]
        for i, col in enumerate(self.colonies):     # 같은 이름이면 로그에서 구분되게 A/B 를 붙인다
            if names.count(col.name) > 1:
                col.name = f"{col.name} {'ABCD'[i % 4]}"
        self.stats = Stats(C)
        self.log = EventLog()
        self.events = Events(self)

        # --- 내부 캐시 ---------------------------------------------------------
        self._single = C == 1
        self._n_soldiers = 0
        self._first_contact = False
        self._incursion = [0] * C
        self._queen_mark = [4] * C              # 여왕 체력 로그: 다음에 알릴 25% 단계 (3 → 75% …)
        self._cgrid = combat.CombatGrid(self.world, C) if C >= 2 else None
        self._empty_idx = xp.zeros(0, dtype=xp.intp)
        self._empty_i32 = xp.zeros(0, dtype=xp.int32)
        self._empty_i16 = xp.zeros(0, dtype=xp.int16)
        self.pickups_idx = self._empty_idx
        self.pickups_src = self._empty_i16      # 이번 tick 집은 셀의 source_id (−1 칠한 먹이, −2 시체)
        self.deliveries_idx = self._empty_idx
        self.deliveries_trip = self._empty_i32
        self._near_food_idx = None
        self._nest_cand = None
        self._terr_cache = (-1, None)
        self._bind_config()
        self._spawn_initial()

    # ------------------------------------------------------------------
    @staticmethod
    def _resolve_map(map_data, mode: str, cfg: Config) -> dict:
        if isinstance(map_data, dict):
            return mapio.load_map(map_data)
        if isinstance(map_data, (str, Path)):
            return mapio.load_map(map_data)
        name = "sym_plain" if mode == "battle" else "empty"
        try:
            return mapio.load_map(name)
        except (FileNotFoundError, ValueError):
            md = default_map_dict(cfg.width, cfg.height)
            if mode == "battle":
                md["kind"] = "battle"
                w, h = md["width"], md["height"]
                md["nests"] = [{"x": w * 0.15, "y": h * 0.5}, {"x": w * 0.85, "y": h * 0.5}]
                md["food_sources"] = [
                    {"x": w * 0.5, "y": h * 0.5, "r": 9, "amount": 40, "infinite": False},
                    {"x": w * 0.3, "y": h * 0.15, "r": 4, "amount": 30, "infinite": False},
                    {"x": w * 0.7, "y": h * 0.15, "r": 4, "amount": 30, "infinite": False},
                    {"x": w * 0.3, "y": h * 0.85, "r": 4, "amount": 30, "infinite": False},
                    {"x": w * 0.7, "y": h * 0.85, "r": 4, "amount": 30, "infinite": False},
                ]
            return mapio.load_map(md)

    def _bind_config(self) -> None:
        """설정값에서 나오는 작은 조회표를 다시 만든다."""
        cfg = self.cfg
        # 위협 종류별(없음, 적 개미, 포식자, 적 여왕): 붙을 때 멈추는 거리 / 접촉으로 치는 거리
        self._stop_dist = xp.asarray([0.0, 0.7, 2.0, 1.0], dtype=xp.float32)
        self._contact_r = xp.asarray([0.0, cfg.contact_radius, cfg.anteater_radius, cfg.nest_radius],
                                     dtype=xp.float32)
        self._guard_r2 = xp.asarray([c.blueprint.guard_radius ** 2 for c in self.colonies], dtype=xp.float32)

    def refresh_config(self) -> None:
        """실행 중 cfg 를 바꾼 뒤 호출: 개미 파생값·조회표·상한 마스크를 다시 계산한다."""
        self._bind_config()
        self.ants.rederive_all(self.cfg)
        self.world._cap_dirty = True
        self.world._terrain_changed()

    def _storage_ok(self):
        return xp.asarray([c.storage > 0 for c in self.colonies])

    # ------------------------------------------------------------------
    # 탄생·사망
    # ------------------------------------------------------------------
    def _spawn_initial(self) -> None:
        cfg = self.cfg
        for col in self.colonies:
            bp = col.blueprint
            for caste in range(3):
                n = int(bp.counts[caste])
                if n <= 0:
                    continue
                if cfg.evolution:
                    genes = genetics.sample_genes(bp.gene_mean[caste], bp.gene_std[caste], n, self.rng)
                else:
                    genes = np.tile(bp.gene_mean[caste], (n, 1))
                ang = self.rng.random(n) * (2.0 * math.pi)
                rad = xp.sqrt(self.rng.random(n)) * (cfg.nest_radius * 0.9)
                x = col.nest[0] + rad * xp.cos(ang)
                y = col.nest[1] + rad * xp.sin(ang)
                self.spawn_ants(col.index, np.full(n, caste, dtype=np.int8), genes, x, y, newborn=False)

    def spawn_ants(self, colony: int, caste, genes, x, y, newborn: bool = True):
        """개미를 낳는다. 방향·수명(±jitter)·습격 여부를 뽑고 군집 집계를 갱신한다. 쓴 슬롯을 돌려준다."""
        cfg = self.cfg
        rng = self.rng
        genes = xp.asarray(genes, dtype=xp.float32)
        m = int(genes.shape[0])
        if m == 0:
            return self._empty_idx
        caste = xp.asarray(caste, dtype=xp.int8)
        heading = rng.random(m) * (2.0 * math.pi) - math.pi
        j = float(cfg.lifespan_jitter)
        life = (cfg.lifespan * (1.0 - j + 2.0 * j * rng.random(m))).astype(xp.int32)
        if newborn:
            age = xp.zeros(m, dtype=xp.int32)
        else:
            age = (rng.random(m) * 0.5 * life).astype(xp.int32)     # 초기 개미: 나이 = U(0, 수명/2)
        col = self.colonies[colony]
        raider = (rng.random(m) < col.blueprint.raid) & (caste == SOLDIER)
        slots = self.ants.spawn(self, colony, caste, genes, x, y, heading, age, life, raider)
        k = int(slots.size)
        if k and not newborn and cfg.stagger_start:
            # 초기 개미는 "이미 활동 중이던 군집의 한 순간"으로 본다: 탐색 경과 시간도 무작위.
            # (모두가 같은 tick 에 길 잃음 판정을 받아 한꺼번에 돌아오는 것을 막고, 둥지로 돌아오는
            #  흐름을 처음부터 만들어 준다.)
            back = (rng.random(m)[:k] * float(cfg.lost_ticks)).astype(xp.int32)
            self.ants.search_start_t[slots] = self.tick - back
        if k:
            cs = to_numpy(bincount(self.ants.caste[slots].astype(xp.intp), minlength=3))
            col.counts += cs.astype(np.int64)
            col.alive_cost += float(self.ants.prod_cost[slots].sum())
            self._n_soldiers += int(cs[SOLDIER])
        return slots

    def kill_ants(self, idx, cause, corpse: bool = True) -> None:
        """개미 슬롯들을 죽인다: 군집 집계, 시체(먹이 0.5 + 들고 있던 먹이), 유전자 은행, 사인 기록."""
        k = int(idx.size)
        if k == 0:
            return
        A = self.ants
        world = self.world
        cfg = self.cfg
        C = len(self.colonies)
        col = A.colony[idx].astype(xp.intp)
        cas = A.caste[idx].astype(xp.intp)
        per = to_numpy(bincount(col * 3 + cas, minlength=3 * C)).reshape(C, 3)
        per_cost = to_numpy(bincount(col, weights=A.prod_cost[idx], minlength=C))
        for c in range(C):
            colony = self.colonies[c]
            colony.counts -= per[c].astype(np.int64)
            colony.deaths += int(per[c].sum())
            colony.alive_cost = max(0.0, colony.alive_cost - float(per_cost[c]))
            if int(colony.counts.sum()) <= 0:
                colony.alive_cost = 0.0
        self._n_soldiers -= int(per[:, SOLDIER].sum())
        if corpse:
            cells = A.pcell[idx]
            amt = (A.carrying[idx] + xp.float32(cfg.corpse_food)) * ~world._blockflat.take(cells)
            scatter_add(world._foodflat, cells, amt)
            uc = xp.unique(cells)
            world._foodflat[uc] = xp.minimum(world._foodflat[uc], xp.float32(cfg.food_cell_max))
            # 먹이원 밖에 떨어진 시체 먹이는 표시해 둔다 (집어도 "새 먹이원 발견"이 아니고 먹이 길도 약하다)
            sc = world._srcflat.take(uc)
            world._srcflat[uc[sc == -1]] = CORPSE_SOURCE
            world.presence_changed(uc)
        # 유전자 은행: 기여도가 있는 개미만 (계급별 상위 gene_bank_size)
        contrib = to_numpy(A.contribution[idx])
        if float(contrib.max()) > 0.0:
            sel = contrib > 0
            g = to_numpy(A.genes[idx])[sel]
            sc = contrib[sel]
            hc = to_numpy(col)[sel]
            hk = to_numpy(cas)[sel]
            for c in range(C):
                colony = self.colonies[c]
                for ki in range(3):
                    m = (hc == c) & (hk == ki)
                    if m.any():
                        colony.bank_n[ki] = genetics.bank_insert(
                            colony.bank_genes[ki], colony.bank_score[ki], colony.bank_n[ki], g[m], sc[m])
        A.alive[idx] = False
        A.death_cause[idx] = cause
        A.death_t[idx] = self.tick
        A.carrying[idx] = 0
        A.speed[idx] = 0
        A.cost[idx] = 0
        A.depd0[idx] = 0
        A.count -= k

    def _on_pickups(self, pick, cells, disc, got) -> None:
        """먹이를 집은 직후: 그 군집이 아직 발견하지 못한 먹이원이면 로그에 남긴다 (군집마다 따로).

        대전에서는 "군집 이름: 새 먹이원을 발견했습니다" 로 어느 군집인지 보인다.
        ``found_by`` 는 바꿀 때마다 새 리스트로 갈아 끼운다 (스냅샷의 얕은 복사본과 공유하지 않게).
        """
        if not bool(disc.any()):
            return
        world = self.world
        C = len(self.colonies)
        srcs = world._srcflat.take(cells[disc]).astype(xp.int64)
        cols = self.ants.colony[pick[disc]].astype(xp.int64)
        keys = to_numpy(xp.unique(srcs * C + cols))
        for k in keys.tolist():
            sid, c = divmod(int(k), C)
            if sid < 0 or sid >= len(world.sources):
                continue
            s = world.sources[sid]
            found_by = list(s.get("found_by") or [])
            if c in found_by:
                continue
            s["found_by"] = sorted(found_by + [c])
            s["found"] = True
            text = "새 먹이원을 발견했습니다" if C == 1 else f"{self.colonies[c].name}: 새 먹이원을 발견했습니다"
            self.log.add(self.tick, text, x=s["x"], y=s["y"], kind="food", colony=c)

    def _damage_queen(self, c: int, dmg: float) -> None:
        col = self.colonies[c]
        if not col.queen_alive:
            return
        col.queen_hp = max(0.0, col.queen_hp - dmg)
        full = float(self.cfg.queen_hp)
        while self._queen_mark[c] > 1 and col.queen_hp <= full * (self._queen_mark[c] - 1) / 4.0:
            self._queen_mark[c] -= 1
            pct = self._queen_mark[c] * 25
            if col.queen_hp > 0:
                self.log.add(self.tick, f"{col.name} 여왕 체력 {pct}%", x=col.nest[0], y=col.nest[1],
                             kind="queen", colony=c)
        if col.queen_hp <= 0:
            col.queen_alive = False
            self.log.add(self.tick, f"{col.name} 여왕이 쓰러졌습니다", x=col.nest[0], y=col.nest[1],
                         kind="queen", colony=c)

    # ------------------------------------------------------------------
    # tick
    # ------------------------------------------------------------------
    def step(self, n: int = 1) -> None:
        for _ in range(int(n)):
            if self.finished:
                return
            self._step()

    def _step(self) -> None:
        self.tick += 1
        tick = self.tick
        cfg = self.cfg
        world = self.world
        events = self.events
        A = self.ants
        C = len(self.colonies)

        events.update(self)                                 # 2
        combat.sense_threats(self)                          # 3
        ants_mod.move(self)                                 # 4
        ants_mod.interact(self)                             # 5
        if A.alert_possible:
            combat.resolve(self)                            # 6
        ants_mod.deposit(self)                              # 7
        ants_mod.metabolism(self)                           # 8
        decay = float(cfg.contrib_decay)
        for col in self.colonies:
            col.bank_score *= decay
            if tick % 1024 == 0:
                col.bank_score[col.bank_score < 1e-30] = 0.0
        world.update_pheromones(events.rain_active)         # 9
        new_sources = world.update_sources(tick, self.rng, events.regen_mult())
        if world.depleted_events:
            for e in world.depleted_events:
                self.log.add(tick, "먹이원이 바닥났습니다", x=e["x"], y=e["y"], kind="food")
        if new_sources:
            for s in new_sources:
                self.log.add(tick, "새 먹이원이 생겼습니다", x=s["x"], y=s["y"], kind="food")

        lay = tick % max(1, int(cfg.egg_interval)) == 0     # 10
        for col in self.colonies:
            if col.n_eggs:
                col.hatch(self)
            if lay:
                col.lay_egg(self)
        if tick % 10 == 0:
            if C >= 2 or events.n_pred_alive > 0:
                threats = combat.nest_threat_counts(self)
            else:
                threats = None
            for c, col in enumerate(self.colonies):
                alarm = float(world._layers[c][ALARM].sum()) if world.layer_active[c][ALARM] else 0.0
                col.window_tick(tick, alarm, None if threats is None else threats[c])
        if tick % 64 == 0:
            A.compact_hi()

        if self.mode == "battle":                           # 11
            self._check_battle_end()
        if tick % 50 == 0:
            self._periodic_log()
        if tick % max(1, int(cfg.stats_interval)) == 0:
            self.stats.record(self)
        if cfg.snapshot_interval > 0 and tick % int(cfg.snapshot_interval) == 0:
            self.snapshots.append((tick, self.snapshot()))
            keep = max(1, int(cfg.snapshot_keep))
            if len(self.snapshots) > keep:
                del self.snapshots[: len(self.snapshots) - keep]
        if self.callbacks:
            for cb in list(self.callbacks):
                cb(self)

    # ------------------------------------------------------------------
    def exact_scores(self) -> list[float]:
        """점수 = 저장고 + 살아 있는 개미 생산비 합 (배열에서 정확히 다시 계산해 colony.alive_cost 도 맞춘다)."""
        A = self.ants
        n = A.n_hi
        C = len(self.colonies)
        if n:
            w = A.prod_cost[:n] * A.alive[:n]
            per = to_numpy(bincount(A.colony[:n].astype(xp.intp), weights=w, minlength=C))
        else:
            per = np.zeros(C)
        out = []
        for c, col in enumerate(self.colonies):
            col.alive_cost = float(per[c])
            out.append(col.score())
        return out

    def _check_battle_end(self) -> None:
        cols = self.colonies
        alive = [i for i, c in enumerate(cols) if c.queen_alive]
        if len(alive) < len(cols) and len(alive) <= 1:
            scores = self.exact_scores()
            if len(alive) == 1:
                w = alive[0]
                self.result = {"winner": w, "reason": "queen", "tick": self.tick, "scores": scores}
                self.log.add(self.tick, f"{cols[w].name} 승리 (여왕 처치)", kind="result", colony=w)
            else:
                self.result = {"winner": -1, "reason": "draw", "tick": self.tick, "scores": scores}
                self.log.add(self.tick, "무승부 (여왕 동시 사망)", kind="result")
            self.finished = True
            return
        if self.tick >= int(self.cfg.battle_time_limit):
            scores = self.exact_scores()
            cand = [scores[i] if cols[i].queen_alive else -1.0 for i in range(len(cols))]
            best = max(cand)
            winners = [i for i, s in enumerate(cand) if s == best]
            if len(winners) == 1:
                w = winners[0]
                self.result = {"winner": w, "reason": "score", "tick": self.tick, "scores": scores}
                self.log.add(self.tick, f"{cols[w].name} 승리 (점수 {scores[w]:.1f})", kind="result", colony=w)
            else:
                self.result = {"winner": -1, "reason": "draw", "tick": self.tick, "scores": scores}
                self.log.add(self.tick, "무승부 (점수 동률)", kind="result")
            self.finished = True

    def _periodic_log(self) -> None:
        """50 tick 마다: 적 먹이 길 진입(대전), 군집 멸종."""
        A = self.ants
        n = A.n_hi
        C = len(self.colonies)
        tick = self.tick
        if C >= 2 and n and self._n_soldiers > 0:
            world = self.world
            plane = world.plane
            sold = xp.flatnonzero(A.is_soldier[:n] & A.alive[:n])
            if int(sold.size):
                sc = A.colony[sold].astype(xp.intp)
                pcs = A.pcell[sold]
                for b in range(C):
                    on = world._pflat.take(b * 3 * plane + FOOD * plane + pcs) > 0.3
                    per = to_numpy(bincount(sc[on], minlength=C))
                    for a in range(C):
                        if a == b:
                            continue
                        cnt = int(per[a])
                        level = 3 if cnt >= 100 else 2 if cnt >= 30 else 1 if cnt >= 10 else 0
                        key = a if C == 2 else a          # 군집 a 의 진입 수준 (2군집 기준)
                        if level > self._incursion[key]:
                            self.log.add(tick, f"{self.colonies[a].name} 병정 {cnt}마리가 "
                                               f"{self.colonies[b].name} 먹이 길에 진입",
                                         x=self.colonies[b].nest[0], y=self.colonies[b].nest[1],
                                         kind="battle", colony=a)
                            self._incursion[key] = level
                        elif cnt < 5:
                            self._incursion[key] = 0
        for col in self.colonies:
            gone = int(col.counts.sum()) == 0 and col.n_eggs == 0 and col.storage < 2.0
            if gone and not col.extinct_logged:
                col.extinct_logged = True
                self.log.add(tick, f"{col.name} 군집의 개미가 모두 사라졌습니다", x=col.nest[0], y=col.nest[1],
                             kind="extinct", colony=col.index)
            elif not gone:
                col.extinct_logged = False

    # ------------------------------------------------------------------
    # 스냅샷·저장
    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        """완전한 상태의 메모리 스냅샷: {"meta": JSON 가능한 dict, "arrays": {이름: 배열 복사본}}."""
        wm, wa = self.world.get_state()
        am, aa = self.ants.get_state()
        em, ea = self.events.get_state()
        arrays = {}
        for k, v in wa.items():
            arrays[f"world__{k}"] = v
        for k, v in aa.items():
            arrays[f"ants__{k}"] = v
        for k, v in ea.items():
            arrays[f"events__{k}"] = v
        col_meta = []
        for i, col in enumerate(self.colonies):
            cm, ca = col.get_state()
            col_meta.append(cm)
            for k, v in ca.items():
                arrays[f"colony{i}__{k}"] = v
        st = self.stats.get_state()
        st_meta = {}
        for k, v in st.items():
            if isinstance(v, np.ndarray):
                arrays[f"stats__{k}"] = v
            else:
                st_meta[k] = v
        meta = {
            "format": STATE_FORMAT, "version": STATE_VERSION,
            "tick": int(self.tick), "mode": self.mode,
            "rng": self.rng.get_state(),
            "finished": bool(self.finished), "result": self.result,
            "world": wm, "ants": am, "events": em, "colonies": col_meta,
            "stats": st_meta, "log": self.log.get_state(),
            "misc": {
                "n_soldiers": int(self._n_soldiers), "first_contact": bool(self._first_contact),
                "incursion": [int(v) for v in self._incursion],
                "queen_mark": [int(v) for v in self._queen_mark],
            },
        }
        return {"meta": copy.deepcopy(meta), "arrays": arrays}

    def restore(self, snap: dict) -> None:
        """스냅샷 시점으로 되돌린다 (설정 cfg 와 callbacks, snapshots 목록은 건드리지 않는다)."""
        meta = copy.deepcopy(snap["meta"])
        arrays = snap["arrays"]

        def sub(prefix):
            p = prefix + "__"
            return {k[len(p):]: v for k, v in arrays.items() if k.startswith(p)}

        self.tick = int(meta["tick"])
        self.rng.set_state(meta["rng"])
        self.finished = bool(meta["finished"])
        self.result = meta["result"]
        self.world.set_state(meta["world"], sub("world"))
        self.ants.set_state(meta["ants"], sub("ants"))
        self.events.set_state(meta["events"], sub("events"))
        for i, col in enumerate(self.colonies):
            col.set_state(meta["colonies"][i], sub(f"colony{i}"))
        st = dict(meta["stats"])
        st.update(sub("stats"))
        self.stats.set_state(st)
        self.log.set_state(meta["log"])
        misc = meta["misc"]
        self._n_soldiers = int(misc["n_soldiers"])
        self._first_contact = bool(misc["first_contact"])
        self._incursion = [int(v) for v in misc["incursion"]]
        self._queen_mark = [int(v) for v in misc["queen_mark"]]
        self.pickups_idx = self._empty_idx
        self.pickups_src = self._empty_i16
        self.deliveries_idx = self._empty_idx
        self.deliveries_trip = self._empty_i32
        self._near_food_idx = None
        self._nest_cand = None
        self._terr_cache = (-1, None)

    def rewind(self, k: int) -> None:
        """자동 스냅샷 목록의 k 번째 시점으로 돌아간다 (그 뒤 스냅샷은 버린다)."""
        if not self.snapshots:
            return
        k = int(k)
        if k < 0:
            k += len(self.snapshots)
        k = min(max(k, 0), len(self.snapshots) - 1)
        self.restore(self.snapshots[k][1])
        del self.snapshots[k + 1:]

    @staticmethod
    def _base_path(path) -> str:
        s = str(path)
        for ext in (".npz", ".json"):
            if s.lower().endswith(ext):
                s = s[: -len(ext)]
        return s

    def save(self, path) -> None:
        """전체 상태를 `<path>.npz`(배열) + `<path>.json`(설정·맵·설계도·스칼라 상태)로 저장한다."""
        base = self._base_path(path)
        parent = Path(base).parent
        if str(parent) and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
        snap = self.snapshot()
        arrays = {k: to_numpy(v) for k, v in snap["arrays"].items()}
        np.savez_compressed(base + ".npz", **arrays)
        doc = {
            "format": STATE_FORMAT, "version": STATE_VERSION, "backend": BACKEND_NAME,
            "cfg": self.cfg.to_dict(), "mode": self.mode, "map_data": self.map_data,
            "blueprints": [c.blueprint.to_dict() for c in self.colonies],
            "state": snap["meta"],
            "extra": self.extra,
        }
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump(doc, f, ensure_ascii=False)

    @classmethod
    def load(cls, path) -> "Simulation":
        base = cls._base_path(path)
        with open(base + ".json", "r", encoding="utf-8") as f:
            doc = json.load(f)
        if doc.get("format") != STATE_FORMAT:
            raise ValueError("저장 파일 형식 오류: ant_kingdom.state 가 아닙니다")
        cfg = Config.from_dict(doc["cfg"])
        bps = [Blueprint.from_dict(d) for d in doc["blueprints"]]
        sim = cls(cfg, doc["map_data"], bps, doc["mode"], seed=cfg.seed)
        sim.cfg.update(doc["cfg"])                  # 맵 settings 가 덮어쓴 값까지 저장 당시 값으로
        sim._bind_config()
        with np.load(base + ".npz") as z:
            arrays = {k: z[k] for k in z.files}
        sim.restore({"meta": doc["state"], "arrays": arrays})
        sim.world._cap_dirty = True
        extra = doc.get("extra")
        sim.extra = dict(extra) if isinstance(extra, dict) else {}
        return sim

    # ------------------------------------------------------------------
    # 조작·조회 API (UI·과제·리그용)
    # ------------------------------------------------------------------
    def place_nest(self, colony: int, x: float, y: float) -> None:
        """군집의 둥지(여왕)를 옮긴다. 개미들의 귀환 목표와 알 위치도 함께 바뀐다."""
        c = int(colony)
        if not (0 <= c < len(self.colonies)):
            return
        world = self.world
        x = float(min(max(x, 0.0), world.W - 1.0))
        y = float(min(max(y, 0.0), world.H - 1.0))
        world.nests[c] = (x, y)
        self.colonies[c].move_nest(x, y)
        A = self.ants
        n = A.n_hi
        if n:
            m = A.colony[:n] == c
            A.nestx[:n][m] = x
            A.nesty[:n][m] = y
        world.terrain_version += 1

    def nearest_ant(self, x: float, y: float, max_dist: float = 20.0) -> int:
        A = self.ants
        n = A.n_hi
        if n == 0 or A.count == 0:
            return -1
        dx = A.pos[:n, 0] - float(x)
        dy = A.pos[:n, 1] - float(y)
        d2 = xp.where(A.alive[:n], dx * dx + dy * dy, xp.float32(1e30))
        j = int(d2.argmin())
        return j if float(d2[j]) <= float(max_dist) ** 2 else -1

    def ant_info(self, slot: int) -> dict:
        A = self.ants
        s = int(slot)
        if not (0 <= s < A.capacity):
            return {}
        alive = bool(A.alive[s])
        state = int(A.state[s])
        caste = int(A.caste[s])
        cause = int(A.death_cause[s])
        return {
            "slot": s, "uid": int(A.uid[s]), "alive": alive,
            "colony": int(A.colony[s]), "caste": caste, "caste_name": CASTE_NAMES[caste],
            "state": state, "state_name": STATE_NAMES[state],
            "energy": float(A.energy[s]), "hp": float(A.hp[s]), "max_hp": float(A.max_hp[s]),
            "age": int(A.age[s]), "lifespan": int(A.lifespan[s]),
            "contribution": float(A.contribution[s]),
            "genes": [float(v) for v in to_numpy(A.genes[s])],
            "carrying": float(A.carrying[s]),
            "pos": (float(A.pos[s, 0]), float(A.pos[s, 1])), "heading": float(A.heading[s]),
            "death_cause": cause, "death_cause_name": DEATH_NAMES[cause], "death_t": int(A.death_t[s]),
            "raider": bool(A.raider[s]), "cost": float(genetics.derive_stats(
                to_numpy(A.genes[s]), caste, self.cfg)["cost"]),
        }

    def _member_idx(self, colony: int, caste: int | None):
        A = self.ants
        n = A.n_hi
        m = A.alive[:n]
        if len(self.colonies) > 1:
            m = m & (A.colony[:n] == int(colony))
        if caste is not None:
            m = m & (A.caste[:n] == int(caste))
        return xp.flatnonzero(m)

    def colony_gene_stats(self, colony: int, caste: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """살아 있는 개미의 유전자 (평균(8,), 표준편차(8,)). 개체가 없으면 설계도 평균과 0."""
        idx = self._member_idx(colony, caste)
        if int(idx.size) == 0:
            bp = self.colonies[int(colony)].blueprint
            return bp.gene_mean[0 if caste is None else int(caste)].astype(np.float64), np.zeros(8)
        g = to_numpy(self.ants.genes[idx]).astype(np.float64)
        return g.mean(axis=0), g.std(axis=0)

    def gene_values(self, colony: int, gene: int, caste: int | None = None) -> np.ndarray:
        idx = self._member_idx(colony, caste)
        return to_numpy(self.ants.genes[idx, int(gene)]).astype(np.float32)

    def territory(self):
        """영역 지도 int8 (H, W): −1 중립, 그 외 군집 번호 (tick 당 한 번만 계산)."""
        if self._terr_cache[0] != self.tick or self._terr_cache[1] is None:
            self._terr_cache = (self.tick, combat.territory(self.world, self.cfg))
        return self._terr_cache[1]

    def territory_share(self) -> list[float]:
        """군집별 영역 점유율 (통과 가능한 셀 대비, 0~1)."""
        t = self.territory()
        free = ~self.world.blocked
        total = max(1.0, float(xp.count_nonzero(free)))
        return [float(xp.count_nonzero((t == c) & free)) / total for c in range(len(self.colonies))]

    def scoreboard(self) -> list[dict]:
        shares = self.territory_share()
        scores = self.exact_scores()
        out = []
        for c, col in enumerate(self.colonies):
            out.append({
                "name": col.name, "color": tuple(col.color),
                "counts": [int(v) for v in col.counts], "eggs": int(col.n_eggs),
                "storage": float(col.storage), "kills": int(col.kills), "deaths": int(col.deaths),
                "territory": shares[c], "queen_hp": float(col.queen_hp),
                "queen_alive": bool(col.queen_alive), "score": float(scores[c]),
            })
        return out

    def state_hash(self) -> str:
        """현재 상태의 해시 (결정성·저장 검증용). 개미·세계·군집·난수 상태를 모두 포함한다."""
        import hashlib

        h = hashlib.sha256()
        snap = self.snapshot()
        for k in sorted(snap["arrays"]):
            a = np.ascontiguousarray(to_numpy(snap["arrays"][k]))
            h.update(k.encode())
            h.update(a.tobytes())
        meta = snap["meta"]
        h.update(json.dumps(meta, sort_keys=True, default=str).encode())
        return h.hexdigest()
