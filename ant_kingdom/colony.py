"""군집: 설계도(Blueprint), 여왕·저장고·알·계급 결정·유전자 은행·T/S 창 (명세 5~7장, 계약서 3·4.3).

알·은행·창은 군집당 수십~수백 개짜리 작은 배열이라 호스트 NumPy 로 둔다.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import genetics
from .backend import to_numpy, xp
from .config import (
    CASTE_EGG_COST, CASTE_KEYS, GENE_DEFAULT, GENE_NAMES, N_GENES, SCOUT, SOLDIER, WORKER, Config,
)

BLUEPRINT_FORMAT = "ant_kingdom.blueprint"
BLUEPRINT_VERSION = 1
PRESET_BLUEPRINT_DIR = Path(__file__).resolve().parent.parent / "presets" / "blueprints"

EGG_CAP = 128           # 군집당 알 풀 용량 (부화 300 tick ÷ 산란 5 tick = 최대 60개)
WIN_SLOTS = 100         # T/S 창: 100 칸 × 10 tick = 최근 1,000 tick
_DEFAULT_COLORS = ((220, 70, 60), (70, 120, 230), (80, 190, 90), (230, 190, 60))


def _gene_dict_to_row(d, default) -> np.ndarray:
    row = np.asarray(default, dtype=np.float32).copy()
    if isinstance(d, dict):
        for i, name in enumerate(GENE_NAMES):
            if name in d:
                row[i] = float(d[name])
    elif d is not None:
        row[:] = np.asarray(d, dtype=np.float32)
    return row


def egg_cost(body, caste):
    """알 비용(= 생산비) = 계급 알 비용 × 체격."""
    if isinstance(caste, (int, np.integer)):
        return CASTE_EGG_COST[int(caste)] * body
    m = genetics._mod(caste)
    return m.asarray(CASTE_EGG_COST, dtype=m.float32)[m.asarray(caste).astype(m.intp)] * body


def ant_cost_per_tick(genes, caste, cfg):
    """tick당 에너지 소모 (5장 식 × 계급 배수). 스칼라 계급 + 유전자 8개면 float 를 돌려준다."""
    out = genetics.derive_stats(genes, caste, cfg)["cost"]
    return float(out) if getattr(out, "ndim", 1) == 0 else out


@dataclass
class Blueprint:
    name: str = "기본형"
    color: tuple = (220, 70, 60)
    counts: list = field(default_factory=lambda: [50, 10, 10])      # [일개미, 병정, 정찰]
    gene_mean: np.ndarray = None      # (3, 8) float32
    gene_std: np.ndarray = None       # (3, 8) float32
    initial_food: float = 110.0
    rule_mode: str = "weights"        # "weights" | "fixed"
    weights: tuple = (2.0, 0.0, 3.0, 0.0, 2.0)
    fixed: tuple = (70.0, 20.0, 10.0)
    guard_radius: float = 60.0
    raid: float = 0.0
    evolve: bool = True

    def __post_init__(self):
        if self.gene_mean is None:
            self.gene_mean = np.tile(genetics.GENE_DEFAULT_NP, (3, 1))
        if self.gene_std is None:
            self.gene_std = np.tile(0.05 * genetics.GENE_RANGE_NP, (3, 1))
        self.gene_mean = genetics.clip_genes(np.asarray(self.gene_mean, dtype=np.float32).reshape(3, N_GENES))
        self.gene_std = np.abs(np.asarray(self.gene_std, dtype=np.float32).reshape(3, N_GENES))
        self.counts = [max(0, int(c)) for c in self.counts]
        self.color = tuple(int(c) for c in self.color)
        self.weights = tuple(float(w) for w in self.weights)
        self.fixed = tuple(float(w) for w in self.fixed)
        self.guard_radius = float(min(200.0, max(10.0, self.guard_radius)))
        self.raid = float(min(1.0, max(0.0, self.raid)))
        self.initial_food = float(max(0.0, self.initial_food))
        if self.rule_mode not in ("weights", "fixed"):
            self.rule_mode = "weights"

    # -- 생성 ------------------------------------------------------------
    @classmethod
    def default(cls, cfg: Config, n_ants: int | None = None) -> "Blueprint":
        """생태계 기본: 일개미 cfg.initial_ants 마리, 유전자 = 기본 평균, 표준편차 = 범위의 5%."""
        n = cfg.initial_ants if n_ants is None else int(n_ants)
        return cls(name="기본 군집", color=_DEFAULT_COLORS[0], counts=[n, 0, 0],
                   initial_food=cfg.initial_food, weights=tuple(cfg.caste_w))

    @classmethod
    def basic(cls) -> "Blueprint":
        """내장 기본형 (프리셋 파일이 없을 때의 대체): 일개미 50, 병정 10, 정찰 10, 먹이 110 → 예산 500."""
        return cls(name="기본형", counts=[50, 10, 10], initial_food=110.0)

    @classmethod
    def from_dict(cls, d: dict) -> "Blueprint":
        castes = d.get("castes", {})
        counts, mean, std = [], [], []
        for key in CASTE_KEYS:
            c = castes.get(key, {})
            counts.append(int(c.get("count", 0)))
            mean.append(_gene_dict_to_row(c.get("gene_mean"), GENE_DEFAULT))
            std.append(_gene_dict_to_row(c.get("gene_std"), 0.05 * genetics.GENE_RANGE_NP))
        rule = d.get("caste_rule", {})
        return cls(
            name=str(d.get("name", "이름 없는 설계도")),
            color=tuple(d.get("color", _DEFAULT_COLORS[0])),
            counts=counts, gene_mean=np.stack(mean), gene_std=np.stack(std),
            initial_food=float(d.get("initial_food", 0.0)),
            rule_mode=str(rule.get("mode", "weights")),
            weights=tuple(rule.get("weights", (2.0, 0.0, 3.0, 0.0, 2.0))),
            fixed=tuple(rule.get("fixed", (70.0, 20.0, 10.0))),
            guard_radius=float(d.get("guard_radius", 60.0)),
            raid=float(d.get("raid", 0.0)),
            evolve=bool(d.get("evolve", True)),
        )

    def to_dict(self) -> dict:
        castes = {}
        for i, key in enumerate(CASTE_KEYS):
            castes[key] = {
                "count": int(self.counts[i]),
                "gene_mean": {g: float(self.gene_mean[i, j]) for j, g in enumerate(GENE_NAMES)},
                "gene_std": {g: float(self.gene_std[i, j]) for j, g in enumerate(GENE_NAMES)},
            }
        return {
            "format": BLUEPRINT_FORMAT, "version": BLUEPRINT_VERSION,
            "name": self.name, "color": [int(c) for c in self.color],
            "castes": castes,
            "initial_food": float(self.initial_food),
            "caste_rule": {"mode": self.rule_mode, "weights": [float(w) for w in self.weights],
                           "fixed": [float(w) for w in self.fixed]},
            "guard_radius": float(self.guard_radius), "raid": float(self.raid),
            "evolve": bool(self.evolve),
        }

    @classmethod
    def load(cls, path_or_name) -> "Blueprint":
        """파일 경로 또는 프리셋 이름(파일명 stem, 예 "basic")."""
        p = Path(path_or_name)
        if not p.is_file():
            stem = p.name[:-5] if p.name.lower().endswith(".json") else p.name
            cand = PRESET_BLUEPRINT_DIR / f"{stem}.json"
            if cand.is_file():
                p = cand
            elif stem == "basic":
                return cls.basic()
            else:
                raise FileNotFoundError(f"설계도를 찾을 수 없습니다: {path_or_name!r}")
        with open(p, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def save(self, path) -> None:
        p = Path(path)
        if p.parent and not p.parent.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    def copy(self) -> "Blueprint":
        return Blueprint.from_dict(self.to_dict())

    # -- 예산 ------------------------------------------------------------
    def production_cost(self) -> float:
        """초기 개미 생산비 합 = Σ 개미 수 × 계급 알 비용 × 체격 평균."""
        body = self.gene_mean[:, GENE_NAMES.index("body")]
        return float(sum(self.counts[i] * CASTE_EGG_COST[i] * float(body[i]) for i in range(3)))

    def total_cost(self) -> float:
        return self.production_cost() + float(self.initial_food)

    def is_within_budget(self, cfg: Config) -> bool:
        return self.total_cost() <= float(cfg.battle_budget) + 1e-6


def list_blueprint_presets() -> list[dict]:
    """presets/blueprints 의 설계도 목록: [{"id": stem, "name": …, "path": …}]."""
    out = []
    if PRESET_BLUEPRINT_DIR.is_dir():
        for p in sorted(PRESET_BLUEPRINT_DIR.glob("*.json")):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    d = json.load(f)
                out.append({"id": p.stem, "name": d.get("name", p.stem), "path": str(p)})
            except (OSError, ValueError):
                continue
    order = {"basic": 0, "swarm": 1, "elite": 2}
    out.sort(key=lambda e: (order.get(e["id"], 99), e["id"]))
    return out


# ======================================================================
class Colony:
    def __init__(self, index: int, blueprint: Blueprint, nest, cfg: Config):
        self.index = int(index)
        self.cfg = cfg
        self.blueprint = blueprint
        self.name = blueprint.name
        self.color = tuple(blueprint.color)
        self.nest = (float(nest[0]), float(nest[1]))
        self.storage = float(blueprint.initial_food)
        self.queen_hp = float(cfg.queen_hp)
        self.queen_alive = True
        self.kills = 0
        self.deaths = 0
        self.delivered_total = 0.0
        self.born_total = 0
        self.counts = np.zeros(3, dtype=np.int64)       # 계급별 살아 있는 개미 수
        self.alive_cost = 0.0                           # 살아 있는 개미 생산비 합 (점수용; sim 이 갱신)
        # 알 풀
        self.egg_hatch_t = np.zeros(EGG_CAP, dtype=np.int32)
        self.egg_caste = np.zeros(EGG_CAP, dtype=np.int8)
        self.egg_genes = np.zeros((EGG_CAP, N_GENES), dtype=np.float32)
        self.egg_pos = np.zeros((EGG_CAP, 2), dtype=np.float32)
        self.egg_alive = np.zeros(EGG_CAP, dtype=bool)
        self.n_eggs = 0
        # 유전자 은행 (계급별)
        B = int(cfg.gene_bank_size)
        self.bank_genes = np.zeros((3, B, N_GENES), dtype=np.float32)
        self.bank_score = np.zeros((3, B), dtype=np.float32)
        self.bank_n = [0, 0, 0]
        # 최근 1,000 tick 창 (10 tick 단위 칸): 수입, 소비, ALARM 총량, 둥지 주변 위협 수
        self.win_income = np.zeros(WIN_SLOTS, dtype=np.float64)
        self.win_consume = np.zeros(WIN_SLOTS, dtype=np.float64)
        self.win_alarm = np.zeros(WIN_SLOTS, dtype=np.float64)
        self.win_threat = np.zeros(WIN_SLOTS, dtype=np.float64)
        self.income_acc = 0.0       # 이번 칸에 쌓이는 수입 (먹이 단위)
        self.consume_acc = 0.0      # 이번 칸에 쌓이는 소비 (먹이 단위)
        self.extinct_logged = False

    # -- T / S / 계급 확률 --------------------------------------------------
    def threat_level(self) -> float:
        """위협 수준 T (0~1): 최근 1,000 tick 의 평균 ALARM 총량과 둥지 주변 평균 위협 수를 정규화해 더한 값."""
        an = float(self.cfg.alarm_norm)
        tn = float(self.cfg.threat_norm)
        t = float(self.win_alarm.mean()) / max(an, 1e-9) + float(self.win_threat.mean()) / max(tn, 1e-9)
        return float(min(1.0, max(0.0, t)))

    def food_shortage(self) -> float:
        """먹이 부족도 S (0~1) = 1 − 수입 ÷ (소비 × 1.5), 최근 1,000 tick."""
        consume = float(self.win_consume.sum()) + self.consume_acc
        if consume <= 1e-12:
            return 0.0
        income = float(self.win_income.sum()) + self.income_acc
        return float(min(1.0, max(0.0, 1.0 - income / (1.5 * consume))))

    def caste_probs(self, T: float | None = None, S: float | None = None) -> np.ndarray:
        """다음 알의 계급 확률 (일개미, 병정, 정찰). 가중치 규칙은 softmax, 고정 비율은 정규화."""
        bp = self.blueprint
        if bp.rule_mode == "fixed":
            f = np.maximum(np.asarray(bp.fixed, dtype=np.float64), 0.0)
            tot = float(f.sum())
            return f / tot if tot > 0 else np.asarray([1.0, 0.0, 0.0])
        if T is None:
            T = self.threat_level()
        if S is None:
            S = self.food_shortage()
        w1, w2, w3, w4, w5 = bp.weights
        z = np.asarray([w1, w2 + w3 * T, w4 + w5 * S], dtype=np.float64)
        z -= z.max()
        e = np.exp(z)
        return e / e.sum()

    def score(self) -> float:
        """점수 = 저장고 먹이 + 살아 있는 개미 생산비 합."""
        return float(self.storage + self.alive_cost)

    # -- 매 tick 창 갱신 ----------------------------------------------------
    def window_tick(self, tick: int, alarm_total, threat_count) -> None:
        """10 tick 마다 한 칸을 닫는다. alarm_total / threat_count 는 그 시점 표본(None 이면 0)."""
        if tick % 10 != 0:
            return
        i = (tick // 10) % WIN_SLOTS
        self.win_income[i] = self.income_acc
        self.win_consume[i] = self.consume_acc
        self.win_alarm[i] = 0.0 if alarm_total is None else float(alarm_total)
        self.win_threat[i] = 0.0 if threat_count is None else float(threat_count)
        self.income_acc = 0.0
        self.consume_acc = 0.0

    # -- 번식 ---------------------------------------------------------------
    def child_genes(self, sim, caste: int) -> np.ndarray:
        """다음 알의 유전자 8개 (호스트). 부모 선택 → 교차 → 돌연변이, 또는 설계도 분포."""
        cfg = sim.cfg
        bp = self.blueprint
        rng = sim.rng
        mean = bp.gene_mean[caste]
        if not cfg.evolution:
            return mean.copy()                              # 진화 끄기: 모두 같은 유전자
        if not bp.evolve:
            return genetics.sample_genes(mean, bp.gene_std[caste], 1, rng)[0]
        A = sim.ants
        n = A.n_hi
        mask = A.alive[:n] & (A.caste[:n] == caste)
        if len(sim.colonies) > 1:
            mask &= A.colony[:n] == self.index
        cand = xp.flatnonzero(mask)
        k_live = int(cand.size)
        if k_live:
            contrib = to_numpy(A.contribution[cand])
            if not float(contrib.max()) > 0.0:
                k_live = 0                                  # 살아 있는 개미의 기여도가 모두 0 → 은행에서만
        bn = self.bank_n[caste]
        if k_live + bn == 0:
            return genetics.sample_genes(mean, bp.gene_std[caste], 1, rng)[0]   # 기본 평균 + 잡음
        if k_live:
            scores = np.concatenate([contrib, self.bank_score[caste, :bn]])
        else:
            scores = self.bank_score[caste, :bn]
        parents = []
        for _ in range(2):
            j = genetics.tournament(scores, cfg.tournament_k, rng)
            if j < k_live:
                parents.append(to_numpy(A.genes[int(cand[j])]).astype(np.float32))
            else:
                parents.append(self.bank_genes[caste, j - k_live].copy())
        child = genetics.crossover(parents[0], parents[1], rng)
        return genetics.mutate(child, cfg, rng)

    def lay_egg(self, sim) -> bool:
        """산란 1회 시도: 계급 결정 → 유전자 → 비용 지불. 낳았으면 True."""
        cfg = sim.cfg
        if not self.queen_alive or self.n_eggs >= EGG_CAP:
            return False
        if int(self.counts.sum()) + self.n_eggs >= cfg.pop_cap:
            return False
        # 비축분: 살아 있는 개미 한 마리당 cfg.egg_reserve 만큼은 저장고에 남겨 두고 그 위의 먹이로만 알을 낳는다
        reserve = float(cfg.egg_reserve) * float(self.counts.sum())
        if self.storage < min(CASTE_EGG_COST) * genetics.GENE_MIN_NP[6] + reserve:
            return False                                    # 가장 싼 알도 못 낳음 (난수 소비 없음)
        rng = sim.rng
        p = self.caste_probs()
        u = rng.rand_float()
        caste = WORKER if u < p[0] else (SOLDIER if u < p[0] + p[1] else SCOUT)
        genes = self.child_genes(sim, caste)
        cost = CASTE_EGG_COST[caste] * float(genes[6])
        if self.storage < cost + reserve:
            return False
        self.storage -= cost
        slot = int(np.argmin(self.egg_alive))               # 가장 낮은 빈 칸
        ang = rng.rand_float() * 2.0 * math.pi
        rad = math.sqrt(rng.rand_float()) * cfg.nest_radius * 0.6
        self.egg_alive[slot] = True
        self.egg_hatch_t[slot] = sim.tick + int(cfg.hatch_time)
        self.egg_caste[slot] = caste
        self.egg_genes[slot] = genes
        self.egg_pos[slot] = (self.nest[0] + rad * math.cos(ang), self.nest[1] + rad * math.sin(ang))
        self.n_eggs += 1
        return True

    def hatch(self, sim) -> int:
        """부화 시각이 된 알을 성충으로. 부화한 수를 돌려준다(개미 용량이 차면 다음 tick 에 다시)."""
        if self.n_eggs == 0:
            return 0
        due = np.flatnonzero(self.egg_alive & (self.egg_hatch_t <= sim.tick))
        if due.size == 0:
            return 0
        slots = sim.spawn_ants(self.index, self.egg_caste[due], self.egg_genes[due],
                               self.egg_pos[due, 0], self.egg_pos[due, 1], newborn=True)
        k = int(slots.size)
        if k:
            self.egg_alive[due[:k]] = False
            self.n_eggs -= k
            self.born_total += k
        return k

    def move_nest(self, x: float, y: float) -> None:
        dx, dy = x - self.nest[0], y - self.nest[1]
        self.nest = (float(x), float(y))
        self.egg_pos[:, 0] += dx
        self.egg_pos[:, 1] += dy

    # -- 저장/복원 ----------------------------------------------------------
    _ARRAYS = ("egg_hatch_t", "egg_caste", "egg_genes", "egg_pos", "egg_alive", "bank_genes",
               "bank_score", "win_income", "win_consume", "win_alarm", "win_threat", "counts")

    def get_state(self) -> tuple[dict, dict]:
        meta = {
            "index": self.index, "name": self.name, "color": list(self.color),
            "nest": [self.nest[0], self.nest[1]], "storage": float(self.storage),
            "queen_hp": float(self.queen_hp), "queen_alive": bool(self.queen_alive),
            "kills": int(self.kills), "deaths": int(self.deaths),
            "delivered_total": float(self.delivered_total), "born_total": int(self.born_total),
            "alive_cost": float(self.alive_cost), "n_eggs": int(self.n_eggs),
            "bank_n": [int(v) for v in self.bank_n],
            "income_acc": float(self.income_acc), "consume_acc": float(self.consume_acc),
            "extinct_logged": bool(self.extinct_logged),
        }
        arrays = {k: getattr(self, k).copy() for k in self._ARRAYS}
        return meta, arrays

    def set_state(self, meta: dict, arrays: dict) -> None:
        self.name = meta["name"]
        self.color = tuple(meta["color"])
        self.nest = (float(meta["nest"][0]), float(meta["nest"][1]))
        self.storage = float(meta["storage"])
        self.queen_hp = float(meta["queen_hp"])
        self.queen_alive = bool(meta["queen_alive"])
        self.kills = int(meta["kills"])
        self.deaths = int(meta["deaths"])
        self.delivered_total = float(meta["delivered_total"])
        self.born_total = int(meta["born_total"])
        self.alive_cost = float(meta["alive_cost"])
        self.n_eggs = int(meta["n_eggs"])
        self.bank_n = [int(v) for v in meta["bank_n"]]
        self.income_acc = float(meta["income_acc"])
        self.consume_acc = float(meta["consume_acc"])
        self.extinct_logged = bool(meta["extinct_logged"])
        for k in self._ARRAYS:
            getattr(self, k)[...] = np.asarray(arrays[k])
