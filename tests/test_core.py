"""코어 시뮬레이션 테스트 (짧은 시나리오, 헤드리스).

실행: 저장소 루트에서 `python -m pytest tests/test_core.py -q`
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ant_kingdom import genetics  # noqa: E402
from ant_kingdom.backend import to_numpy  # noqa: E402
from ant_kingdom.colony import Blueprint, Colony, ant_cost_per_tick, egg_cost  # noqa: E402
from ant_kingdom.config import (  # noqa: E402
    ALARM, ALERT, CASTE_COST_MULT, CASTE_EGG_COST, DEATH_PREDATOR, FIGHT, FOOD, GENE_DEFAULT, HOME,
    SCOUT, SOLDIER, WALL, WATER, WORKER, Config,
)
from ant_kingdom.sim import Simulation  # noqa: E402
from ant_kingdom.world import World  # noqa: E402


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------
def small_map(w=256, h=192, nests=((60, 96),), sources=((150, 96, 5, 30, False),), settings=None,
              kind="ecosystem", shapes=()):
    return {
        "format": "ant_kingdom.map", "version": 1, "name": "테스트", "kind": kind,
        "width": w, "height": h, "terrain_shapes": list(shapes),
        "nests": [{"x": x, "y": y} for x, y in nests],
        "food_sources": [{"x": x, "y": y, "r": r, "amount": a, "infinite": inf} for x, y, r, a, inf in sources],
        "settings": dict(settings or {}),
    }


def make_cfg(**over):
    cfg = Config()
    cfg.max_ants = 6000
    cfg.snapshot_interval = 0
    cfg.update(over)
    return cfg


def assert_finite(sim):
    A = sim.ants
    n = A.n_hi
    for name in ("pos", "heading", "energy", "hp", "contribution", "carrying"):
        a = to_numpy(getattr(A, name)[:n])
        assert np.isfinite(a).all(), f"ants.{name} 에 NaN/inf"
    assert np.isfinite(to_numpy(sim.world.phero)).all()
    assert np.isfinite(to_numpy(sim.world.food)).all()
    pos = to_numpy(A.pos[:n])
    assert (pos[:, 0] >= 0).all() and (pos[:, 0] < sim.world.W).all()
    assert (pos[:, 1] >= 0).all() and (pos[:, 1] < sim.world.H).all()
    assert float(to_numpy(sim.world.phero).max(initial=0.0)) <= sim.cfg.phero_cap + 1e-4
    assert float(to_numpy(sim.world.phero).min(initial=0.0)) >= 0.0
    for col in sim.colonies:
        assert math.isfinite(col.storage) and col.storage >= 0
        assert int(col.counts.sum()) >= 0
    assert int(sum(int(c.counts.sum()) for c in sim.colonies)) == int(to_numpy(A.alive[:n]).sum()) == A.count


# ---------------------------------------------------------------------------
# (a) 스모크
# ---------------------------------------------------------------------------
def test_smoke_500_ticks_default_map():
    sim = Simulation(make_cfg(), seed=3)
    assert sim.ants.count == sim.cfg.initial_ants
    sim.step(500)
    assert sim.tick == 500
    assert_finite(sim)
    assert 0 < sim.ants.count < 5000
    t, v = sim.stats.series("pop_total")
    assert len(t) == 5 and v[-1] == sim.ants.count
    sb = sim.scoreboard()
    assert len(sb) == 1 and sb[0]["counts"][WORKER] > 0


def test_edge_cases_no_ants_no_food_overflow():
    # 개미 0마리 + 먹이 0
    bp = Blueprint.default(make_cfg(), n_ants=0)
    bp.initial_food = 0.0
    sim = Simulation(make_cfg(), small_map(sources=()), [bp], seed=1)
    sim.step(200)
    assert sim.ants.count == 0
    assert_finite(sim)
    # 용량 초과: 빈 슬롯보다 많은 스폰 요청은 넘치는 만큼 버려진다
    cfg = make_cfg(max_ants=50, initial_ants=200, initial_food=500.0)
    sim = Simulation(cfg, small_map(), seed=1)
    assert sim.ants.count == 50
    sim.step(700)                      # 알이 부화해도 용량을 넘지 않는다
    assert sim.ants.count <= 50 and sim.ants.n_hi <= 50
    assert_finite(sim)
    # 맵 가장자리의 둥지 + 벽으로 둘러싸인 좁은 공간
    shapes = [{"type": "rect", "x": 0, "y": 20, "w": 40, "h": 3, "value": WALL},
              {"type": "rect", "x": 40, "y": 0, "w": 3, "h": 23, "value": WATER}]
    sim = Simulation(make_cfg(initial_ants=100), small_map(nests=((3, 3),), shapes=shapes), seed=2)
    sim.step(400)
    assert_finite(sim)
    blocked = to_numpy(sim.world.blocked)
    assert float(to_numpy(sim.world.phero)[:, :, blocked].max(initial=0.0)) == 0.0


# ---------------------------------------------------------------------------
# (b) 결정성
# ---------------------------------------------------------------------------
def test_same_seed_same_result_different_seed_differs():
    def run(seed):
        sim = Simulation(make_cfg(), small_map(), seed=seed)
        sim.step(400)
        return sim.state_hash()

    a, b, c = run(11), run(11), run(12)
    assert a == b
    assert a != c


# ---------------------------------------------------------------------------
# (c) 스냅샷 → 되돌리기
# ---------------------------------------------------------------------------
def _busy_sim(seed=5):
    """이벤트·알·유전자 은행·통계가 모두 움직이는 시뮬레이션."""
    cfg = make_cfg(initial_food=200.0, season_enabled=True, season_length=150, rain_enabled=True,
                   rain_interval=200, rain_duration=120, puddle_dry_ticks=200, anteater_enabled=True,
                   anteater_interval=250, anteater_stay=200, lifespan=600, regen_delay=50)
    sources = ((110, 96, 4, 3, False), (60, 140, 3, 2, False))
    return Simulation(cfg, small_map(sources=sources, settings={"food_regen": True}), seed=seed)


def test_snapshot_restore_continues_identically():
    sim = _busy_sim()
    sim.step(450)
    snap = sim.snapshot()
    h0 = sim.state_hash()
    sim.step(350)
    h1 = sim.state_hash()
    sim.restore(snap)
    assert sim.tick == 450 and sim.state_hash() == h0
    sim.step(350)
    assert sim.state_hash() == h1
    # 이벤트가 실제로 일어났는지 (그래야 의미 있는 검사)
    kinds = {k for _, k in sim.stats.markers}
    assert "season" in kinds and ("rain" in kinds or "anteater" in kinds)
    assert sum(c.born_total for c in sim.colonies) > 0


def test_auto_snapshot_and_rewind():
    cfg = make_cfg(snapshot_interval=100, snapshot_keep=3)
    sim = Simulation(cfg, small_map(), seed=4)
    hashes = {}
    for t in range(1, 451):
        sim.step()
        if t % 100 == 0:
            hashes[t] = sim.state_hash()
    assert [t for t, _ in sim.snapshots] == [200, 300, 400]         # 최근 3개만 유지
    sim.rewind(1)
    assert sim.tick == 300 and sim.state_hash() == hashes[300]
    assert [t for t, _ in sim.snapshots] == [200, 300]              # 그 뒤 스냅샷은 버림
    sim.step(100)
    assert sim.state_hash() == hashes[400]


# ---------------------------------------------------------------------------
# (d) 저장 → 불러오기
# ---------------------------------------------------------------------------
def test_save_load_then_run_matches_original(tmp_path):
    sim = _busy_sim(seed=9)
    sim.step(400)
    base = tmp_path / "state"
    sim.save(base)
    assert (tmp_path / "state.npz").is_file() and (tmp_path / "state.json").is_file()
    sim.step(300)
    h = sim.state_hash()
    loaded = Simulation.load(base)
    assert loaded.tick == 400
    assert loaded.cfg.to_dict() == sim.cfg.to_dict()
    loaded.step(300)
    assert loaded.state_hash() == h
    assert loaded.log.entries == sim.log.entries
    t0, v0 = sim.stats.series("storage")
    t1, v1 = loaded.stats.series("storage")
    assert np.array_equal(t0, t1) and np.array_equal(v0, v1)


def test_save_load_battle(tmp_path):
    cfg = make_cfg(battle_time_limit=100000)
    sim = Simulation(cfg, mode="battle", seed=2)
    sim.step(300)
    sim.save(str(tmp_path / "b.npz"))
    sim.step(200)
    other = Simulation.load(str(tmp_path / "b.json"))
    assert other.mode == "battle" and len(other.colonies) == 2
    other.step(200)
    assert other.state_hash() == sim.state_hash()


# ---------------------------------------------------------------------------
# (e) 진화 끄기
# ---------------------------------------------------------------------------
def test_evolution_off_keeps_gene_distribution():
    cfg = make_cfg(evolution=False, initial_food=300.0, lifespan=500, hatch_time=100)
    sim = Simulation(cfg, small_map(), seed=7)
    sim.step(900)
    col = sim.colonies[0]
    assert col.born_total > 20 and col.deaths > 0           # 세대가 실제로 바뀌었다
    A = sim.ants
    n = A.n_hi
    alive = to_numpy(A.alive[:n])
    genes = to_numpy(A.genes[:n])[alive]
    caste = to_numpy(A.caste[:n])[alive]
    for c in range(3):
        g = genes[caste == c]
        if len(g):
            assert np.array_equal(g, np.tile(col.blueprint.gene_mean[c], (len(g), 1)))
    mean, std = sim.colony_gene_stats(0, WORKER)
    assert np.allclose(mean, GENE_DEFAULT, atol=1e-6) and np.allclose(std, 0.0)


def test_evolution_on_changes_genes_and_uses_bank():
    cfg = make_cfg(initial_food=300.0, lifespan=400, hatch_time=60)
    sim = Simulation(cfg, small_map(sources=((80, 96, 6, 40, True),)), seed=7)
    sim.step(1500)
    col = sim.colonies[0]
    assert col.born_total > 50
    assert col.bank_n[WORKER] > 0                           # 죽은 개미의 유전자가 은행에 들어갔다
    _, std = sim.colony_gene_stats(0)
    assert float(std.max()) > 0
    g = to_numpy(sim.ants.genes[:sim.ants.n_hi])
    assert (g >= genetics.GENE_MIN_NP - 1e-6).all() and (g <= genetics.GENE_MAX_NP + 1e-6).all()


def test_genetics_operators():
    from ant_kingdom.backend import Rng

    cfg = Config()
    rng = Rng(3)
    pa = genetics.GENE_MIN_NP.copy()
    pb = genetics.GENE_MAX_NP.copy()
    seen_a = seen_b = 0
    for _ in range(200):
        ch = genetics.crossover(pa, pb, rng)
        assert ((ch == pa) | (ch == pb)).all()               # 유전자마다 부모 중 하나
        seen_a += int((ch == pa).sum())
        seen_b += int((ch == pb).sum())
    assert 0.4 < seen_a / (seen_a + seen_b) < 0.6
    base = genetics.GENE_DEFAULT_NP
    changed = 0
    devs = []
    for _ in range(2000):
        m = genetics.mutate(base, cfg, rng)
        assert (m >= genetics.GENE_MIN_NP).all() and (m <= genetics.GENE_MAX_NP).all()
        d = m != base
        changed += int(d.sum())
        devs.extend(((m - base) / genetics.GENE_RANGE_NP)[d].tolist())
    assert 0.08 < changed / (2000 * 8) < 0.12                # 유전자마다 확률 0.1
    assert 0.035 < float(np.std(devs)) < 0.06                # σ ≈ 범위의 5%
    scores = np.array([0.0, 1.0, 5.0, 2.0], dtype=np.float32)
    wins = np.bincount([genetics.tournament(scores, cfg.tournament_k, rng) for _ in range(500)], minlength=4)
    assert wins[2] > wins[3] > wins[1] >= wins[0]
    # 은행: 상위 size 개만 유지, 기여도 0 은 넣지 않음
    bg = np.zeros((4, 8), np.float32)
    bs = np.zeros(4, np.float32)
    n = genetics.bank_insert(bg, bs, 0, np.ones((3, 8), np.float32), np.array([1.0, 0.0, 3.0], np.float32))
    assert n == 2
    n = genetics.bank_insert(bg, bs, n, np.full((4, 8), 2, np.float32), np.array([5.0, 0.5, 2.0, 4.0], np.float32))
    assert n == 4 and sorted(bs.tolist(), reverse=True) == [5.0, 4.0, 3.0, 2.0]


# ---------------------------------------------------------------------------
# (f) 페로몬 갱신 = 명세 식
# ---------------------------------------------------------------------------
def _naive_pheromone(P, blocked, evap, d, cap):
    """증발 → 확산(3×3 평균, 경계 0) → 벽 0 → 상한. float64 단순 구현."""
    P = P.astype(np.float64) * (1.0 - evap)
    H, W = P.shape
    pad = np.zeros((H + 2, W + 2))
    pad[1:-1, 1:-1] = P
    mean = np.zeros_like(P)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            mean += pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
    mean /= 9.0
    out = (1.0 - d) * P + d * mean
    out[blocked] = 0.0
    return np.minimum(out, cap)


@pytest.mark.parametrize("rain", [False, True])
def test_pheromone_update_matches_spec_formula(rain):
    cfg = Config()
    W, H = 37, 29
    world = World(cfg, W, H, n_colonies=2)
    rng = np.random.default_rng(0)
    terrain = np.zeros((H, W), np.uint8)
    terrain[5:20, 12] = WALL
    terrain[22, 3:30] = WATER
    world.apply_mask_terrain(terrain == WALL, WALL)
    world.apply_mask_terrain(terrain == WATER, WATER)
    blocked = terrain > 0
    P = (rng.random((2, 3, H, W)) * 14.0).astype(np.float32)        # 상한(10)을 넘는 값 포함
    P[:, :, blocked] = 0.0
    P[1, ALARM] = 0.0                                               # 전부 0 인 층 (건너뛰어도 결과 동일)
    world.phero[...] = P
    world.layer_active = [[True, True, True], [True, True, False]]
    ref = P.astype(np.float64)
    mult = cfg.rain_evap_mult if rain else 1.0
    evaps = (cfg.evap_food * mult, cfg.evap_home * mult, cfg.evap_alarm * mult)
    for step in range(5):
        world.update_pheromones(rain=rain)
        for c in range(2):
            for k in range(3):
                ref[c, k] = _naive_pheromone(ref[c, k], blocked, evaps[k], cfg.diffusion, cfg.phero_cap)
        got = to_numpy(world.phero)
        assert np.abs(got - ref).max() < 2e-5, f"step {step}"
        assert got[:, :, blocked].max() == 0.0
        assert got.max() <= cfg.phero_cap
    assert float(to_numpy(world._pp).sum()) == pytest.approx(float(to_numpy(world.phero).sum()))   # 테두리는 0


def test_pheromone_single_cell_spread_and_evaporation():
    cfg = Config()
    world = World(cfg, 16, 16, 1)
    world.phero[0, FOOD, 8, 8] = 9.0
    world.layer_active[0][FOOD] = True
    world.update_pheromones()
    got = to_numpy(world.phero[0, FOOD])
    k = 1.0 - cfg.evap_food
    assert got[8, 8] == pytest.approx(9.0 * k * (1 - cfg.diffusion + cfg.diffusion / 9), rel=1e-5)
    assert got[7, 7] == pytest.approx(9.0 * k * cfg.diffusion / 9, rel=1e-5)
    assert got[8, 10] == 0.0
    assert got.sum() == pytest.approx(9.0 * k, rel=1e-5)             # 확산은 총량을 보존, 증발만 줄인다


# ---------------------------------------------------------------------------
# (g) 에너지 소모 식·계급 배수
# ---------------------------------------------------------------------------
def test_energy_cost_formula_and_caste_multipliers():
    cfg = Config()
    g = np.array(GENE_DEFAULT, dtype=np.float32)
    base = cfg.cost_c0 * 1.0 * (0.5 + 0.5 * 1.0 ** 2) + cfg.cost_c1 * 1.0 + cfg.cost_c2 * 6.0 / 6.0
    assert base == pytest.approx(0.02)
    assert ant_cost_per_tick(g, WORKER, cfg) == pytest.approx(0.02, rel=1e-5)
    assert ant_cost_per_tick(g, SOLDIER, cfg) == pytest.approx(0.04, rel=1e-5)        # 소모 ×2
    assert ant_cost_per_tick(g, SCOUT, cfg) == pytest.approx(0.02, rel=1e-5)
    g2 = g.copy()
    g2[[0, 3, 4, 6]] = (2.0, 2.0, 12.0, 1.5)                 # 속도, 분비량, 감지 거리, 체격
    want = cfg.cost_c0 * 1.5 * (0.5 + 0.5 * 4.0) + cfg.cost_c1 * 2.0 + cfg.cost_c2 * 2.0
    assert ant_cost_per_tick(g2, WORKER, cfg) == pytest.approx(want, rel=1e-5)
    st = genetics.derive_stats(np.stack([g, g, g]), np.array([WORKER, SOLDIER, SCOUT]), cfg)
    assert np.allclose(st["max_hp"], [10.0, 30.0, 7.0])
    assert np.allclose(st["attack"], [1.0, 3.0, 1.0])
    assert np.allclose(st["speed"], [1.0, 0.8, 1.3])
    assert np.allclose(st["sens_range"], [6.0, 6.0, 9.0])
    assert np.allclose(st["p_rand"], [0.02 + 0.3 * 0.2, 0.02 + 0.3 * 0.2, 0.02 + 0.3 * 0.6])
    assert np.allclose(st["prod_cost"], CASTE_EGG_COST)
    assert egg_cost(1.5, SOLDIER) == pytest.approx(15.0)

    # 실제 시뮬레이션에서 tick당 에너지 감소 = cost (겨울에는 ×0.7)
    for season_on, mult in ((False, 1.0), (True, cfg.winter_cost_mult)):
        c = make_cfg(evolution=False, season_enabled=season_on, season_length=10, initial_ants=20)
        bp = Blueprint(counts=[10, 5, 5], initial_food=0.0)
        sim = Simulation(c, small_map(sources=()), [bp], seed=1)
        sim.step(35)                                         # 계절 길이 10 → tick 30~39 는 겨울
        A = sim.ants
        n = A.n_hi
        e0 = to_numpy(A.energy[:n]).copy()
        sim.step(1)
        drop = e0 - to_numpy(A.energy[:n])
        want = np.array(CASTE_COST_MULT)[to_numpy(A.caste[:n])] * 0.02 * mult
        assert np.allclose(drop, want, rtol=1e-3, atol=1e-6)


# ---------------------------------------------------------------------------
# (h) 계급 softmax
# ---------------------------------------------------------------------------
def test_caste_softmax_default_and_fixed_ratio():
    cfg = Config()
    col = Colony(0, Blueprint.default(cfg), (10, 10), cfg)
    p = col.caste_probs(T=0.0, S=0.0)
    assert p.sum() == pytest.approx(1.0)
    assert p[0] == pytest.approx(0.787, abs=0.002)           # 평상시 약 79 : 11 : 11
    assert p[1] == pytest.approx(0.1065, abs=0.002) and p[2] == pytest.approx(0.1065, abs=0.002)
    pt = col.caste_probs(T=1.0, S=0.0)
    ps = col.caste_probs(T=0.0, S=1.0)
    assert pt[1] > p[1] and ps[2] > p[2] and pt[1] == pytest.approx(math.e ** 3 / (math.e ** 2 + math.e ** 3 + 1))
    assert col.threat_level() == 0.0 and col.food_shortage() == 0.0
    fixed = Colony(0, Blueprint(rule_mode="fixed", fixed=(70, 20, 10)), (10, 10), cfg)
    assert np.allclose(fixed.caste_probs(T=1.0, S=1.0), [0.7, 0.2, 0.1])

    # 실제 산란 결과의 계급 비율이 고정 비율을 따른다
    c = make_cfg(evolution=False, hatch_time=10)
    bp = Blueprint(counts=[0, 0, 0], initial_food=100000.0, rule_mode="fixed", fixed=(70, 20, 10))
    sim = Simulation(c, small_map(sources=()), [bp], seed=5)
    sim.step(1500)                                           # 5 tick 마다 알 1개 → 약 300개
    born = sim.colonies[0].born_total
    assert 280 <= born <= 300
    frac = sim.colonies[0].counts / sim.colonies[0].counts.sum()
    assert abs(frac[0] - 0.7) < 0.08 and abs(frac[1] - 0.2) < 0.07 and abs(frac[2] - 0.1) < 0.06


def test_egg_laying_hatching_and_pop_cap():
    c = make_cfg(evolution=False, pop_cap=40, initial_ants=30, initial_food=1000.0)
    sim = Simulation(c, small_map(sources=()), seed=1)
    sim.step(5)
    col = sim.colonies[0]
    assert col.n_eggs == 1                                   # 5 tick 마다 알 1개
    sim.step(295)
    assert col.n_eggs == 10 and col.born_total == 0          # 인구 상한(개미+알)에서 멈춤
    sim.step(10)
    assert col.born_total >= 1                               # 300 tick 뒤 부화
    assert int(col.counts.sum()) + col.n_eggs <= 40
    assert sim.ants.count == int(col.counts.sum())


# ---------------------------------------------------------------------------
# (i) 대전
# ---------------------------------------------------------------------------
def _battle_map():
    return small_map(w=256, h=128, nests=((50, 64), (205, 64)),
                     sources=((127.5, 64, 6, 40, False), (127.5, 20, 4, 30, False), (127.5, 108, 4, 30, False)),
                     settings={"food_regen": False}, kind="battle")


def test_battle_smoke_score_win():
    cfg = make_cfg(battle_time_limit=2000, queen_hp=1.0e5)      # 여왕이 쓰러지지 않게 → 제한 시간까지
    sim = Simulation(cfg, _battle_map(), [Blueprint.load("basic"), Blueprint.load("basic")],
                     mode="battle", seed=3)
    assert len(sim.colonies) == 2 and sim.colonies[0].color != sim.colonies[1].color
    sim.step(2500)                                           # 끝난 뒤의 step 은 아무것도 하지 않는다
    assert sim.finished and sim.tick == 2000
    assert sim.result["reason"] in ("score", "draw")
    scores = sim.result["scores"]
    assert len(scores) == 2 and all(math.isfinite(s) for s in scores)
    if sim.result["reason"] == "score":
        assert scores[sim.result["winner"]] == max(scores)
    assert_finite(sim)
    assert sum(c.kills for c in sim.colonies) > 0            # 교전이 실제로 일어났다
    assert sum(c.kills for c in sim.colonies) <= sum(c.deaths for c in sim.colonies)
    share = sim.territory_share()
    assert len(share) == 2 and 0 < share[0] < 1 and 0 < share[1] < 1
    terr = to_numpy(sim.territory())
    assert terr.shape == (128, 256) and set(np.unique(terr).tolist()) <= {-1, 0, 1}
    # 점수 = 저장고 + 살아 있는 개미 생산비 합
    A = sim.ants
    n = A.n_hi
    for c, col in enumerate(sim.colonies):
        m = to_numpy(A.alive[:n]) & (to_numpy(A.colony[:n]) == c)
        assert scores[c] == pytest.approx(col.storage + float(to_numpy(A.prod_cost[:n])[m].sum()), rel=1e-5)


def test_battle_queen_kill():
    cfg = make_cfg(battle_time_limit=6000, queen_hp=20.0)
    raider = Blueprint(name="습격대", counts=[20, 30, 0], initial_food=50.0, raid=1.0, guard_radius=200)
    raider.gene_mean[SOLDIER, 7] = 1.0                       # 공격성
    victim = Blueprint(name="일꾼들", counts=[40, 0, 0], initial_food=50.0, rule_mode="fixed", fixed=(1, 0, 0))
    assert raider.is_within_budget(cfg) and victim.is_within_budget(cfg)
    sim = Simulation(cfg, _battle_map(), [raider, victim], mode="battle", seed=1)
    sim.step(6000)
    assert sim.finished
    assert sim.result["reason"] == "queen" and sim.result["winner"] == 0
    assert not sim.colonies[1].queen_alive and sim.colonies[1].queen_hp == 0.0
    assert sim.tick < 6000
    assert any(e["kind"] == "queen" for e in sim.log.entries)


def test_combat_damage_and_flee_rules():
    """두 군집 개미를 맞붙여 접촉 → 전투 → 피해 → 사망·시체가 실제로 일어나는지."""
    cfg = make_cfg(evolution=False, battle_time_limit=100000, egg_interval=10 ** 9)
    a = Blueprint(name="A", counts=[0, 6, 0], initial_food=0.0)
    a.gene_mean[SOLDIER, 7] = 1.0
    b = Blueprint(name="B", counts=[6, 0, 0], initial_food=0.0)
    b.gene_mean[WORKER, 7] = 0.0                             # 공격성 0 → 싸우지 않고 도망
    sim = Simulation(cfg, small_map(w=128, h=64, nests=((20, 32), (108, 32)), sources=(), kind="battle"),
                     [a, b], mode="battle", seed=4)
    A = sim.ants
    # 양쪽을 가운데에 모아 놓는다
    A.pos[:12, 0] = 64.0
    A.pos[:12, 1] = 32.0
    A.pcell[:12] = (32 + 5) * sim.world.Wp + (64 + 5)
    food0 = float(to_numpy(sim.world.food).sum())
    seen_fight = seen_alert = False
    for _ in range(300):
        sim.step()
        st = to_numpy(A.state[:12])
        col = to_numpy(A.colony[:12])
        alive = to_numpy(A.alive[:12])
        seen_fight |= bool(((st == FIGHT) & (col == 0) & alive).any())
        seen_alert |= bool(((st == ALERT) & (col == 1) & alive).any())
        assert not ((st == FIGHT) & (col == 1) & alive).any()   # 공격성 0 은 전투 상태가 되지 않는다
    assert seen_fight and seen_alert
    assert sim.colonies[0].kills > 0 and sim.colonies[1].deaths >= sim.colonies[0].kills
    assert float(to_numpy(sim.world.phero[1, ALARM]).sum()) > 0   # 도망치는 쪽이 ALARM 을 뿌렸다
    # 시체는 먹이 0.5 단위 (공격성 0 인 쪽은 처치 수 0)
    assert float(to_numpy(sim.world.food).sum()) - food0 == pytest.approx(0.5 * sim.colonies[1].deaths, abs=1e-3)
    assert sim.colonies[1].kills == 0


# ---------------------------------------------------------------------------
# (j) 환경 이벤트
# ---------------------------------------------------------------------------
def test_rain_puddles_and_evaporation():
    cfg = make_cfg(rain_duration=100, puddle_dry_ticks=200)
    sim = Simulation(cfg, small_map(), seed=2)
    sim.step(150)
    before = float(to_numpy(sim.world.phero[0, HOME]).sum())
    assert before > 0
    v0 = sim.world.terrain_version
    sim.events.trigger_rain()
    assert sim.events.rain_active
    n_puddles = len(sim.events.puddles)
    assert cfg.rain_puddles_min <= n_puddles <= cfg.rain_puddles_max
    puddle = to_numpy(sim.world.puddle)
    assert puddle.sum() > 0 and (to_numpy(sim.world.terrain)[puddle] == WATER).all()
    assert sim.world.terrain_version > v0
    for p in sim.events.puddles:
        assert cfg.puddle_r_min <= p["r"] <= cfg.puddle_r_max
    # 둥지는 물에 잠기지 않는다
    nx, ny = sim.world.nests[0]
    assert not puddle[int(ny), int(nx)]
    # 비가 오는 동안 증발 ×10: 분비가 계속돼도 총량이 크게 준다
    sim.step(100)
    during = float(to_numpy(sim.world.phero[0, HOME]).sum())
    assert during < 0.5 * before
    assert not sim.events.rain_active                        # 지속 시간 뒤 그침
    assert float(to_numpy(sim.world.phero)[:, :, to_numpy(sim.world.blocked)].max(initial=0.0)) == 0.0
    mid = int(to_numpy(sim.world.puddle).sum())
    sim.step(100)
    half = int(to_numpy(sim.world.puddle).sum())
    assert 0 < half < mid                                    # 바깥부터 마르는 중
    sim.step(130)
    assert int(to_numpy(sim.world.puddle).sum()) == 0 and not sim.events.puddles
    assert (to_numpy(sim.world.terrain) != WATER).all()
    assert any(k == "rain" for _, k in sim.stats.markers)
    assert_finite(sim)


def test_seasons_cycle_and_multipliers():
    cfg = make_cfg(season_enabled=True, season_length=40)
    sim = Simulation(cfg, small_map(), seed=1)
    seen = []
    for _ in range(4 * 40 + 5):
        sim.step()
        if not seen or seen[-1] != sim.events.season:
            seen.append(sim.events.season)
    assert seen == [0, 1, 2, 3, 0] and sim.events.year == 1
    sim.events.season = 3
    assert sim.events.regen_mult() == pytest.approx(0.1) and sim.events.cost_mult() == pytest.approx(0.7)
    sim.events.season = 1
    assert sim.events.regen_mult() == pytest.approx(1.5) and sim.events.cost_mult() == 1.0
    off = Simulation(make_cfg(), small_map(), seed=1)
    off.step(100)
    assert off.events.season == 0 and off.events.regen_mult() == 1.0 and off.events.cost_mult() == 1.0


def test_food_source_regeneration_follows_season():
    cfg = make_cfg(season_enabled=True, season_length=200, regen_delay=30, initial_ants=0)
    sim = Simulation(cfg, small_map(sources=((150, 96, 3, 5, False),), settings={"food_regen": True}), seed=3)
    sim.step(200)                                            # 여름 시작 (재생성량 ×1.5)
    assert sim.events.season == 1
    sim.world.food[...] = 0                                  # 먹이원을 비운다
    sim.world.refresh()
    sim.step(100)                                            # 고갈 확인(30 tick 주기) + 지연 30 tick
    assert sim.events.season == 1
    alive = [s for s in sim.world.sources if s["alive"]]
    assert len(alive) == 1
    food = to_numpy(sim.world.food)
    assert food.max() == pytest.approx(min(cfg.food_cell_max, cfg.food_src_amount * 1.5))
    assert 60 <= int((food > 0).sum()) <= 81                 # 반지름 5 원
    assert any("먹이원" in e["text"] for e in sim.log.entries)
    sid = sim.world.sources.index(alive[0])
    assert (to_numpy(sim.world.source_id)[food > 0] == sid).all()


def test_anteater_eats_alarms_and_leaves():
    cfg = make_cfg(anteater_stay=600, initial_ants=300)
    sim = Simulation(cfg, small_map(sources=((150, 96, 6, 40, True),)), seed=6)
    sim.step(50)
    n0 = sim.ants.count
    nx, ny = sim.world.nests[0]
    p = sim.events.spawn_anteater(nx + 15, ny)
    assert p == 0 and sim.events.pred_alive[0] and sim.events.n_pred_alive == 1
    start = sim.events.pred_pos[0].copy()
    saw_alert = False
    for _ in range(400):
        sim.step()
        saw_alert |= bool((to_numpy(sim.ants.state[:sim.ants.n_hi]) == ALERT).any())
    A = sim.ants
    eaten = int((to_numpy(A.death_cause[:A.n_hi]) == DEATH_PREDATOR).sum())
    assert eaten > 0 and sim.ants.count < n0 + sim.colonies[0].born_total
    assert saw_alert
    assert float(to_numpy(sim.world.phero[0, ALARM]).sum()) > 0
    assert sim.colonies[0].threat_level() > 0.2              # 위협 수준 T 상승
    assert float(np.hypot(*(sim.events.pred_pos[0] - start))) <= 0.5 * 400 + 1e-3   # 속도 0.5
    assert float(sim.events.pred_damage[0]) >= 0
    sim.step(600)                                            # 체류 시간이 지나면 떠난다
    assert sim.events.n_pred_alive == 0 and not sim.events.pred_alive.any()
    assert any(k == "anteater" for _, k in sim.stats.markers)
    assert_finite(sim)
    # 개미핥기가 떠난 뒤 경계는 풀린다
    sim.step(400)
    assert not (to_numpy(A.state[:A.n_hi])[to_numpy(A.alive[:A.n_hi])] >= ALERT).any()


def test_anteater_flees_when_damaged():
    cfg = make_cfg(anteater_stay=100000, anteater_hp=5.0, anteater_eat_prob=0.0, evolution=False)
    bp = Blueprint(counts=[0, 40, 0], initial_food=0.0)
    bp.gene_mean[SOLDIER, 7] = 1.0
    sim = Simulation(cfg, small_map(sources=()), [bp], seed=2)
    nx, ny = sim.world.nests[0]
    sim.events.spawn_anteater(nx + 8, ny)
    sim.step(300)
    assert float(sim.events.pred_damage[0]) >= 5.0           # 누적 피해가 체력을 넘음
    assert sim.events.pred_state[0] == 1 or not sim.events.pred_alive[0]
    assert float(to_numpy(sim.ants.contribution[:sim.ants.n_hi]).max()) > 0    # 피해 1당 +0.05
    sim.step(600)
    assert sim.events.n_pred_alive == 0


# ---------------------------------------------------------------------------
# (k) 먹이 보존
# ---------------------------------------------------------------------------
def test_food_conservation_no_overdraw():
    cfg = make_cfg(evolution=False, egg_interval=10 ** 9, initial_food=0.0, energy_max=1.0e6,
                   initial_ants=400)
    cfg.hungry_frac = 0.0
    # 먹이원을 둥지 바로 옆에 작게: 여러 마리가 같은 셀에 몰려 동시 수요가 생긴다
    sources = ((75, 96, 2, 1.3, False), (60, 112, 2, 0.6, False))
    sim = Simulation(cfg, small_map(sources=sources, settings={"food_regen": False}), seed=8)
    A = sim.ants
    A.energy[:A.n_hi] = 1.0e6                                # 충전으로 저장고가 줄지 않게
    world = sim.world
    total0 = float(to_numpy(world.food).astype(np.float64).sum())
    picked = 0.0
    for _ in range(600):
        f_before = float(to_numpy(world.food).astype(np.float64).sum())
        sim.step()
        f_after = float(to_numpy(world.food).astype(np.float64).sum())
        got = float(to_numpy(A.carrying[sim.pickups_idx]).astype(np.float64).sum()) if int(sim.pickups_idx.size) else 0.0
        assert f_before - f_after == pytest.approx(got, abs=1e-4)     # 집은 양 = 줄어든 양
        picked += got
        assert float(to_numpy(world.food).min()) >= 0.0               # 초과 인출 없음
        assert float(to_numpy(A.carrying[:A.n_hi]).max()) <= 1.0 + 1e-6
    col = sim.colonies[0]
    carrying = float(to_numpy(A.carrying[:A.n_hi]).astype(np.float64).sum())
    assert picked > 5.0
    assert col.deaths == 0
    assert f_after + carrying + col.delivered_total == pytest.approx(total0, abs=1e-3)
    assert col.storage == pytest.approx(col.delivered_total, abs=1e-3)


def test_infinite_source_never_depletes():
    cfg = make_cfg(evolution=False)
    sim = Simulation(cfg, small_map(sources=((75, 96, 3, 30, True),), settings={"food_regen": False}), seed=1)
    f0 = to_numpy(sim.world.food).copy()
    sim.step(600)
    assert sim.colonies[0].delivered_total > 20
    assert np.array_equal(to_numpy(sim.world.food)[f0 > 0], f0[f0 > 0])
    assert all(s["alive"] for s in sim.world.sources)


# ---------------------------------------------------------------------------
# (l) 설계도 예산
# ---------------------------------------------------------------------------
def test_blueprint_budget_and_roundtrip(tmp_path):
    cfg = Config()
    bp = Blueprint(counts=[50, 10, 10], initial_food=110.0)
    assert bp.production_cost() == pytest.approx(50 * 5 + 10 * 10 + 10 * 4)
    assert bp.total_cost() == pytest.approx(500.0) and bp.is_within_budget(cfg)
    bp.initial_food = 111.0
    assert not bp.is_within_budget(cfg)
    big = Blueprint(counts=[20, 5, 0], initial_food=0.0)
    big.gene_mean[:, 6] = 2.0                                # 체격 2 → 생산비 2배
    assert big.production_cost() == pytest.approx(2 * (20 * 5 + 5 * 10))
    d = bp.to_dict()
    assert d["format"] == "ant_kingdom.blueprint" and set(d["castes"]) == {"worker", "soldier", "scout"}
    back = Blueprint.from_dict(d)
    assert back.counts == bp.counts and np.allclose(back.gene_mean, bp.gene_mean)
    assert back.to_dict() == d
    bp.save(tmp_path / "bp.json")
    assert Blueprint.load(tmp_path / "bp.json").to_dict() == d
    for name in ("basic", "swarm", "elite"):
        p = Blueprint.load(name)
        assert p.is_within_budget(cfg), name
    default = Blueprint.default(cfg)
    assert default.counts == [cfg.initial_ants, 0, 0] and default.initial_food == cfg.initial_food


# ---------------------------------------------------------------------------
# 1단계 행동·API
# ---------------------------------------------------------------------------
def test_foraging_loop_and_trip_events():
    cfg = make_cfg(evolution=False, egg_interval=10 ** 9)   # 산란 없음 → 일개미(속도 1.0)만
    sim = Simulation(cfg, small_map(sources=((110, 96, 5, 30, True),), settings={"food_regen": False}), seed=2)
    trips = []
    pickups = 0
    for _ in range(1200):
        sim.step()
        pickups += int(sim.pickups_idx.size)
        if int(sim.deliveries_idx.size):
            assert sim.deliveries_idx.shape == sim.deliveries_trip.shape
            trips.extend(to_numpy(sim.deliveries_trip).tolist())
    col = sim.colonies[0]
    assert len(trips) > 100 and pickups >= len(trips)
    assert col.delivered_total == pytest.approx(len(trips), abs=1e-3)
    ideal = 2 * (50 - cfg.nest_radius - 5)
    assert min(trips) >= ideal - 6                           # 이론 최단보다 빠를 수는 없다(셀 가장자리 오차만)
    assert np.median(trips[-100:]) <= 1.5 * ideal            # 길이 생겨 왕복이 짧아졌다
    assert float(to_numpy(sim.world.phero[0, FOOD]).max()) > 1.0
    assert sim.colonies[0].food_shortage() < 1.0


def test_walls_block_movement_and_painting():
    shapes = [{"type": "rect", "x": 100, "y": 0, "w": 4, "h": 192, "value": WALL}]
    sim = Simulation(make_cfg(), small_map(shapes=shapes, sources=((180, 96, 5, 30, False),)), seed=3)
    sim.step(600)
    A = sim.ants
    x = to_numpy(A.pos[:A.n_hi, 0])[to_numpy(A.alive[:A.n_hi])]
    assert (x < 100).all()                                   # 벽을 넘지 못한다
    assert sim.colonies[0].delivered_total == 0
    blocked = to_numpy(sim.world.blocked)
    cx = to_numpy(A.pos[:A.n_hi]).astype(int)
    assert not blocked[cx[:, 1], cx[:, 0]].any()
    # 그리기 API
    w = sim.world
    v = w.terrain_version
    w.paint_terrain(50, 96, 4, WALL)
    assert w.terrain_version > v and not w.is_free(50, 96) and w.is_free(50, 110)
    assert float(to_numpy(w.phero)[:, :, 96, 50].max()) == 0.0
    w.paint_food(30, 30, 3, 12.0)
    assert float(w.food[30, 30]) == 12.0
    w.erase_pheromone(60, 96, 10)
    assert float(to_numpy(w.phero)[:, :, 96, 60].max()) == 0.0
    sid = w.add_food_source(200, 150, 4, 20.0)
    assert int(w.source_id[150, 200]) == sid and float(w.food[150, 200]) == 20.0
    sim.step(200)                                            # 벽 위에 서 있던 개미도 빠져나오고 예외가 없다
    assert_finite(sim)


def test_query_api():
    sim = Simulation(make_cfg(), small_map(), seed=1)
    sim.step(50)
    nx, ny = sim.world.nests[0]
    slot = sim.nearest_ant(nx, ny, 50.0)
    assert slot >= 0
    info = sim.ant_info(slot)
    for key in ("uid", "alive", "colony", "caste", "state", "energy", "hp", "max_hp", "age", "lifespan",
                "contribution", "genes", "carrying", "pos", "death_cause", "death_t"):
        assert key in info
    assert info["alive"] and len(info["genes"]) == 8
    assert sim.nearest_ant(-500, -500, 1.0) == -1
    mean, std = sim.colony_gene_stats(0)
    assert mean.shape == (8,) and std.shape == (8,)
    vals = sim.gene_values(0, 0)
    assert vals.shape == (sim.ants.count,)
    sim.place_nest(0, 100, 100)
    assert sim.world.nests[0] == (100.0, 100.0) and sim.colonies[0].nest == (100.0, 100.0)
    sim.step(50)
    assert_finite(sim)
    names = ["pop_worker", "pop_soldier", "pop_scout", "pop_total", "storage", "income_rate",
             "gene_mean/speed/worker", "gene_std/aggression/all"]
    sim.step(100)
    for nm in names:
        t, v = sim.stats.series(nm)
        assert len(t) == len(v) >= 1 and np.isfinite(v).all()


def test_stats_compaction_keeps_memory_bounded():
    from ant_kingdom.stats import EventLog, Stats

    sim = Simulation(make_cfg(initial_ants=10), small_map(sources=()), seed=1)
    st = Stats(1, max_points=64)
    for i in range(1000):
        sim.tick = (i + 1) * 100
        st.record(sim)
    assert st.n <= 64 and st.stride >= 16
    t, v = st.series("pop_total")
    assert len(t) == st.n and (np.diff(t) > 0).all() and t[-1] <= 100000
    log = EventLog(max_entries=50)
    for i in range(500):
        log.add(i, f"e{i}")
    assert len(log.entries) == 50 and log.entries[-1]["text"] == "e499"


# ---------------------------------------------------------------------------
# 2·3단계 행동 세부
# ---------------------------------------------------------------------------
def _alive(sim, name):
    A = sim.ants
    n = A.n_hi
    return to_numpy(getattr(A, name)[:n])[to_numpy(A.alive[:n])]


def test_soldiers_patrol_within_guard_radius():
    cfg = make_cfg(evolution=False, egg_interval=10 ** 9)
    bp = Blueprint(counts=[0, 40, 0], initial_food=0.0, guard_radius=30, raid=0.0)
    sim = Simulation(cfg, small_map(sources=()), [bp], seed=3)
    nx, ny = sim.world.nests[0]
    far = 0.0
    for t in range(700):
        sim.step()
        if t >= 100:
            pos = _alive(sim, "pos")
            far = max(far, float(np.hypot(pos[:, 0] - nx, pos[:, 1] - ny).max()))
    assert 20.0 < far <= 30.0 + 15.0                         # 순찰은 하되 경비 반경 근처에서 되돌아온다
    assert sim.ants.count == 40 and not to_numpy(sim.ants.raider[:40]).any()
    assert float(to_numpy(sim.ants.carrying[:40]).max()) == 0.0


def test_hungry_ants_return_and_recharge_from_storage():
    cfg = make_cfg(evolution=False, egg_interval=10 ** 9, initial_ants=50, initial_food=200.0)
    sim = Simulation(cfg, small_map(sources=()), seed=2)
    sim.step(60)                                             # 둥지 밖으로 흩어진다
    A = sim.ants
    A.energy[:A.n_hi] = 20.0                                 # 30% 미만
    s0 = sim.colonies[0].storage
    sim.step(4)
    assert int((_alive(sim, "state") == 2).sum()) >= 40      # 배고픔 상태로 귀환 시작
    sim.step(500)
    en = _alive(sim, "energy")
    assert (en > 80.0).mean() > 0.9                          # 둥지에서 충전했다
    used = s0 - sim.colonies[0].storage
    assert 50 * 0.75 * 80 / 50 < used < 50 * 2.5 * 80 / 50   # 부족분/50 만큼 저장고 차감 (재충전 포함 여유)
    # 저장고가 비어 있으면 배고픔으로 바꾸지 않는다 (굶어 죽을 때까지 찾는다)
    sim2 = Simulation(make_cfg(evolution=False, egg_interval=10 ** 9, initial_ants=30, initial_food=0.0),
                      small_map(sources=()), seed=2)
    sim2.step(40)
    sim2.ants.energy[:30] = 5.0
    sim2.step(8)
    assert int((_alive(sim2, "state") == 2).sum()) == 0
    sim2.step(300)                                           # 에너지 0 → 굶어 죽음, 시체는 먹이 0.5
    assert sim2.ants.count == 0 and sim2.colonies[0].deaths == 30
    assert (to_numpy(sim2.ants.death_cause[:30]) == 1).all()
    # 시체는 먹이 0.5 (살아 있던 개미가 주워 둥지에 넣은 것까지 합치면 보존)
    assert float(to_numpy(sim2.world.food).sum()) + sim2.colonies[0].storage == pytest.approx(
        30 * cfg.corpse_food, abs=1e-3)


def test_lost_searchers_go_home():
    cfg = make_cfg(evolution=False, egg_interval=10 ** 9, initial_ants=60, lost_ticks=100, stagger_start=False)
    sim = Simulation(cfg, small_map(sources=()), seed=4)
    seen_hungry = 0
    for _ in range(700):
        sim.step()
        seen_hungry = max(seen_hungry, int((_alive(sim, "state") == 2).sum()))
    assert seen_hungry >= 20                                 # 100 tick 넘게 못 찾으면 길 잃음 → 귀환
    since = sim.tick - _alive(sim, "trip_start_t")
    assert float(np.median(since)) < 350                     # 둥지에 다녀와 다시 출발했다


def test_death_by_age_leaves_corpse():
    cfg = make_cfg(evolution=False, egg_interval=10 ** 9, initial_ants=40, lifespan=40)
    sim = Simulation(cfg, small_map(sources=()), seed=1)
    sim.step(60)
    col = sim.colonies[0]
    assert sim.ants.count == 0 and col.deaths == 40 and int(col.counts.sum()) == 0
    assert (to_numpy(sim.ants.death_cause[:40]) == 2).all()
    # 시체 하나 = 먹이 0.5. 일부는 다른 개미가 주워 저장고에 넣었을 수 있다 → 합은 보존
    assert float(to_numpy(sim.world.food).sum()) + col.delivered_total == pytest.approx(
        40 * cfg.corpse_food, abs=1e-3)
    assert float(to_numpy(sim.world.food).sum()) >= 30 * cfg.corpse_food
    assert col.alive_cost == 0.0 and col.score() == pytest.approx(col.storage)
    sim.step(100)                                            # 개미가 없어도 계속 돈다
    assert any(e["kind"] == "extinct" for e in sim.log.entries) or col.storage >= 2.0


def test_mud_halves_speed():
    from ant_kingdom.config import MUD

    shapes = [{"type": "rect", "x": 0, "y": 0, "w": 256, "h": 192, "value": MUD}]
    cfg = make_cfg(evolution=False, egg_interval=10 ** 9, initial_ants=50)
    sim = Simulation(cfg, small_map(shapes=shapes, sources=()), seed=1)
    assert sim.world.has_mud
    p0 = to_numpy(sim.ants.pos[:50]).copy()
    sim.step(1)
    d = np.hypot(*(to_numpy(sim.ants.pos[:50]) - p0).T)
    assert np.allclose(d, cfg.mud_speed * 1.0, atol=1e-4)
    plain = Simulation(cfg, small_map(sources=()), seed=1)
    p0 = to_numpy(plain.ants.pos[:50]).copy()
    plain.step(1)
    assert np.allclose(np.hypot(*(to_numpy(plain.ants.pos[:50]) - p0).T), 1.0, atol=1e-4)


def test_food_shortage_shifts_caste_ratio_to_scouts():
    cfg = make_cfg(evolution=False, egg_interval=10 ** 9, initial_ants=40)
    sim = Simulation(cfg, small_map(sources=()), seed=1)
    sim.step(300)
    col = sim.colonies[0]
    assert col.food_shortage() == pytest.approx(1.0)         # 들어오는 먹이 0, 소비만 있음
    assert col.threat_level() == 0.0
    p = col.caste_probs()
    base = col.caste_probs(T=0.0, S=0.0)
    assert p[SCOUT] > base[SCOUT] and p[WORKER] < base[WORKER]


def test_scout_discovery_bonus():
    cfg = make_cfg(evolution=False, egg_interval=10 ** 9)
    bp = Blueprint(counts=[0, 0, 60], initial_food=0.0)
    sim = Simulation(cfg, small_map(sources=((100, 96, 4, 30, False),), settings={"food_regen": False}),
                     [bp], seed=5)
    A = sim.ants
    saw_double = False
    best = 0.0
    for _ in range(400):
        sim.step()
        if int(sim.pickups_idx.size):
            saw_double |= bool((to_numpy(A.dep_mult[sim.pickups_idx]) == 2.0).any())
            best = max(best, float(to_numpy(A.contribution[sim.pickups_idx]).max()))
    assert saw_double                                        # 정찰이 새 먹이원을 발견 → 귀환 중 FOOD 분비 ×2
    assert best >= cfg.contrib_discovery * 0.9               # 첫 발견 기여도 +2
    assert any("발견" in e["text"] for e in sim.log.entries)
    assert sim.world.sources[0]["found"]
    # 전달하고 나면 배수는 1 로 돌아간다
    idle = to_numpy(A.carrying[:A.n_hi]) == 0
    assert (to_numpy(A.dep_mult[:A.n_hi])[idle] == 1.0).all()


def test_battle_blueprint_without_evolution_samples_from_blueprint():
    cfg = make_cfg(battle_time_limit=10 ** 9, hatch_time=20)
    a = Blueprint(name="A", counts=[30, 0, 0], initial_food=300.0, evolve=False, rule_mode="fixed", fixed=(1, 0, 0))
    a.gene_std[WORKER, :] = 0.0                              # 표준편차 0 → 자식도 평균 그대로
    b = Blueprint(name="B", counts=[30, 0, 0], initial_food=300.0, evolve=True, rule_mode="fixed", fixed=(1, 0, 0))
    b.gene_std[WORKER, :] = 0.0
    sim = Simulation(cfg, _battle_map(), [a, b], mode="battle", seed=2)
    sim.step(400)
    A = sim.ants
    n = A.n_hi
    alive = to_numpy(A.alive[:n])
    col = to_numpy(A.colony[:n])
    g = to_numpy(A.genes[:n])
    assert sim.colonies[0].born_total > 20 and sim.colonies[1].born_total > 20
    ga = g[alive & (col == 0)]
    gb = g[alive & (col == 1)]
    assert np.allclose(ga, a.gene_mean[WORKER])              # 선택·돌연변이 없음
    assert not np.allclose(gb, b.gene_mean[WORKER])          # 진화 켠 쪽은 돌연변이로 퍼진다


def test_egg_reserve_keeps_food_per_ant():
    """산란 비축(egg_reserve): 살아 있는 개미 1마리당 그만큼은 저장고에 남기고 그 위로만 알을 낳는다."""
    cfg = make_cfg(initial_ants=40, initial_food=0.0, egg_reserve=1.0)
    sim = Simulation(cfg, small_map(sources=()), seed=4)
    col = sim.colonies[0]
    n = int(col.counts.sum())
    col.storage = n * 1.0 + 1.0                      # 비축분 + 1: 가장 싼 알(일개미 × body 최소)보다는 많지만 비축을 넘지 못함
    assert col.lay_egg(sim) is False and col.storage == pytest.approx(n + 1.0)
    col.storage = n * 1.0 + 100.0                    # 비축분 위로 충분 → 낳고, 저장고는 비축분 밑으로 내려가지 않는다
    assert col.lay_egg(sim) is True and col.storage >= n * 1.0
    cfg0 = make_cfg(initial_ants=40, initial_food=0.0, egg_reserve=0.0)
    sim0 = Simulation(cfg0, small_map(sources=()), seed=4)
    sim0.colonies[0].storage = 40.0                  # 비축 없음(명세 그대로): 알 값만 있으면 낳는다
    assert sim0.colonies[0].lay_egg(sim0) is True


def test_challenge_maps_disable_egg_reserve():
    """기본값과 과제 맵 모두 egg_reserve 0 (명세 5장 그대로: 알 비용 이상이면 산란)."""
    from ant_kingdom import mapio
    for stem in ("open_field", "double_bridge", "double_bridge_late", "maze_easy", "maze_normal", "maze_hard"):
        d = mapio.load_map(stem)
        assert d["settings"].get("egg_reserve") == 0.0
        sim = Simulation(make_cfg(initial_ants=10), d, mode="challenge", seed=1)
        assert sim.cfg.egg_reserve == 0.0
    assert Config().egg_reserve == 0.0


# ---------------------------------------------------------------------------
# 시체 먹이 표시 (회귀: 흩어진 시체 먹이로 가는 헛길 때문에 군집이 굶어 멸종하던 순환)
# ---------------------------------------------------------------------------
def _put(sim, slot, x, y):
    from ant_kingdom.world import PAD
    A = sim.ants
    A.pos[slot, 0] = x
    A.pos[slot, 1] = y
    A.pcell[slot] = (int(y) + PAD) * sim.world.Wp + int(x) + PAD


def _pick_at(sim, slot, x, y):
    """개미 slot 을 (x, y) 에 놓고 그 tick 의 '먹이 집기'만 돌린다."""
    from ant_kingdom import ants as ants_mod
    from ant_kingdom.config import SEARCH
    A = sim.ants
    _put(sim, slot, x, y)
    A.state[slot] = SEARCH
    A.carrying[slot] = 0.0
    sim.world.ensure_food_index()
    sim._near_food_idx = np.asarray([slot], dtype=np.intp)
    sim._nest_cand = None
    sim.tick += 1
    ants_mod.interact(sim)


def test_corpse_food_marked_not_discovery_and_weak_trail():
    from ant_kingdom.world import CORPSE_SOURCE
    cfg = make_cfg(evolution=False, egg_interval=10 ** 9, initial_ants=40)
    assert cfg.corpse_trail == 0.0
    sim = Simulation(cfg, small_map(sources=((150, 96, 5, 30, False),)), seed=2)
    A, w = sim.ants, sim.world
    _put(sim, 0, 100.5, 40.5)                                 # 먹이원 밖
    _put(sim, 1, 150.5, 96.5)                                 # 먹이원 0 한가운데
    sim.kill_ants(np.asarray([0, 1], dtype=np.intp), DEATH_PREDATOR)
    sid = to_numpy(w.source_id)
    assert int(sid[40, 100]) == CORPSE_SOURCE and int(sid[96, 150]) == 0      # 먹이원 셀은 그대로
    assert float(to_numpy(w.food)[40, 100]) == pytest.approx(cfg.corpse_food)
    # 시체 먹이를 주우면: 발견 아님, 기여도 없음, FOOD 분비 배수 = corpse_trail
    _pick_at(sim, 2, 100.5, 40.5)
    assert float(A.carrying[2]) > 0 and not bool(A.discovered[2])
    assert float(A.dep_mult[2]) == pytest.approx(cfg.corpse_trail) and float(A.contribution[2]) == 0.0
    assert list(to_numpy(sim.pickups_src)) == [CORPSE_SOURCE]
    # 먹이원(FOOD 페로몬 없음)에서 주우면 첫 발견, 분비 배수 1 (정찰이면 2)
    _pick_at(sim, 3, 151.5, 96.5)
    assert bool(A.discovered[3]) and float(A.dep_mult[3]) >= 1.0
    assert list(to_numpy(sim.pickups_src)) == [0]
    # 붓으로 먹이를 칠하면 더 이상 시체 먹이가 아니다
    w.paint_food(100, 40, 0, 3.0)
    assert int(to_numpy(w.source_id)[40, 100]) == -1


def test_corpse_trail_one_still_supported():
    """corpse_trail = 1 이면 시체 먹이도 먹이원과 같은 세기의 길을 남긴다 (설정으로 되돌릴 수 있다)."""
    cfg = make_cfg(evolution=False, egg_interval=10 ** 9, initial_ants=40, corpse_trail=1.0)
    sim = Simulation(cfg, small_map(sources=()), seed=2)
    _put(sim, 0, 100.5, 40.5)
    sim.kill_ants(np.asarray([0], dtype=np.intp), DEATH_PREDATOR)
    _pick_at(sim, 1, 100.5, 40.5)
    assert float(sim.ants.dep_mult[1]) == pytest.approx(1.0) and not bool(sim.ants.discovered[1])


# ---------------------------------------------------------------------------
# 좌우 대칭 (UI "좌우 대칭" 버튼이 쓰는 World.mirror_left_to_right)
# ---------------------------------------------------------------------------
def test_world_mirror_rebuilds_food_sources():
    srcs = ((50, 40, 4, 30, False), (127.5, 96, 6, 40, False), (200, 150, 5, 30, True))
    sim = Simulation(make_cfg(initial_ants=10), small_map(sources=srcs), seed=1)
    w = sim.world
    w.mirror_left_to_right()
    sid = to_numpy(w.source_id)
    food = to_numpy(w.food)
    assert np.array_equal(to_numpy(w.terrain), to_numpy(w.terrain)[:, ::-1])
    assert np.array_equal(food, food[:, ::-1])
    # 오른쪽 먹이원(200, 150)은 없어지고 왼쪽 (50, 40) 의 거울 (205, 40) 이 새로 생긴다. 축 위 먹이원은 하나.
    xs = sorted((s["x"], s["y"]) for s in w.sources)
    assert xs == [(50.0, 40.0), (127.5, 96.0), (205.0, 40.0)]
    for i, s in enumerate(w.sources):
        cells = np.argwhere(sid == i)
        assert len(cells) > 0
        cy, cx = cells.mean(axis=0)
        assert abs(cx - s["x"]) < 1.0 and abs(cy - s["y"]) < 1.0, (i, s, cx, cy)
    # 번호표도 거울상: 왼쪽 먹이원 셀의 거울 셀은 거울 먹이원 번호
    left = [i for i, s in enumerate(w.sources) if s["x"] == 50.0][0]
    right = [i for i, s in enumerate(w.sources) if s["x"] == 205.0][0]
    assert np.array_equal(sid == left, (sid == right)[:, ::-1])
    assert not w.sources[right]["infinite"]
    assert (sid < len(w.sources)).all()
    sim.step(20)                                             # 고친 목록으로 계속 돈다
    assert_finite(sim)


def test_mirror_nest_uses_continuous_coordinates():
    from ant_kingdom import mapio
    assert mapio.mirror_nest_x(70, 512) == 442.0              # 개미 좌표 x ∈ [0, W) 의 거울
    assert mapio.mirror_x(70, 512) == 441                     # 셀 인덱스 거울 (지형·먹이)
    b = mapio.blank_map(512, 384, kind="battle")
    assert b["nests"][0]["x"] + b["nests"][1]["x"] == 512


def test_battle_discovery_logged_per_colony():
    """대전 로그: 먹이원 발견은 군집마다 따로, 군집 이름과 colony 번호를 단다."""
    from ant_kingdom.world import PAD
    sim = Simulation(make_cfg(), mode="battle", seed=2)
    A, w = sim.ants, sim.world
    assert w.sources
    s0 = w.sources[0]
    cell = (int(s0["y"]) + PAD) * w.Wp + int(s0["x"]) + PAD
    col = to_numpy(A.colony[:A.n_hi])
    a = int(np.flatnonzero(col == 0)[0])
    b = int(np.flatnonzero(col == 1)[0])
    n0 = len(sim.log.entries)
    pick = np.asarray([a, b], dtype=np.intp)
    cells = np.asarray([cell, cell], dtype=np.intp)
    disc = np.asarray([True, True])
    sim._on_pickups(pick, cells, disc, np.ones(2, dtype=np.float32))
    new = [e for e in sim.log.entries[n0:] if e["kind"] == "food"]
    assert sorted(e["colony"] for e in new) == [0, 1]
    for e in new:
        assert sim.colonies[e["colony"]].name in e["text"]
    snap = sim.snapshot()
    sim._on_pickups(pick, cells, disc, np.ones(2, dtype=np.float32))      # 이미 발견 → 다시 남기지 않음
    assert len([e for e in sim.log.entries[n0:] if e["kind"] == "food"]) == 2
    assert w.sources[0]["found_by"] == [0, 1]
    sim.restore(snap)
    assert sim.world.sources[0]["found_by"] == [0, 1]
