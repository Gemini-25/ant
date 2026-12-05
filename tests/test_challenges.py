"""도전 과제 러너·기록 테스트 (명세 10장, 짧은 시나리오).

경로 안정 판정·단계 전이는 합성 데이터(가짜 운반 왕복, 손으로 옮긴 개미)로 확인하고,
``run_challenge`` 는 실제 프리셋에서 짧게 돌린다.
실행: 저장소 루트에서 ``python -m pytest tests/test_challenges.py -q``
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ant_kingdom import challenges as ch  # noqa: E402
from ant_kingdom import mapio  # noqa: E402
from ant_kingdom.backend import to_numpy  # noqa: E402
from ant_kingdom.challenges import (  # noqa: E402
    CHALLENGE_LABELS, CHALLENGE_TYPES, ChallengeRunner, load_records, run_challenge, save_record,
)
from ant_kingdom.config import EMPTY, WALL, Config  # noqa: E402
from ant_kingdom.sim import Simulation  # noqa: E402
from ant_kingdom.world import PAD  # noqa: E402


# ---------------------------------------------------------------------------
# 도우미
# ---------------------------------------------------------------------------
def make_cfg(**over):
    cfg = Config()
    cfg.max_ants = 6000
    cfg.snapshot_interval = 0
    cfg.evolution = False
    cfg.initial_ants = 60
    cfg.update(over)
    return cfg


def line_map(challenge=None, w=128, h=96):
    """둥지 (20, 48) — 무한 먹이 (100, 48) r3 인 작은 평지."""
    d = {
        "format": "ant_kingdom.map", "version": 1, "name": "직선", "kind": "challenge" if challenge else "ecosystem",
        "width": w, "height": h, "terrain_shapes": [],
        "nests": [{"x": 20, "y": 48}],
        "food_sources": [{"x": 100, "y": 48, "r": 3, "amount": 30, "infinite": True}],
        "settings": {"food_regen": False},
    }
    if challenge:
        d["challenge"] = challenge
    return d


def feed(sim, runner, trips, tick=None, from_source=True):
    """합성 운반: sim.tick 을 한 칸 올리고(또는 tick 으로 정하고) 그 tick 의 운반 왕복을 넣은 뒤 러너를 부른다.

    운반은 모두 슬롯 0 개미가 한 것으로 치고, ``from_source`` 면 먹이원에서 집은 먹이로 표시해 둔다.
    """
    sim.tick = sim.tick + 1 if tick is None else int(tick)
    runner._pick_ok[0] = bool(from_source)
    runner._pick_uid[0] = sim.ants.uid[0]
    sim.deliveries_trip = np.asarray(trips, dtype=np.int32)
    sim.deliveries_idx = np.zeros(len(trips), dtype=np.intp)
    runner(sim)
    sim.deliveries_trip = np.zeros(0, dtype=np.int32)
    sim.deliveries_idx = np.zeros(0, dtype=np.intp)


def put(sim, slot, x, y, alive=True):
    """개미 한 마리를 (x, y) 로 옮긴다 (셀 색인 pcell 도 맞춘다)."""
    A = sim.ants
    A.pos[slot, 0] = x
    A.pos[slot, 1] = y
    A.pcell[slot] = (int(y) + PAD) * sim.world.Wp + int(x) + PAD
    A.alive[slot] = alive


def tick(sim, runner, n=1):
    for _ in range(n):
        sim.tick += 1
        runner(sim)


def park_all(sim):
    """모든 개미를 둥지 한가운데로 (다리 구역 밖)."""
    A = sim.ants
    nx, ny = sim.world.nests[0]
    for s in range(A.n_hi):
        put(sim, s, nx, ny, alive=bool(A.alive[s]))


# ---------------------------------------------------------------------------
# 기본 형식
# ---------------------------------------------------------------------------
def test_constants_and_default_ctype():
    assert CHALLENGE_TYPES == ("path", "double_bridge", "double_bridge_late", "maze", "detour")
    assert set(CHALLENGE_LABELS) == set(CHALLENGE_TYPES)
    sim = Simulation(make_cfg(), line_map(), mode="challenge", seed=1)
    r = ChallengeRunner(sim)
    assert r.ctype == "path" and r.phase == "forming" and r in sim.callbacks
    r.detach()
    assert r not in sim.callbacks
    r.detach()                                               # 두 번 떼어도 괜찮다
    sim2 = Simulation(make_cfg(), "open_field", mode="challenge", seed=1)
    r2 = ChallengeRunner(sim2)
    assert r2.ctype == "detour"                              # 맵의 challenge.type
    with pytest.raises(ValueError):
        ChallengeRunner(sim2, "nope")
    with pytest.raises(ValueError):                          # 다리 구역이 없는 맵에 이중 다리 과제
        ChallengeRunner(sim2, "double_bridge")


def test_best_round_trip_is_twice_dijkstra():
    md = line_map()
    sim = Simulation(make_cfg(), md, mode="challenge", seed=1)
    r = ChallengeRunner(sim, "path")
    one_way = ch.map_shortest_time(md, nest_radius=sim.cfg.nest_radius)
    assert r.best_round_trip == pytest.approx(2 * one_way, rel=1e-6)
    assert 2 * (80 - 6 - 3) - 2 <= r.best_round_trip <= 2 * (80 - 6 - 3) + 2
    assert r.threshold == pytest.approx(1.3 * r.best_round_trip)
    # 진흙은 2배 비용: 길 전체를 진흙으로 덮으면 이론값이 거의 2배
    md2 = line_map()
    md2["terrain_shapes"] = [{"type": "fill", "value": 3}]
    sim2 = Simulation(make_cfg(), md2, mode="challenge", seed=1)
    r2 = ChallengeRunner(sim2, "path")
    assert r2.best_round_trip == pytest.approx(2 * r.best_round_trip, rel=0.02)


# ---------------------------------------------------------------------------
# 경로 안정 판정 (합성 데이터)
# ---------------------------------------------------------------------------
def test_path_stable_needs_100_trips_under_threshold():
    sim = Simulation(make_cfg(), line_map(), mode="challenge", seed=1)
    r = ChallengeRunner(sim, "path")
    best = r.best_round_trip
    feed(sim, r, [int(best)] * 99, tick=50)
    assert r.trip_count == 99 and r.phase == "forming" and r.stable_tick is None
    feed(sim, r, [int(best)], tick=60)                       # 100번째 운반 → 안정
    assert r.phase == "done" and r.success is True
    assert r.stable_tick == 60 and r.record == 60
    assert r.record_gene_mean is not None and len(r.record_gene_mean) == 8
    assert "성공" in r.status_text
    assert any("경로 안정" in s for _, s in r.events)


def test_path_stable_rolling_window():
    sim = Simulation(make_cfg(), line_map(), mode="challenge", seed=1)
    r = ChallengeRunner(sim, "path")
    best = r.best_round_trip
    feed(sim, r, [int(2 * best)] * 100)                      # 평균 2.0× → 아직
    assert r.phase == "forming" and r.trip_mean == pytest.approx(int(2 * best))
    feed(sim, r, [int(0.7 * best)] * 40)                     # 최근 100 = 60×2.0 + 40×0.7 → 1.48× → 아직
    assert r.phase == "forming"
    feed(sim, r, [int(0.7 * best)] * 20)                     # 40×2.0 + 60×0.7 → 1.22× → 안정
    assert r.phase == "done" and r.success
    assert r.trip_mean <= r.threshold
    ts, tv = r.trip_series()
    assert ts.shape == tv.shape


def test_terrain_change_recomputes_theory():
    sim = Simulation(make_cfg(), line_map(), mode="challenge", seed=1)
    r = ChallengeRunner(sim, "path")
    b0 = r.best_round_trip
    m = mapio.shape_mask({"type": "rect", "x": 58, "y": 30, "w": 4, "h": 36}, 128, 96)
    sim.world.apply_mask_terrain(m, WALL)                    # 밖(UI 붓)에서 지형을 바꿈
    feed(sim, r, [int(b0)] * 100)                            # 이론값을 다시 재기 전에는 판정하지 않는다
    assert r.phase == "forming"
    tick(sim, r, ch.RECALC_DELAY + 1)
    assert r.best_round_trip > b0 + 4
    feed(sim, r, [int(b0)] * 100)
    assert r.phase == "done"


# ---------------------------------------------------------------------------
# 우회
# ---------------------------------------------------------------------------
def test_detour_places_block_and_measures_restabilization():
    block = {"type": "rect", "x": 58, "y": 28, "w": 4, "h": 40}
    sim = Simulation(make_cfg(), line_map({"type": "detour", "block": block}), mode="challenge", seed=1)
    r = ChallengeRunner(sim)
    assert r.ctype == "detour"
    b0 = r.best_round_trip
    feed(sim, r, [int(b0)] * 100, tick=500)                  # 경로 안정 → 벽
    assert r.phase == "blocked" and r.stable_tick == 500 and r.block_tick == 500
    m = mapio.shape_mask(block, 128, 96)
    assert (to_numpy(sim.world.terrain)[m] == WALL).all()
    assert math.isfinite(r.best_round_trip) and r.best_round_trip > b0
    assert r.trip_count == 0                                 # 벽 이후 운반만 센다
    b1 = r.best_round_trip
    feed(sim, r, [600] * 100, tick=700)                      # 벽 전에 출발(700−600 < 500)한 운반 → 무시
    assert r.trip_count == 0 and r.phase == "blocked"
    feed(sim, r, [int(b1)] * 100, tick=1500)                 # 벽 뒤 출발 → 다시 안정
    assert r.phase == "done" and r.success
    assert r.restable_tick == 1500 and r.record == 1000
    assert "우회" in r.status_text


def test_detour_auto_block_keeps_food_reachable_and_frees_ants():
    sim = Simulation(make_cfg(), line_map({"type": "detour"}), mode="challenge", seed=2)
    r = ChallengeRunner(sim)
    b0 = r.best_round_trip
    sim.step(30)                                              # 개미가 둥지 밖으로 흩어지게
    t = sim.tick
    feed(sim, r, [int(b0)] * 100, tick=t)
    assert r.phase == "blocked"
    shape = r.block_shape
    assert shape is not None and shape["type"] == "line"
    blocked = to_numpy(sim.world.blocked)
    assert blocked[mapio.shape_mask(shape, 128, 96) & ~ch.nest_mask(128, 96, 20, 48, 8)].all()
    assert b0 < r.best_round_trip < math.inf                  # 경로 중간을 막았지만 돌아갈 수 있다
    # 벽 위에 개미를 몇 마리 올려 두어도 갇히지 않는다 (코어가 막힌 셀 위 이동을 허용)
    ys, xs = np.nonzero(to_numpy(sim.world.blocked) & mapio.shape_mask(shape, 128, 96))
    A = sim.ants
    alive = np.flatnonzero(to_numpy(A.alive[:A.n_hi]))[:10]
    for k, s in enumerate(alive):
        put(sim, int(s), xs[k * 7 % len(xs)] + 0.5, ys[k * 7 % len(ys)] + 0.5)
    sim.step(200)
    A = sim.ants
    n = A.n_hi
    pc = to_numpy(A.pcell[:n])[to_numpy(A.alive[:n])]
    assert not to_numpy(sim.world._blockflat)[pc].any()


# ---------------------------------------------------------------------------
# 이중 다리: 통과 수 세기, 성공 판정, 늦게 열림
# ---------------------------------------------------------------------------
def _bridge_runner(name="double_bridge", **kw):
    sim = Simulation(make_cfg(), name, mode="challenge", seed=1)
    r = ChallengeRunner(sim, **kw)
    park_all(sim)
    return sim, r


def test_bridge_crossings_counted_only_when_passing_through():
    sim, r = _bridge_runner()
    sx, sy, sw, sh = sim.map_data["challenge"]["short_region"]
    lx, ly, lw, lh = sim.map_data["challenge"]["long_region"]
    ym, yl = sy + sh / 2, ly + lh / 2
    # 개미 0: 짧은 다리를 서→동으로 건넘 / 1: 서쪽으로 들어왔다 서쪽으로 되돌아 나감 /
    # 2: 긴 다리를 동→서로 건넘 / 3: 짧은 다리 안에서 죽음
    path = {
        0: [(sx - 2, ym), (sx + 1, ym), (sx + sw / 2, ym), (sx + sw - 1, ym), (sx + sw + 2, ym)],
        1: [(sx - 2, ym), (sx + 2, ym), (sx + 5, ym), (sx + 1, ym), (sx - 3, ym)],
        2: [(lx + lw + 2, yl), (lx + lw - 1, yl), (lx + lw / 2, yl), (lx + 1, yl), (lx - 2, yl)],
        3: [(sx - 2, ym), (sx + 1, ym), (sx + 10, ym), None, None],
    }
    for step in range(5):
        for s, pts in path.items():
            if pts[step] is None:
                put(sim, s, sx + 10, ym, alive=False)
            else:
                put(sim, s, *pts[step])
        tick(sim, r)
    assert r.short_total == 1 and r.long_total == 1
    assert r.bridge_ratio == pytest.approx(0.5)
    assert r.bridge_window_count == 2
    bt, bv = r.bridge_series()
    assert bt.shape == bv.shape


def _cross_many(sim, r, region, n, start_slot=0):
    """n 마리가 region 을 서→동으로 동시에 건넌다 (5 tick)."""
    x, y, w, h = region
    ym = y + h / 2
    for px in (x - 2, x + 1, x + w / 2, x + w - 1, x + w + 2):
        for s in range(start_slot, start_slot + n):
            put(sim, s, px, ym)
        tick(sim, r)


def test_double_bridge_success_needs_full_window_and_80_percent():
    sim, r = _bridge_runner()
    c = sim.map_data["challenge"]
    _cross_many(sim, r, c["short_region"], 50, 0)            # 창이 아직 다 안 참 (tick < 1,000)
    assert r.short_total == 50 and r.phase == "forming"
    park_all(sim)
    sim.tick = r.start_tick + 1100
    _cross_many(sim, r, c["long_region"], 15, 0)
    park_all(sim)
    assert r.bridge_window_count == 15 and r.bridge_ratio == 0.0   # tick ~5 의 짧은 50 은 1,000 tick 창 밖
    assert r.phase == "forming"
    _cross_many(sim, r, c["short_region"], 60, 0)             # 창 안 짧음 60, 긺 15 → 80%
    assert r.phase == "done" and r.success
    assert r.bridge_ratio == pytest.approx(60 / 75)
    assert r.record == sim.tick - r.start_tick


def test_double_bridge_late_gate_opens_after_stable_and_switch():
    sim, r = _bridge_runner("double_bridge_late")
    assert r.ctype == "double_bridge_late"
    gate = mapio.shape_mask(sim.map_data["challenge"]["gate"], sim.world.W, sim.world.H)
    assert (to_numpy(sim.world.terrain)[gate] == WALL).all()
    b_long = r.best_round_trip
    feed(sim, r, [int(b_long)] * 100, tick=300)              # 긴 다리로 경로 안정 → 문 열림
    assert r.phase == "gate_open" and r.gate_tick == 300 and r.stable_tick == 300
    assert (to_numpy(sim.world.terrain)[gate] == EMPTY).all()
    assert r.best_round_trip < 0.7 * b_long                  # 짧은 다리가 생겨 이론값이 줄었다
    assert "열림" in r.status_text
    park_all(sim)
    sim.tick = 300 + 1000
    _cross_many(sim, r, sim.map_data["challenge"]["short_region"], 50, 0)
    assert r.phase == "done" and r.success
    assert r.record == sim.tick - 300


def test_double_bridge_late_switch_failure():
    sim, r = _bridge_runner("double_bridge_late", switch_limit=40)
    feed(sim, r, [int(r.best_round_trip)] * 100, tick=10)
    assert r.phase == "gate_open"
    park_all(sim)
    _cross_many(sim, r, sim.map_data["challenge"]["long_region"], 5, 0)
    tick(sim, r, 40)
    assert r.phase == "done" and r.success is False
    assert "전환 실패" in r.status_text and "0%" in r.status_text


def test_rewind_without_runner_state_restarts_and_invalidates():
    cfg = make_cfg()
    sim = Simulation(cfg, line_map(), mode="challenge", seed=3)
    r = ChallengeRunner(sim, "path")
    sim.step(20)
    snap = sim.snapshot()                                    # 손으로 찍은 스냅샷 → 러너 사본 없음
    feed(sim, r, [int(r.best_round_trip)] * 100, tick=200)
    assert r.phase == "done" and not r.record_invalid
    sim.restore(snap)                                        # tick 20 으로 되돌림
    sim.step(1)
    assert r.phase == "forming" and r.record is None and r.start_tick == 21
    assert r.record_invalid and "기록 저장 안 함" in r.status_text
    feed(sim, r, [int(r.best_round_trip)] * 100, tick=300)
    assert r.success and r.save_record(path=os.devnull + "_x") is False     # 이어 받은 측정은 저장하지 않음


def test_rewind_to_auto_snapshot_restores_runner_state():
    """자동 스냅샷으로 되돌리면 그 시점 러너 상태로 돌아가 원래 실행과 같은 기록을 낸다."""
    cfg = make_cfg(snapshot_interval=100, initial_ants=80)
    md = line_map({"type": "double_bridge_late", "short_region": [40, 40, 10, 10],
                   "long_region": [40, 70, 10, 10], "gate": {"type": "rect", "x": 60, "y": 20, "w": 4, "h": 10}})
    sim = Simulation(cfg, md, mode="challenge", seed=5)
    r = ChallengeRunner(sim)
    sim.step(350)
    snaps = [t for t, _ in sim.snapshots]
    assert snaps == [100, 200, 300] and set(r._snaps) == {100, 200, 300}
    state_350 = r.get_state()
    hash_350 = sim.state_hash()
    json.dumps(state_350)
    sim.rewind(1)                                            # tick 200
    r.on_restore()
    assert r._last_tick == 200 and not r.record_invalid
    sim.step(150)                                            # 같은 시드 → 같은 길을 다시 간다
    assert sim.state_hash() == hash_350
    assert r.get_state() == state_350
    # 문이 열린 뒤 저장 → 새 러너를 상태로 복원해도 지형을 바꾸지 않는다
    r._open_gate(sim.tick)
    gate = mapio.shape_mask(md["challenge"]["gate"], 128, 96)
    st = r.get_state()
    r.detach()
    r2 = ChallengeRunner.from_state(sim, st)
    assert r2.phase == "gate_open" and (to_numpy(sim.world.terrain)[gate] == EMPTY).all()
    assert r2.ctype == "double_bridge_late" and not r2.record_invalid


def test_runner_attached_mid_run_does_not_touch_terrain():
    """불러온(진행 중인) 시뮬레이션에 상태 없이 붙인 러너: 열린 문을 닫지 않고, 기록은 저장하지 않는다."""
    md = line_map({"type": "double_bridge_late", "short_region": [40, 40, 10, 10],
                   "long_region": [40, 70, 10, 10], "gate": {"type": "rect", "x": 60, "y": 20, "w": 4, "h": 10}})
    sim = Simulation(make_cfg(), md, mode="challenge", seed=1)
    gate = mapio.shape_mask(md["challenge"]["gate"], 128, 96)
    sim.step(5)
    sim.world.apply_mask_terrain(gate, EMPTY)                # 문이 열린 상태
    r = ChallengeRunner(sim)
    assert (to_numpy(sim.world.terrain)[gate] == EMPTY).all()
    assert r.phase == "gate_open" and r.record_invalid


def test_finish_marks_timeout_failure():
    sim = Simulation(make_cfg(), line_map(), mode="challenge", seed=1)
    r = ChallengeRunner(sim, "maze")
    r.finish()
    assert r.phase == "done" and r.success is False and "시간 초과" in r.status_text
    s = r.summary()
    json.dumps(s)                                            # JSON 으로 쓸 수 있어야 한다
    assert s["ctype"] == "maze" and s["success"] is False


# ---------------------------------------------------------------------------
# 기록
# ---------------------------------------------------------------------------
def test_records_save_load_and_best_only(tmp_path, monkeypatch):
    p = tmp_path / "rec" / "records.json"
    assert load_records(p) == {}
    g = [1.0, 0.6, 0.2, 1.0, 6.0, 35.0, 1.0, 0.3]
    assert save_record("open_field", "path", 2500, g, False, path=p) is True
    assert save_record("open_field", "path", 2600, g, False, path=p) is False     # 더 느림 → 갱신 안 함
    assert load_records(p)["open_field"]["path"]["record"] == 2500
    g2 = [1.1] * 8
    assert save_record("open_field", "path", 2100, g2, True, path=p) is True
    e = load_records(p)["open_field"]["path"]
    assert e["record"] == 2100 and e["gene_mean"] == pytest.approx(g2) and e["evolution"] is True
    assert e["modes"]["noevo"]["record"] == 2500 and e["modes"]["evo"]["record"] == 2100
    assert save_record("open_field", "detour", 900, g, False, path=p) is True     # 과제가 다르면 따로
    assert set(load_records(p)["open_field"]) == {"path", "detour"}
    # 깨진 파일 → 빈 기록으로 보고 덮어쓴다
    p.write_text("{not json", encoding="utf-8")
    assert load_records(p) == {}
    assert save_record("maze_easy", "maze", 9000, g, False, path=p) is True
    # 기본 경로는 $ANT_KINGDOM_HOME/records.json
    monkeypatch.setenv("ANT_KINGDOM_HOME", str(tmp_path / "home"))
    assert save_record("x", "path", 1, g, False) is True
    assert (tmp_path / "home" / "records.json").is_file()
    assert load_records()["x"]["path"]["record"] == 1


def test_runner_save_record(tmp_path):
    sim = Simulation(make_cfg(), line_map(), mode="challenge", seed=1)
    r = ChallengeRunner(sim, "path")
    p = tmp_path / "r.json"
    assert r.save_record(p) is False                         # 아직 성공 전
    feed(sim, r, [int(r.best_round_trip)] * 100, tick=77)
    assert r.save_record(p) is True
    assert load_records(p)["직선"]["path"]["record"] == 77


# ---------------------------------------------------------------------------
# 실제 실행 (짧게)
# ---------------------------------------------------------------------------
def test_run_challenge_path_open_field():
    res = run_challenge("open_field", "path", seed=1, evolution=False, max_ticks=4000)
    for k in ("stable_tick", "record", "success", "best_round_trip", "threshold", "trip_mean", "events",
              "status_text", "gene_mean", "trip_series", "ticks", "map_id"):
        assert k in res
    assert res["map_id"] == "open_field" and res["ctype"] == "path"
    assert res["best_round_trip"] == pytest.approx(278.0, abs=1.0)     # 150셀 − 둥지 6 − 먹이 5, 왕복
    assert res["success"] is True                                     # 기준 3,000 tick (여유 4,000)
    assert res["record"] == res["stable_tick"] == res["ticks"]
    assert res["stable_trip_mean"] <= res["threshold"]
    json.dumps(res)


def test_run_challenge_double_bridge_short():
    res = run_challenge("double_bridge", seed=1, max_ticks=3000)
    assert res["ctype"] == "double_bridge"
    assert res["short_total"] + res["long_total"] >= ch.BRIDGE_MIN_COUNT
    assert res["success"] is True and res["record"] >= 1000          # 1,000 tick 이동평균 창이 찬 뒤
    assert res["bridge_ratio"] >= 0.8
    assert len(res["bridge_series"][0]) > 0


def test_run_challenge_is_deterministic():
    a = run_challenge("double_bridge", seed=4, max_ticks=1500)
    b = run_challenge("double_bridge", seed=4, max_ticks=1500)
    for k in ("record", "short_total", "long_total", "ticks", "success", "trip_mean"):
        assert a[k] == b[k]


def test_depleted_source_recomputes_theory():
    md = line_map()
    md["food_sources"] = [{"x": 60, "y": 48, "r": 2, "amount": 1, "infinite": False},
                          {"x": 110, "y": 48, "r": 3, "amount": 30, "infinite": True}]
    sim = Simulation(make_cfg(), md, mode="challenge", seed=1)
    r = ChallengeRunner(sim, "path")
    b0 = r.best_round_trip
    w = sim.world
    w.food[...] = w.food * (to_numpy(w.source_id) != 0)     # 가까운 먹이원을 비우고 고갈 처리
    w._food_dirty = True
    w.sources[0]["alive"] = False
    sim.tick = (sim.tick // ch.SOURCE_RECHECK + 1) * ch.SOURCE_RECHECK - 1
    tick(sim, r)
    assert r.best_round_trip > b0 + 50


def test_theory_ignores_non_source_food():
    """시체처럼 먹이원에 속하지 않은 먹이는 이론 최단 경로 목표에서 빠진다 (먹이원 먹이가 없을 때만 쓴다)."""
    sim = Simulation(make_cfg(), line_map(), mode="challenge", seed=1)
    r = ChallengeRunner(sim, "path")
    b0 = r.best_round_trip
    w = sim.world
    w.paint_food(35, 48, 1, 5.0)                 # 둥지 바로 옆의 먹이원 밖 먹이 (시체 먹이 흉내)
    r._recompute_best()
    assert r.best_round_trip == pytest.approx(b0)
    w.food[...] = w.food * (to_numpy(w.source_id) < 0)       # 먹이원 먹이를 모두 비우면 남은 먹이로 잰다
    w._food_dirty = True
    r._recompute_best()
    assert r.best_round_trip < b0 / 3


def test_trips_from_non_source_food_are_not_counted():
    """경로 안정 평균에는 먹이원에서 집은 운반만 넣는다 (시체·붓 먹이 왕복은 빼고 excluded_trips 로 센다).

    (회귀: 둥지 옆 시체 먹이를 주워 온 짧은 왕복이 평균을 끌어내려 경로가 생기기 전에 '안정' 판정이 나던 문제)
    """
    from ant_kingdom.world import CORPSE_SOURCE

    sim = Simulation(make_cfg(), line_map(), mode="challenge", seed=1)
    r = ChallengeRunner(sim, "path")
    best = int(r.best_round_trip)
    A = sim.ants
    for k, src in enumerate((CORPSE_SOURCE, -1, 0)):         # 시체 / 붓 먹이 / 먹이원 0
        sim.tick += 1
        sim.pickups_idx = np.asarray([0], dtype=np.intp)
        sim.pickups_src = np.asarray([src], dtype=np.int16)
        sim.deliveries_trip = np.zeros(0, dtype=np.int32)
        sim.deliveries_idx = np.zeros(0, dtype=np.intp)
        r(sim)
        sim.pickups_idx = np.zeros(0, dtype=np.intp)
        sim.pickups_src = np.zeros(0, dtype=np.int16)
        sim.tick += 1
        sim.deliveries_trip = np.asarray([best // 4], dtype=np.int32)      # 아주 짧은 왕복
        sim.deliveries_idx = np.asarray([0], dtype=np.intp)
        r(sim)
        sim.deliveries_trip = np.zeros(0, dtype=np.int32)
        sim.deliveries_idx = np.zeros(0, dtype=np.intp)
    assert r.excluded_trips == 2 and r.trip_count == 1
    # 집은 뒤 다른 개미가 그 슬롯을 물려받았으면(uid 다름) 그 운반도 세지 않는다
    sim.tick += 1
    sim.pickups_idx = np.asarray([0], dtype=np.intp)
    sim.pickups_src = np.asarray([0], dtype=np.int16)
    r(sim)
    A.uid[0] = int(A.uid[0]) + 100000
    sim.tick += 1
    sim.pickups_idx = np.zeros(0, dtype=np.intp)
    sim.pickups_src = np.zeros(0, dtype=np.int16)
    sim.deliveries_trip = np.asarray([best], dtype=np.int32)
    sim.deliveries_idx = np.asarray([0], dtype=np.intp)
    r(sim)
    assert r.excluded_trips == 3 and r.trip_count == 1
    assert r.summary()["excluded_trips"] == 3


def test_real_run_corpse_pickups_marked_for_runner():
    """실제 실행: 먹이원 밖에서 죽은 개미의 시체 먹이를 주우면 sim.pickups_src 가 CORPSE_SOURCE 다."""
    from ant_kingdom.world import CORPSE_SOURCE

    sim = Simulation(make_cfg(initial_ants=40), line_map(), mode="challenge", seed=2)
    r = ChallengeRunner(sim, "path")
    A = sim.ants
    put(sim, 0, 40.5, 30.5)
    sim.kill_ants(np.asarray([0], dtype=np.intp), 1)
    assert int(to_numpy(sim.world.source_id)[30, 40]) == CORPSE_SOURCE
    put(sim, 1, 40.5, 30.5)
    A.state[1] = 0
    A.carrying[1] = 0.0
    sim.world.ensure_food_index()
    sim._near_food_idx = np.asarray([1], dtype=np.intp)
    sim._nest_cand = None
    from ant_kingdom import ants as ants_mod
    sim.tick += 1
    ants_mod.interact(sim)
    assert float(A.carrying[1]) > 0 and list(to_numpy(sim.pickups_src)) == [CORPSE_SOURCE]
    r(sim)
    assert not bool(r._pick_ok[1])                           # 이 개미의 다음 운반은 평균에서 빠진다
