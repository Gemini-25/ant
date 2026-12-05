"""명세 12장 시나리오의 짧은 버전 (각 1분 이내). 긴 판은 ``scripts/benchmark.py`` 로.

실행: 저장소 루트에서 ``python -m pytest tests/test_scenarios.py -q``
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from ant_kingdom.backend import to_numpy  # noqa: E402
from ant_kingdom.challenges import run_challenge  # noqa: E402
from ant_kingdom.config import Config  # noqa: E402
from ant_kingdom.league import run_league  # noqa: E402
from ant_kingdom.sim import Simulation  # noqa: E402

import benchmark as bench  # noqa: E402


def _cfg(**over) -> Config:
    c = Config()
    c.snapshot_interval = 0
    c.update(over)
    return c


def _finite(sim) -> None:
    A = sim.ants
    n = A.n_hi
    for name in ("pos", "heading", "energy", "hp", "carrying"):
        assert np.isfinite(to_numpy(getattr(A, name)[:n])).all(), name
    assert np.isfinite(to_numpy(sim.world.phero)).all()
    assert np.isfinite(to_numpy(sim.world.food)).all()


# ---------------------------------------------------------------------------
# 우회: 실제 open_field 실행 (안정 → 중간 벽 → 다시 안정)
# ---------------------------------------------------------------------------
def test_detour_open_field_seed1_restabilizes():
    res = run_challenge("open_field", "detour", seed=1, evolution=False, max_ticks=9000)
    assert res["success"] is True, res["status_text"]
    assert res["stable_tick"] is not None and res["record"] is not None
    assert 0 < res["record"] <= 5000                          # 벽이 생긴 뒤 5,000 tick 안 재안정 (12장 기준)
    assert res["excluded_trips"] >= 0
    json.dumps(res)


# ---------------------------------------------------------------------------
# 같은 설계도 미러: 좌우 교대와 왼쪽(군집 0) 기준 판정
# ---------------------------------------------------------------------------
def test_mirror_short_games_alternate_sides():
    res = run_league(["basic", "basic"], n_games=2, map_data="sym_plain", base_seed=0, max_ticks=300)
    assert [g["swap"] for g in res.games] == [False, True]
    d = {"games": res.games, "standings": res.standings}
    j = bench.judge_mirror_games(d)
    assert 0.0 <= j["rate_left"] <= 1.0 and j["accept"][0]["criterion"].startswith("왼쪽")


def test_mirror_judge_uses_left_rate_not_first_blueprint():
    """왼쪽이 늘 이기면 첫 설계도 승률은 정확히 50% 지만 판정은 미달이어야 한다 (회귀)."""
    games = []
    for k in range(20):
        swap = k % 2 == 1
        games.append({"a": 0, "b": 1, "swap": swap, "winner": 1 if swap else 0, "reason": "queen"})
    standings = [{"index": 0, "win_rate": 0.5, "wins": 10, "losses": 10, "draws": 0, "avg_ticks": 1000.0}]
    j = bench.judge_mirror_games({"games": games, "standings": standings})
    assert j["rate_first"] == 0.5 and j["rate_left"] == 1.0 and j["accept"][0]["pass"] is False
    fair = [dict(g, winner=(g["a"] if k % 4 < 2 else g["b"])) for k, g in enumerate(games)]
    assert bench.judge_mirror_games({"games": fair, "standings": standings})["accept"][0]["pass"] is True


def test_anteater_judge_excludes_extinct_runs():
    """멸종한 판은 개미핥기 비교에서 빼고, 조건별 생존 판이 모자라면 판정 불가(미달) (회귀)."""
    def run(every, extinct, sol, aggr):
        return {"anteater_every": every, "extinct": extinct, "soldier_ratio_half": sol, "aggr_all_half": aggr,
                "anteaters": 11 if every else 0, "final_pop": 0 if extinct else 500}
    all_dead = [run(0, True, 0.02, 0.33)] * 3 + [run(5000, True, 0.0, 0.31)] * 3
    j = bench.judge_anteater(all_dead, 60000, [1, 2, 3])
    assert j["accept"][0]["pass"] is False and "판정 불가" in j["summary"]
    mixed = [run(0, False, 0.02, 0.30), run(0, False, 0.03, 0.31), run(0, True, 0.5, 0.9),
             run(5000, False, 0.05, 0.35), run(5000, False, 0.06, 0.36), run(5000, True, 0.0, 0.0)]
    j = bench.judge_anteater(mixed, 60000, [1, 2, 3])
    assert j["accept"][0]["pass"] is True and j["survivors"] == {"off": 2, "on": 2}


# ---------------------------------------------------------------------------
# 풍족한 땅 / 황무지 / 개미핥기: 짧게 돌려도 군집이 살아 있고 통계가 쌓인다
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("stem", ["rich", "barren"])
def test_rich_and_barren_short_run(stem):
    sim = Simulation(_cfg(), stem, seed=1)
    sim.step(4000)
    col = sim.colonies[0]
    assert int(col.counts.sum()) > 50 and col.delivered_total > 0
    t, v = sim.stats.series("gene_mean/exploration/all")
    assert len(t) >= 30 and np.isfinite(v).all()
    _finite(sim)


def test_anteater_short_run_kills_and_alarms():
    sim = Simulation(_cfg(), "empty", seed=1)
    sim.step(1000)
    n0 = int(sim.colonies[0].counts.sum())
    assert sim.events.spawn_anteater() >= 0
    sim.step(2500)
    assert sim.events.spawn_anteater() >= 0
    sim.step(1500)
    col = sim.colonies[0]
    assert int(col.counts.sum()) > 0
    assert any(e["kind"] == "anteater" for e in sim.log.entries) or col.deaths > 0
    assert n0 > 0
    _finite(sim)


# ---------------------------------------------------------------------------
# 이벤트를 모두 켠 판: NaN·범위 밖 좌표 없음
# ---------------------------------------------------------------------------
def test_events_on_10k_ticks_no_nan():
    cfg = _cfg(rain_enabled=True, rain_interval=2500, season_enabled=True, season_length=2500,
               anteater_enabled=True, anteater_interval=3000)
    sim = Simulation(cfg, "empty", seed=2)
    for _ in range(10):
        sim.step(1000)
        _finite(sim)
    kinds = {k for _, k in sim.stats.markers}
    assert {"rain", "season"} <= kinds
    pos = to_numpy(sim.ants.pos[:sim.ants.n_hi])
    assert (pos >= 0).all() and (pos[:, 0] < sim.world.W).all() and (pos[:, 1] < sim.world.H).all()
    assert math.isfinite(float(sim.colonies[0].storage))


# ---------------------------------------------------------------------------
# 벤치마크 스크립트 스모크 (--quick)
# ---------------------------------------------------------------------------
def test_benchmark_path_quick_subprocess(tmp_path):
    env = dict(os.environ)
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "benchmark.py"), "path", "--quick", "--seeds", "1",
                        "--workers", "1", "--out", str(tmp_path)], capture_output=True, text=True, timeout=300,
                       cwd=str(ROOT), env=env)
    assert p.returncode == 0, p.stderr[-2000:]
    assert "경로 형성" in p.stdout
    d = json.loads((tmp_path / "bench_path.json").read_text(encoding="utf-8"))
    assert d["accept"] and "pass" in d["accept"][0]
