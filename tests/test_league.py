"""헤드리스 대전·리그 테스트 (명세 7장 리그 모드, 짧은 제한 시간).

실행: 저장소 루트에서 ``python -m pytest tests/test_league.py -q``
"""
from __future__ import annotations

import csv
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ant_kingdom import league  # noqa: E402
from ant_kingdom.colony import Blueprint  # noqa: E402
from ant_kingdom.config import Config  # noqa: E402
from ant_kingdom.league import LeagueResult, league_jobs, play_match, run_league  # noqa: E402

SHORT = 300          # 제한 시간 (tick): 테스트는 점수 승부로 짧게 끝낸다


def test_play_match_result_format():
    r = play_match("basic", "swarm", map_data="sym_plain", seed=1, max_ticks=SHORT)
    for k in ("winner", "reason", "ticks", "scores", "names", "seed", "swap", "kills", "ants", "queen_hp"):
        assert k in r
    assert r["winner"] in (0, 1, -1) and r["reason"] in ("queen", "score", "draw")
    assert r["ticks"] == SHORT and len(r["scores"]) == 2
    assert r["names"] == ["기본형", "물량형"]
    if r["reason"] == "score":
        assert r["scores"][r["winner"]] == max(r["scores"])
    json.dumps(r)


def test_play_match_swap_is_the_same_game_from_the_other_side():
    # swap=True 로 a 를 오른쪽에 두는 판 == b 를 왼쪽에 둔 판 (같은 배치·같은 시드), 결과만 a 기준으로 뒤집힘
    r1 = play_match("basic", "elite", seed=2, swap=True, max_ticks=SHORT)
    r2 = play_match("elite", "basic", seed=2, swap=False, max_ticks=SHORT)
    assert r1["scores"] == r2["scores"][::-1]
    assert r1["kills"] == r2["kills"][::-1]
    assert r1["ticks"] == r2["ticks"] and r1["reason"] == r2["reason"]
    assert (r1["winner"] == -1 and r2["winner"] == -1) or r1["winner"] == 1 - r2["winner"]
    # Blueprint 객체·dict 로 줘도 같다
    r3 = play_match(Blueprint.load("basic"), Blueprint.load("elite").to_dict(), seed=2, swap=True, max_ticks=SHORT)
    assert r3["scores"] == r1["scores"]


def test_events_are_disabled_by_default_for_fairness():
    cfg = Config()
    cfg.rain_enabled = cfg.anteater_enabled = True
    cfg.rain_interval = cfg.anteater_interval = 1               # 켜면 바로 일어날 설정
    r_off = play_match("basic", "basic", seed=1, cfg=cfg, max_ticks=50)
    r_ref = play_match("basic", "basic", seed=1, max_ticks=50)
    assert r_off["scores"] == r_ref["scores"]                  # events=False → 설정과 무관하게 끔


def test_league_jobs_alternate_sides_and_seeds():
    jobs = league_jobs(3, 4, base_seed=10)
    assert len(jobs) == 3 * 4
    assert [(i, j) for _, i, j, _, _ in jobs[:4]] == [(0, 1)] * 4
    assert [s for _, _, _, s, _ in jobs[:4]] == [10, 11, 12, 13]
    assert [sw for _, _, _, _, sw in jobs[:4]] == [False, True, False, True]
    assert [k for k, *_ in jobs] == list(range(12))


def test_run_league_small_and_csv(tmp_path):
    seen = []
    res = run_league(["basic", "swarm"], n_games=2, map_data="sym_plain", base_seed=0,
                     progress=lambda d, t: seen.append((d, t)), max_ticks=SHORT)
    assert isinstance(res, LeagueResult)
    assert res.names == ["기본형", "물량형"] and len(res.games) == 2 and res.complete
    assert seen == [(1, 2), (2, 2)]
    assert [g["swap"] for g in res.games] == [False, True]
    assert [g["left"] for g in res.games] == ["기본형", "물량형"]
    st = res.standings
    assert [r["rank"] for r in st] == [1, 2]
    for r in st:
        for k in ("name", "wins", "losses", "draws", "win_rate", "avg_ticks"):
            assert k in r
        assert r["wins"] + r["losses"] + r["draws"] == 2
        assert r["win_rate"] == pytest.approx((r["wins"] + 0.5 * r["draws"]) / 2)
        assert r["avg_ticks"] == SHORT
    assert st[0]["win_rate"] >= st[1]["win_rate"]
    assert res.pair_table[0][0] is None and res.pair_table[0][1]["games"] == 2
    assert res.pair_table[0][1]["wins"] == res.pair_table[1][0]["losses"]
    paths = res.to_csv(tmp_path / "out" / "lg")
    assert len(paths) == 3 and all(os.path.isfile(p) for p in paths)
    with open(paths[0], encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    assert rows[0][:3] == ["순위", "설계도", "판"] and len(rows) == 3
    with open(paths[2], encoding="utf-8-sig") as f:
        assert len(list(csv.reader(f))) == 3
    txt = res.format_table()
    assert "기본형" in txt and "승률" in txt
    json.dumps(res.to_dict())


def test_run_league_workers_do_not_change_results():
    kw = dict(n_games=2, map_data="sym_plain", base_seed=5, max_ticks=200)
    r1 = run_league(["basic", "elite"], workers=1, **kw)
    r2 = run_league(["basic", "elite"], workers=2, **kw)
    assert r1.games == r2.games
    assert r1.standings == r2.standings


def test_run_league_should_stop_and_duplicate_names():
    calls = []
    res = run_league(["basic", "basic"], n_games=3, max_ticks=50,
                     progress=lambda d, t: calls.append(d), should_stop=lambda: len(calls) >= 1)
    assert res.names == ["기본형", "기본형 (2)"]
    assert len(res.games) == 1 and not res.complete and res.total_games == 3
    with pytest.raises(ValueError):
        run_league(["basic"], n_games=1)


def test_run_league_stops_mid_game():
    """중지 요청은 판이 끝나기를 기다리지 않는다: 1 프로세스는 500 tick 마다, 여러 프로세스는 바로 끊는다."""
    import time
    calls = []

    def stop():
        calls.append(1)
        return len(calls) >= 3                       # 리그 시작 확인 1번 + 판 안 확인 2번째에 중지
    t0 = time.perf_counter()
    res = run_league(["basic", "swarm"], n_games=2, max_ticks=60000, should_stop=stop)
    assert len(res.games) == 0 and not res.complete
    assert time.perf_counter() - t0 < 30
    t1 = time.perf_counter()
    res2 = run_league(["basic", "swarm"], n_games=2, max_ticks=60000, workers=2,
                      should_stop=lambda: time.perf_counter() - t1 > 1.0)
    assert len(res2.games) == 0 and not res2.complete
    assert time.perf_counter() - t1 < 30               # 6만 tick 두 판(수 분)을 기다리지 않고 끝


def test_balance_issue_detection():
    names = ["A", "B", "C"]
    games = []
    k = 0
    for (i, j, wins_i) in ((0, 1, 10), (0, 2, 9), (1, 2, 5)):
        for g in range(10):
            games.append({"index": k, "a": i, "b": j, "winner": i if g < wins_i else j,
                          "reason": "queen" if g % 2 else "score", "ticks": 1000})
            k += 1
    res = LeagueResult.build(names, games, 10, "sym_plain", 0, len(games))
    assert res.balance_issues() == ["A"]
    assert res.standings[0]["name"] == "A" and res.standings[0]["win_rate"] == pytest.approx(0.95)
    wr = res.win_reasons()
    assert wr["queen"] + wr["score"] == 30 and wr["draw"] == 0


def test_cli_main(tmp_path, capsys):
    out = tmp_path / "lg"
    assert league.main(["basic", "swarm", "--games", "1", "--max-ticks", "60", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "리그 결과" in text and "[   1/1]" in text
    assert os.path.isfile(str(out) + "_standings.csv") and os.path.isfile(str(out) + ".json")
