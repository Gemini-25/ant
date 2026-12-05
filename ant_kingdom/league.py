"""헤드리스 대전과 리그전 (명세 7장 "리그 모드").

- ``play_match(bp_a, bp_b, …)`` — 화면 없이 한 판. 결과는 항상 ``bp_a`` 기준
  (``winner`` 0 = a, 1 = b, −1 = 무승부). ``swap=True`` 면 ``bp_a`` 가 오른쪽(군집 1) 둥지에서 시작한다.
- ``run_league(blueprints, n_games=10, …)`` — 모든 쌍(i<j)이 ``n_games`` 판씩. 판 g 의 시드는
  ``base_seed + g`` (쌍마다 같은 시드 목록 → 쌍끼리 조건이 같다), 좌우는 판마다 번갈아(g 가 홀수면 i 가 오른쪽).
  ``workers > 1`` 이면 multiprocessing(spawn) 으로 나눠 돌리고, 결과는 판 번호 순서로 모으므로
  ``workers`` 와 무관하게 같다(CPU 백엔드 기준).
- 공정성: ``events=False``(기본)면 비·계절·개미핥기 자동 발생을 끈다(맵 settings 가 켜도 끈다).
- 명령줄: ``python -m ant_kingdom.league basic swarm elite --games 10 --map sym_plain --workers 4 --out results/league``
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .colony import Blueprint
from .config import Config

REASON_LABELS = {"queen": "여왕 처치", "score": "점수", "draw": "무승부"}


# ---------------------------------------------------------------------------
# 한 판
# ---------------------------------------------------------------------------
def resolve_blueprint(bp) -> Blueprint:
    """Blueprint / 프리셋 이름·파일 경로 / 설계도 dict → Blueprint (복사본)."""
    if isinstance(bp, Blueprint):
        return bp.copy()
    if isinstance(bp, dict):
        return Blueprint.from_dict(bp)
    if isinstance(bp, (str, Path)):
        return Blueprint.load(bp)
    raise TypeError(f"설계도로 쓸 수 없는 값: {type(bp).__name__}")


def _match_cfg(cfg, events: bool, max_ticks) -> Config:
    c = cfg.copy() if cfg is not None else Config()
    c.snapshot_interval = 0                     # 헤드리스: 자동 스냅샷 끔
    if not events:
        c.rain_enabled = c.season_enabled = c.anteater_enabled = False
    if max_ticks is not None:
        c.battle_time_limit = int(max_ticks)
    return c


def play_match(bp_a, bp_b, map_data="sym_plain", seed=0, swap=False, cfg=None, events=False,
               max_ticks=None, should_stop=None) -> dict | None:
    """화면 없이 한 판을 끝까지 돌린다.

    반환(항상 ``bp_a`` 기준): ``{"winner": 0 | 1 | -1, "reason": "queen" | "score" | "draw", "ticks",
    "scores": [a, b], "names": [a, b], "seed", "swap", "kills": [a, b], "ants": [a, b],
    "queen_hp": [a, b], "elapsed_sec"}``. ``should_stop()`` 이 True 를 돌려주면(500 tick 마다 확인)
    그 판을 버리고 None 을 돌려준다.
    """
    from .sim import Simulation

    a = resolve_blueprint(bp_a)
    b = resolve_blueprint(bp_b)
    c = _match_cfg(cfg, events, max_ticks)
    bps = [b, a] if swap else [a, b]
    t0 = time.perf_counter()
    sim = Simulation(c, map_data, bps, mode="battle", seed=int(seed))
    if not events:                              # 맵 settings 가 켰더라도 끈다
        sim.cfg.rain_enabled = sim.cfg.season_enabled = sim.cfg.anteater_enabled = False
    while not sim.finished:
        if should_stop is not None and should_stop():
            return None
        sim.step(500)
    res = sim.result or {"winner": -1, "reason": "draw", "tick": sim.tick, "scores": sim.exact_scores()}
    ia, ib = (1, 0) if swap else (0, 1)
    w = int(res["winner"])
    winner = -1 if w < 0 else (0 if w == ia else 1)
    reason = str(res["reason"])
    if winner < 0:
        reason = "draw"
    sc = [float(v) for v in res["scores"]]
    cols = sim.colonies
    return {
        "winner": winner, "reason": reason, "ticks": int(res.get("tick", sim.tick)),
        "scores": [sc[ia], sc[ib]], "names": [a.name, b.name],
        "seed": int(seed), "swap": bool(swap),
        "kills": [int(cols[ia].kills), int(cols[ib].kills)],
        "ants": [int(cols[ia].counts.sum()), int(cols[ib].counts.sum())],
        "queen_hp": [float(cols[ia].queen_hp), float(cols[ib].queen_hp)],
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }


def _job(item):
    """multiprocessing 작업 (최상위 함수여야 spawn 에서 피클된다): (번호, 인자 dict) → (번호, 결과)."""
    k, job = item
    cfg = Config.from_dict(job["cfg"]) if job.get("cfg") is not None else None
    res = play_match(job["a"], job["b"], job["map"], job["seed"], job["swap"], cfg, job["events"],
                     job["max_ticks"])
    return k, res


# ---------------------------------------------------------------------------
# 리그
# ---------------------------------------------------------------------------
@dataclass
class LeagueResult:
    names: list = field(default_factory=list)
    games: list = field(default_factory=list)          # 판별 기록 (판 번호 순)
    standings: list = field(default_factory=list)      # 순위순: name, wins, losses, draws, win_rate, avg_ticks …
    pair_table: list = field(default_factory=list)     # [i][j] = i 기준 {"wins","losses","draws","games","win_rate"} (대각 None)
    n_games: int = 0
    map_name: str = ""
    base_seed: int = 0
    total_games: int = 0
    complete: bool = True
    elapsed_sec: float = 0.0

    # -- 집계 -------------------------------------------------------------
    @classmethod
    def build(cls, names, games, n_games, map_name, base_seed, total_games, elapsed=0.0) -> "LeagueResult":
        k = len(names)
        stat = [{"name": names[i], "games": 0, "wins": 0, "losses": 0, "draws": 0, "ticks": 0,
                 "queen_wins": 0, "score_wins": 0} for i in range(k)]
        pair = [[None if i == j else {"wins": 0, "losses": 0, "draws": 0, "games": 0} for j in range(k)]
                for i in range(k)]
        for g in games:
            i, j, w = g["a"], g["b"], g["winner"]
            for x, y in ((i, j), (j, i)):
                s = stat[x]
                s["games"] += 1
                s["ticks"] += g["ticks"]
                p = pair[x][y]
                p["games"] += 1
                if w < 0:
                    s["draws"] += 1
                    p["draws"] += 1
                elif w == x:
                    s["wins"] += 1
                    p["wins"] += 1
                    s["queen_wins" if g["reason"] == "queen" else "score_wins"] += 1
                else:
                    s["losses"] += 1
                    p["losses"] += 1
        for i in range(k):
            for j in range(k):
                p = pair[i][j]
                if p is not None:
                    p["win_rate"] = (p["wins"] + 0.5 * p["draws"]) / p["games"] if p["games"] else None
        rows = []
        for i, s in enumerate(stat):
            n = s["games"]
            rows.append({
                "name": s["name"], "index": i, "games": n, "wins": s["wins"], "losses": s["losses"],
                "draws": s["draws"],
                "win_rate": (s["wins"] + 0.5 * s["draws"]) / n if n else 0.0,
                "avg_ticks": s["ticks"] / n if n else 0.0,
                "queen_wins": s["queen_wins"], "score_wins": s["score_wins"],
            })
        rows.sort(key=lambda r: (-r["win_rate"], -r["wins"], r["avg_ticks"], r["index"]))
        for rank, r in enumerate(rows, 1):
            r["rank"] = rank
        return cls(names=list(names), games=list(games), standings=rows, pair_table=pair, n_games=int(n_games),
                   map_name=str(map_name), base_seed=int(base_seed), total_games=int(total_games),
                   complete=len(games) == int(total_games), elapsed_sec=round(float(elapsed), 2))

    def balance_issues(self, threshold: float = 0.9) -> list[str]:
        """모든 상대를 ``threshold``(90%) 이상 이긴(승수 ÷ 판 수) 설계도 이름 목록 — 밸런스 문제."""
        out = []
        k = len(self.names)
        for i in range(k):
            vs = [self.pair_table[i][j] for j in range(k) if j != i and self.pair_table[i][j]["games"] > 0]
            if vs and all(p["wins"] / p["games"] >= threshold for p in vs):
                out.append(self.names[i])
        return out

    def win_reasons(self) -> dict:
        """승리 사유별 판 수: {"queen": n, "score": n, "draw": n}."""
        out = {"queen": 0, "score": 0, "draw": 0}
        for g in self.games:
            out[g["reason"] if g["winner"] >= 0 else "draw"] += 1
        return out

    # -- 출력 -------------------------------------------------------------
    def format_table(self) -> str:
        """사람이 읽을 순위표 + 쌍별 전적표 (문자열)."""
        lines = [f"리그 결과 — 맵 {self.map_name}, 쌍마다 {self.n_games}판, 완료 {len(self.games)}/{self.total_games}판"]
        lines.append(f"{'순위':>4}  {'설계도':<12} {'판':>4} {'승':>4} {'패':>4} {'무':>4} {'승률':>7} "
                     f"{'평균 경기 시간':>14} {'여왕처치승':>8} {'점수승':>6}")
        for r in self.standings:
            lines.append(f"{r['rank']:>4}  {r['name']:<12} {r['games']:>4} {r['wins']:>4} {r['losses']:>4} "
                         f"{r['draws']:>4} {100 * r['win_rate']:>6.1f}% {r['avg_ticks']:>14,.0f} "
                         f"{r['queen_wins']:>8} {r['score_wins']:>6}")
        lines.append("")
        lines.append("쌍별 전적 (행 기준 승-패-무)")
        lines.append(f"{'':<12} " + " ".join(f"{n:>12}" for n in self.names))
        for i, n in enumerate(self.names):
            cells = []
            for j in range(len(self.names)):
                p = self.pair_table[i][j]
                cells.append(f"{'—':>12}" if p is None else f"{p['wins']}-{p['losses']}-{p['draws']:<}".rjust(12))
            lines.append(f"{n:<12} " + " ".join(cells))
        wr = self.win_reasons()
        lines.append("")
        lines.append(f"승리 사유: 여왕 처치 {wr['queen']}판, 점수 {wr['score']}판, 무승부 {wr['draw']}판")
        bad = self.balance_issues()
        if bad:
            lines.append(f"밸런스 문제: {', '.join(bad)} 가(이) 모든 상대를 90% 이상 이겼습니다")
        else:
            lines.append("밸런스: 모든 상대를 90% 이상 이긴 설계도 없음")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {"names": self.names, "games": self.games, "standings": self.standings,
                "pair_table": self.pair_table, "n_games": self.n_games, "map": self.map_name,
                "base_seed": self.base_seed, "total_games": self.total_games, "complete": self.complete,
                "elapsed_sec": self.elapsed_sec, "balance_issues": self.balance_issues(),
                "win_reasons": self.win_reasons()}

    def to_csv(self, path_prefix) -> list[str]:
        """``<prefix>_standings.csv``, ``<prefix>_pairs.csv``, ``<prefix>_games.csv`` 를 쓰고 경로 목록을 돌려준다.

        엑셀에서 한글이 깨지지 않게 UTF-8 BOM 으로 쓴다.
        """
        prefix = str(path_prefix)
        parent = Path(prefix).parent
        if str(parent) and not parent.exists():
            parent.mkdir(parents=True, exist_ok=True)
        paths = []
        p = prefix + "_standings.csv"
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["순위", "설계도", "판", "승", "패", "무", "승률", "평균 경기 시간(tick)", "여왕 처치 승", "점수 승"])
            for r in self.standings:
                w.writerow([r["rank"], r["name"], r["games"], r["wins"], r["losses"], r["draws"],
                            f"{r['win_rate']:.4f}", f"{r['avg_ticks']:.1f}", r["queen_wins"], r["score_wins"]])
        paths.append(p)
        p = prefix + "_pairs.csv"
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["설계도", "상대", "판", "승", "패", "무", "승률"])
            for i, n in enumerate(self.names):
                for j, m in enumerate(self.names):
                    q = self.pair_table[i][j]
                    if q is None:
                        continue
                    w.writerow([n, m, q["games"], q["wins"], q["losses"], q["draws"],
                                "" if q["win_rate"] is None else f"{q['win_rate']:.4f}"])
        paths.append(p)
        p = prefix + "_games.csv"
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["판", "설계도 A", "설계도 B", "왼쪽", "시드", "승자", "사유", "경기 시간(tick)", "점수 A", "점수 B"])
            for g in self.games:
                w.writerow([g["index"], g["name_a"], g["name_b"], g["left"], g["seed"], g["winner_name"],
                            REASON_LABELS.get(g["reason"], g["reason"]), g["ticks"],
                            f"{g['scores'][0]:.1f}", f"{g['scores'][1]:.1f}"])
        paths.append(p)
        return paths


def _unique_names(bps) -> list[str]:
    names = []
    for bp in bps:
        base = str(bp.name) or "설계도"
        name = base
        k = 2
        while name in names:
            name = f"{base} ({k})"
            k += 1
        names.append(name)
    return names


def league_jobs(n_blueprints: int, n_games: int, base_seed: int = 0) -> list[tuple]:
    """(판 번호, i, j, 시드, swap) 목록 — 쌍 (i<j) 순서, 판 g: 시드 base_seed+g, g 홀수면 i 가 오른쪽."""
    out = []
    k = 0
    for i in range(n_blueprints):
        for j in range(i + 1, n_blueprints):
            for g in range(int(n_games)):
                out.append((k, i, j, int(base_seed) + g, g % 2 == 1))
                k += 1
    return out


def run_league(blueprints, n_games=10, map_data="sym_plain", base_seed=0, cfg=None, events=False,
               progress=None, should_stop=None, workers=1, max_ticks=None) -> LeagueResult:
    """모든 쌍(i<j)이 ``n_games`` 판씩 대전하는 리그.

    ``progress(done, total)`` 은 한 판이 끝날 때마다, ``should_stop()`` 이 True 를 돌려주면 남은 판을 버리고
    지금까지의 결과로 끝낸다(``complete=False``). ``workers > 1`` 이면 프로세스 여러 개(spawn)로 돌린다.
    """
    bps = [resolve_blueprint(b) for b in blueprints]
    if len(bps) < 2:
        raise ValueError("리그에는 설계도가 2개 이상 필요합니다")
    names = _unique_names(bps)
    plan = league_jobs(len(bps), n_games, base_seed)
    cdict = cfg.to_dict() if cfg is not None else None
    bpd = [b.to_dict() for b in bps]
    jobs = [{"a": bpd[i], "b": bpd[j], "map": map_data, "seed": seed, "swap": swap, "cfg": cdict,
             "events": bool(events), "max_ticks": max_ticks} for (_, i, j, seed, swap) in plan]
    total = len(jobs)
    results: list = [None] * total
    done = 0
    t0 = time.perf_counter()
    workers = max(1, int(workers or 1))

    def report():
        if progress is not None:
            progress(done, total)

    def stop_now() -> bool:
        return should_stop is not None and bool(should_stop())

    if workers > 1 and total > 1:
        import multiprocessing as mp
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(min(workers, total))
        ok = False
        try:
            pending = {k: pool.apply_async(_job, ((k, job),)) for k, job in enumerate(jobs)}
            # 결과를 짧은 간격으로 기다리며 매번 중지 요청을 확인한다 (판 하나가 수 분 걸려도 바로 멈춤)
            while pending and not stop_now():
                fin = [k for k, ar in pending.items() if ar.ready()]
                if not fin:
                    next(iter(pending.values())).wait(0.2)
                    continue
                for k in sorted(fin):
                    _, res = pending.pop(k).get()     # 작업 안 예외는 여기서 다시 일어난다
                    results[k] = res
                    done += 1
                    report()
            ok = not pending
        finally:
            if ok:
                pool.close()
            else:
                pool.terminate()                     # 중지·예외: 남은 판을 기다리지 않는다
            pool.join()
    else:
        for k, job in enumerate(jobs):
            if stop_now():
                break
            cfg_k = Config.from_dict(job["cfg"]) if job.get("cfg") is not None else None
            res = play_match(job["a"], job["b"], job["map"], job["seed"], job["swap"], cfg_k, job["events"],
                             job["max_ticks"], should_stop=should_stop)
            if res is None:                          # 판 도중 중지: 그 판은 버린다
                break
            results[k] = res
            done += 1
            report()

    games = []
    for (k, i, j, seed, swap), res in zip(plan, results):
        if res is None:
            continue
        w = res["winner"]
        widx = -1 if w < 0 else (i if w == 0 else j)
        games.append({
            "index": k, "a": i, "b": j, "name_a": names[i], "name_b": names[j],
            "seed": seed, "swap": swap, "left": names[j] if swap else names[i],
            "winner": widx, "winner_name": "" if widx < 0 else names[widx], "reason": res["reason"],
            "ticks": res["ticks"], "scores": res["scores"], "kills": res["kills"], "ants": res["ants"],
            "queen_hp": res["queen_hp"],
        })
    if isinstance(map_data, dict):
        map_name = str(map_data.get("name", "사용자 맵"))
    else:
        map_name = str(map_data)
    return LeagueResult.build(names, games, n_games, map_name, base_seed, total, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# 명령줄
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ant_kingdom.league",
                                 description="개미 왕국 헤드리스 리그전: 모든 설계도 쌍이 N판씩 대전합니다.")
    ap.add_argument("blueprints", nargs="+", help="설계도 프리셋 이름(basic, swarm, elite) 또는 JSON 파일 경로")
    ap.add_argument("--games", type=int, default=10, help="쌍마다 판 수 (기본 10)")
    ap.add_argument("--map", default="sym_plain", help="맵 프리셋 이름 또는 JSON 경로 (기본 sym_plain)")
    ap.add_argument("--seed", type=int, default=0, help="기준 시드 (판 g 의 시드 = 기준 + g)")
    ap.add_argument("--workers", type=int, default=1, help="동시에 돌릴 프로세스 수")
    ap.add_argument("--events", action="store_true", help="비·계절·개미핥기 자동 발생 켜기 (기본 끔: 공정성)")
    ap.add_argument("--max-ticks", type=int, default=None, help="제한 시간 (기본 설정값 60,000 tick)")
    ap.add_argument("--out", default=None, help="CSV·JSON 저장 경로 접두사 (예: results/league)")
    args = ap.parse_args(argv)

    # spawn 자식이 이 함수를 '__main__' 이 아닌 진짜 모듈 이름으로 찾도록 패키지 경로로 부른다
    from ant_kingdom import league as lg

    t0 = time.perf_counter()

    def progress(done, total):
        el = time.perf_counter() - t0
        eta = el / done * (total - done) if done else 0.0
        print(f"[{done:>4}/{total}] {100 * done / total:5.1f}%  경과 {el:7.1f}초  남은 예상 {eta:7.1f}초", flush=True)

    res = lg.run_league(args.blueprints, n_games=args.games, map_data=args.map, base_seed=args.seed,
                        events=args.events, progress=progress, workers=args.workers, max_ticks=args.max_ticks)
    print()
    print(res.format_table())
    if args.out:
        paths = res.to_csv(args.out)
        jp = str(args.out) + ".json"
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(res.to_dict(), f, ensure_ascii=False, indent=2)
        print()
        print("저장: " + ", ".join(paths + [jp]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
