"""개미 왕국 긴 시나리오 벤치마크 (명세 12장 수용 기준).

사용법 (저장소 루트에서):
    python scripts/benchmark.py <항목> [--quick] [--seeds N|a,b,c] [--workers N] [--out DIR]
                                      [--ticks N] [--games N] [--no-events]
항목:
    perf        헤드리스 tick/초 (생태계 개미 1,000/2,000/3,000/10,000, 대전)
    stability   긴 연속 실행 (기본 1,000,000 tick): NaN/inf·RSS·개체 수
    path        평지 150셀, 개미 300, 진화 끔 → 경로 안정 tick (기준 3,000)
    detour      평지 우회 → 다시 경로 안정 tick (기준 5,000)
    bridge      이중 다리, 시드 20개 → 짧은 다리 80% 달성 시드 수 (기준 15/20)
    evolution   풍족한 땅 vs 황무지, 진화 켬 → 탐험 유전자 평균 (황무지가 더 높아야)
    anteater    5,000 tick 마다 개미핥기 vs 없음 → 병정 비율·공격성 평균 (있을 때 더 높아야)
    evo_off     진화 끔 → 유전자 분포 불변
    mirror      같은 설계도(기본형)끼리 좌우 교대 20판 → 승률 40~60%
    league      프리셋 3종 리그전 (쌍마다 10판) → 순위표·밸런스
    win_types   여왕 처치 승리와 시간 종료 점수 승리가 둘 다 나오는가
    repro       저장→불러오기→1,000 tick == 원본, 되돌리기 정확성
    all         전부 (긴 것 포함) + results/acceptance.md (README 용 마크다운 표)
    report      이미 있는 <out>/bench_*.json 으로 acceptance.md 만 다시 만든다 (항목을 따로 돌린 뒤)

각 항목은 ``<out>/bench_<항목>.json`` 에 결과를 쓰고 사람이 읽을 요약을 출력한다.
``--workers N`` 은 시드·판을 프로세스 N 개(spawn)로 나눠 돌린다. 결과는 작업 순서대로 모으므로 N 과 무관하다
(perf 는 측정 왜곡을 막으려고 항상 한 프로세스에서 차례로 잰다).
``--quick`` 은 같은 항목을 짧게(스모크 테스트) 돌린다 — 수치는 기준 판정용이 아니다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

PASS_FRACTION = 0.8          # path / detour: 이 비율 이상의 시드가 기준 안이면 통과 (bridge 는 명세대로 15/20)
BENCH_NAMES = ("perf", "stability", "path", "detour", "bridge", "evolution", "anteater", "evo_off",
               "mirror", "league", "win_types", "repro")


# ===========================================================================
# 공용 도우미
# ===========================================================================
def _cfg(**over):
    from ant_kingdom.config import Config
    c = Config()
    c.snapshot_interval = 0
    c.update(over)
    return c


def _rss_mb() -> float:
    """현재 프로세스의 상주 메모리(MB)."""
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / 1e6
    except (OSError, ValueError, IndexError):
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3


def _downsample(t, v, k: int = 200):
    t = np.asarray(t, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if t.size <= k:
        return [t.round(1).tolist(), v.round(5).tolist()]
    idx = np.linspace(0, t.size - 1, k).round().astype(int)
    return [t[idx].round(1).tolist(), v[idx].round(5).tolist()]


def _tail_mean(v, frac: float = 0.1) -> float:
    v = np.asarray(v, dtype=np.float64)
    if v.size == 0:
        return float("nan")
    k = max(1, int(round(v.size * frac)))
    return float(v[-k:].mean())


def _finite_report(sim) -> list[str]:
    """NaN/inf·범위 이상을 찾아 문제 목록을 돌려준다 (비면 정상)."""
    from ant_kingdom.backend import to_numpy
    A = sim.ants
    n = A.n_hi
    bad = []
    alive = to_numpy(A.alive[:n])
    for name in ("pos", "heading", "energy", "hp", "contribution", "carrying", "genes"):
        a = to_numpy(getattr(A, name)[:n])[alive]
        if a.size and not np.isfinite(a).all():
            bad.append(f"ants.{name} NaN/inf")
    ph = to_numpy(sim.world.phero)
    if not np.isfinite(ph).all():
        bad.append("phero NaN/inf")
    elif ph.size and (float(ph.max()) > sim.cfg.phero_cap + 1e-3 or float(ph.min()) < 0):
        bad.append("phero 범위 밖")
    if not np.isfinite(to_numpy(sim.world.food)).all():
        bad.append("food NaN/inf")
    for c in sim.colonies:
        if not math.isfinite(c.storage):
            bad.append("storage NaN/inf")
    cnt = int(sum(int(c.counts.sum()) for c in sim.colonies))
    if cnt != A.count or cnt != int(alive.sum()):
        bad.append(f"개체 수 불일치 ({cnt} / {A.count} / {int(alive.sum())})")
    return bad


def _map_pool(func, tasks, workers: int):
    """작업 목록을 (가능하면 병렬로) 돌리고 **작업 순서대로** 결과를 돌려준다."""
    tasks = list(tasks)
    if workers <= 1 or len(tasks) <= 1:
        return [func(t) for t in tasks]
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(min(workers, len(tasks))) as pool:
        return pool.map(func, tasks, chunksize=1)


def _seeds(args, default_full: int, default_quick: int) -> list[int]:
    s = args.seeds
    if s is None:
        return list(range(1, (default_quick if args.quick else default_full) + 1))
    s = str(s)
    if "," in s:
        return [int(x) for x in s.split(",") if x.strip()]
    return list(range(1, int(s) + 1))


def _fmt_ticks(v) -> str:
    return "-" if v is None else f"{int(v):,}"


# ===========================================================================
# 작업 함수 (spawn 자식에서 피클되도록 최상위)
# ===========================================================================
def task_challenge(kw: dict) -> dict:
    from ant_kingdom.challenges import run_challenge
    r = run_challenge(**kw)
    r.pop("trip_series", None)
    r.pop("bridge_series", None)
    return r


def task_eco_genes(kw: dict) -> dict:
    """생태계 한 판: 진화 켬, 지정 tick 만큼, 탐험·공격성·계급 비율 시계열.

    kw: map, seed, ticks, anteater_every(0 = 없음), evolution, initial_ants
    """
    from ant_kingdom.backend import BACKEND_NAME
    from ant_kingdom.config import G_AGGR, G_EXPLORE
    from ant_kingdom.sim import Simulation
    cfg = _cfg(evolution=bool(kw.get("evolution", True)), initial_ants=int(kw.get("initial_ants", 300)))
    sim = Simulation(cfg, kw["map"], seed=int(kw["seed"]))
    every = int(kw.get("anteater_every", 0) or 0)
    T = int(kw["ticks"])
    t0 = time.perf_counter()
    spawned = 0
    while sim.tick < T:
        nxt = T if not every else min(T, (sim.tick // every + 1) * every)
        sim.step(nxt - sim.tick)
        if every and sim.tick % every == 0 and sim.tick < T:
            if sim.events.spawn_anteater() >= 0:
                spawned += 1
    dt = time.perf_counter() - t0
    st = sim.stats
    out = {"map": kw["map"], "seed": int(kw["seed"]), "ticks": T, "anteater_every": every,
           "anteaters": spawned, "elapsed_sec": round(dt, 1), "tps": round(T / dt, 1), "backend": BACKEND_NAME}
    t, pop = st.series("pop_total")
    _, sol = st.series("pop_soldier")
    out["extinct"] = bool(sim.colonies[0].counts.sum() == 0)
    out["final_pop"] = int(sim.colonies[0].counts.sum())
    out["pop_series"] = _downsample(t, pop)
    for key, gi, name in (("explore", G_EXPLORE, "exploration"), ("aggr", G_AGGR, "aggression")):
        for grp in ("all", "worker", "scout", "soldier"):
            tt, vv = st.series(f"gene_mean/{name}/{grp}")
            out[f"{key}_{grp}_tail"] = _tail_mean(vv, 0.1)
            out[f"{key}_{grp}_half"] = float(np.mean(vv[len(vv) // 2:])) if len(vv) else float("nan")
            if grp == "all":
                out[f"{key}_series"] = _downsample(tt, vv)
        mean, _ = sim.colony_gene_stats(0)
        out[f"{key}_final"] = float(mean[gi])
    ratio = np.where(pop > 0, sol / np.maximum(pop, 1), 0.0)
    out["soldier_ratio_half"] = float(ratio[len(ratio) // 2:].mean()) if len(ratio) else float("nan")
    out["soldier_ratio_series"] = _downsample(t, ratio)
    return out


def _reseed_if_extinct(sim) -> bool:
    """생태계 군집이 멸종(개미·알 0)했으면 설계도의 초기 개미와 초기 먹이를 다시 넣는다. 넣었으면 True."""
    from ant_kingdom import genetics
    col = sim.colonies[0]
    if int(sim.ants.count) > 0 or int(col.n_eggs) > 0:
        return False
    cfg = sim.cfg
    bp = col.blueprint
    for caste in range(3):
        n = int(bp.counts[caste])
        if n <= 0:
            continue
        if cfg.evolution:
            genes = genetics.sample_genes(bp.gene_mean[caste], bp.gene_std[caste], n, sim.rng)
        else:
            genes = np.tile(bp.gene_mean[caste], (n, 1))
        ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
        rad = float(cfg.nest_radius) * 0.5
        x = col.nest[0] + rad * np.cos(ang)
        y = col.nest[1] + rad * np.sin(ang)
        sim.spawn_ants(col.index, np.full(n, caste, dtype=np.int8), genes, x, y, newborn=False)
    col.storage = max(float(col.storage), float(cfg.initial_food))
    return True


def task_stability(kw: dict) -> dict:
    """긴 연속 실행: 일정 간격으로 NaN/inf 검사, RSS, 개체 수 기록 (새 프로세스에서 돈다)."""
    from ant_kingdom.backend import BACKEND_NAME
    from ant_kingdom.sim import Simulation
    T = int(kw["ticks"])
    every = int(kw["check_every"])
    ev = bool(kw.get("events", True))
    over = dict(snapshot_interval=int(kw.get("snapshot_interval", 5000)), snapshot_keep=10,
                rain_enabled=ev, season_enabled=ev, anteater_enabled=ev)
    cfg = _cfg(**over)
    rss0 = _rss_mb()
    sim = Simulation(cfg, kw.get("map", "empty"), seed=int(kw.get("seed", 1)))
    pts = []
    problems = []
    extinctions = []
    crash = None
    t0 = time.perf_counter()
    last = t0
    try:
        while sim.tick < T:
            sim.step(min(every, T - sim.tick))
            now = time.perf_counter()
            bad = _finite_report(sim)
            if bad:
                problems.append({"tick": sim.tick, "problems": bad})
            pts.append({"tick": sim.tick, "rss_mb": round(_rss_mb(), 2), "ants": int(sim.ants.count),
                        "storage": round(float(sim.colonies[0].storage), 1), "season": int(sim.events.season),
                        "tps": round(every / max(now - last, 1e-9), 1)})
            if kw.get("reseed", True) and _reseed_if_extinct(sim):
                extinctions.append(int(sim.tick))     # 멸종 → 설계도대로 다시 넣어 빈 세계만 돌리는 일을 막는다
            last = now
            if len(problems) > 20:
                break
    except Exception as e:      # 크래시도 결과로 남긴다
        import traceback
        crash = f"{type(e).__name__}: {e}\n" + traceback.format_exc()[-2000:]
    dt = time.perf_counter() - t0
    # 메모리: 앞 10%(그리고 자동 스냅샷이 다 찰 때까지) 이후의 증가율
    warm = max(0.1 * T, float(over["snapshot_interval"]) * over["snapshot_keep"]) if over["snapshot_interval"] else 0.1 * T
    after = [p for p in pts if p["tick"] >= warm]
    growth = None
    if len(after) >= 2:
        k = max(1, len(after) // 10)
        base = max(p["rss_mb"] for p in after[:k])
        end = max(p["rss_mb"] for p in after[-k:])
        growth = (end - base) / base
    return {"ticks_done": int(sim.tick), "ticks": T, "events": ev, "elapsed_sec": round(dt, 1),
            "tps": round(sim.tick / dt, 1) if dt > 0 else None, "rss_start_mb": round(rss0, 1),
            "warmup_ticks": int(warm), "rss_growth_after_warmup": growth, "problems": problems,
            "crash": crash, "points": pts, "backend": BACKEND_NAME, "extinctions": extinctions,
            "log_tail": [e["text"] for e in sim.log.entries[-10:]]}


def task_match(kw: dict) -> dict:
    from ant_kingdom.league import play_match
    return play_match(**kw)


# ===========================================================================
# 항목
# ===========================================================================
def bench_perf(args) -> dict:
    from ant_kingdom.backend import BACKEND_NAME, BACKEND_NOTE, IS_GPU
    from ant_kingdom.colony import Blueprint
    from ant_kingdom.sim import Simulation
    warm = 100 if args.quick else 300
    meas = 300 if args.quick else 2000
    rows = []
    sizes = (1000, 2000, 3000, 10000)
    for n in sizes:
        cfg = _cfg(initial_ants=n, egg_interval=10 ** 9, pop_cap=max(3000, n), evolution=True)
        sim = Simulation(cfg, "empty", seed=1)
        sim.step(warm)
        a0 = sim.ants.count
        t0 = time.perf_counter()
        sim.step(meas if n < 10000 else max(100, meas // 4))
        dt = time.perf_counter() - t0
        k = meas if n < 10000 else max(100, meas // 4)
        rows.append({"kind": "ecosystem", "ants": n, "ants_alive": int((a0 + sim.ants.count) / 2),
                     "ticks": k, "tps": round(k / dt, 1)})
        print(f"  생태계 개미 {n:>6,}: {k / dt:8.1f} tick/초", flush=True)
    for pair in (("swarm", "swarm"), ("basic", "basic")):
        cfg = _cfg()
        sim = Simulation(cfg, "sym_plain", [Blueprint.load(pair[0]), Blueprint.load(pair[1])], mode="battle", seed=1)
        sim.step(warm)
        t0 = time.perf_counter()
        sim.step(meas)
        dt = time.perf_counter() - t0
        rows.append({"kind": "battle", "pair": list(pair), "ants_alive": int(sim.ants.count), "ticks": meas,
                     "tps": round(meas / dt, 1)})
        print(f"  대전 {pair[0]}×{pair[1]} (개미 {sim.ants.count}): {meas / dt:8.1f} tick/초", flush=True)
    t2000 = next(r["tps"] for r in rows if r.get("ants") == 2000)
    t3000 = next(r["tps"] for r in rows if r.get("ants") == 3000)
    accept = [
        {"item": "CPU 폴백: 개미 2,000마리 1배속 30 fps",
         "criterion": "화면 fps 는 UI 에서 잰다 (`python -m ant_kingdom --ants 2000 --frames N` 의 fps 출력); "
                      "여기서는 대리 지표로 헤드리스 ≥ 30 tick/초만 확인",
         "result": f"헤드리스 {t2000:,.0f} tick/초 ({BACKEND_NAME}) — 시뮬레이션은 1배속(30 tick/초)의 "
                   f"{t2000 / 30:.0f}배 여유. 화면 fps 는 이 표의 판정 대상이 아님(README 의 UI 측정값 참조)",
         "pass": None},
        {"item": "GPU 헤드리스: 개미 3,000마리 ≥ 1,000 tick/초", "criterion": "NVIDIA GPU 에서만 의미",
         "result": (f"{t3000:,.0f} tick/초 (CuPy)" if IS_GPU else f"GPU 없음 — 측정 불가 (CPU {t3000:,.0f} tick/초)"),
         "pass": (t3000 >= 1000) if IS_GPU else None},
        {"item": "GPU: 개미 10,000마리 60 fps", "criterion": "NVIDIA GPU 에서만 의미",
         "result": "GPU 없음 — 측정 불가" if not IS_GPU else
         f"{next(r['tps'] for r in rows if r.get('ants') == 10000):,.0f} tick/초 (헤드리스)", "pass": None},
    ]
    summary = f"백엔드 {BACKEND_NAME}{' (' + BACKEND_NOTE + ')' if BACKEND_NOTE else ''}; " + ", ".join(
        f"{r['ants']:,}마리 {r['tps']:,.0f}" if r["kind"] == "ecosystem" else
        f"대전 {r['pair'][0]}×{r['pair'][1]} {r['tps']:,.0f}" for r in rows) + " tick/초"
    if not IS_GPU:
        summary += " — GPU 항목은 GPU 가 있을 때만 의미가 있습니다"
    return {"rows": rows, "backend": BACKEND_NAME, "gpu": IS_GPU, "accept": accept, "summary": summary}


def bench_stability(args) -> dict:
    T = args.ticks or (20000 if args.quick else 1_000_000)
    every = max(500, T // 200)
    kw = {"ticks": T, "check_every": every, "events": not args.no_events, "map": "empty", "seed": 1,
          "snapshot_interval": 500 if args.quick else 5000}
    print(f"  {T:,} tick (이벤트 {'켬' if kw['events'] else '끔'}), {every:,} tick 마다 검사 — 새 프로세스에서 실행",
          flush=True)
    r = _map_pool(task_stability, [kw], 2)[0]     # 항상 새 프로세스 (RSS 를 깨끗하게 재려고)
    r.update(judge_stability(r))
    return r


def _rss_growth(pts: list, lo_tick: float) -> float | None:
    """lo_tick 이후 점들에서 (끝 10% 최대 RSS − 처음 10% 최대 RSS) / 처음 값."""
    after = [p for p in pts if p["tick"] >= lo_tick]
    if len(after) < 2:
        return None
    k = max(1, len(after) // 10)
    base = max(p["rss_mb"] for p in after[:k])
    return (max(p["rss_mb"] for p in after[-k:]) - base) / base


def judge_stability(r: dict) -> dict:
    """안정성 판정·요약 (``report`` 가 저장된 결과를 다시 쓸 때도 쓴다)."""
    T = int(r["ticks"])
    pts = r.get("points") or []
    g = r.get("rss_growth_after_warmup")
    g_half = _rss_growth(pts, 0.5 * T)
    ok_mem = g is not None and g < 0.05
    ok = r.get("crash") is None and not r.get("problems") and ok_mem and r["ticks_done"] == T
    ants = [p["ants"] for p in pts]
    pct = (lambda v: f"{100 * v:+.1f}%" if v is not None else "?")
    summary = (f"{r['ticks_done']:,}/{T:,} tick, {r['elapsed_sec']:,.0f}초 ({r['tps']:,.0f} tick/초); "
               f"크래시 {'있음' if r.get('crash') else '없음'}, NaN/범위 문제 {len(r.get('problems') or [])}회, "
               f"RSS {pts[0]['rss_mb'] if pts else 0:.0f}→{pts[-1]['rss_mb'] if pts else 0:.0f}MB "
               f"(앞 {r['warmup_ticks']:,} tick 이후 증가 {pct(g)}, 기준 < 5%; 후반 50% 동안 {pct(g_half)}); "
               f"개미 수 범위 {min(ants) if ants else 0}~{max(ants) if ants else 0}")
    ext = r.get("extinctions")
    if ext:
        shown = ", ".join(f"{t:,}" for t in ext[:5]) + (" …" if len(ext) > 5 else "")
        summary += f"; 군집 멸종 {len(ext)}회 (tick {shown}) — 그때마다 초기 개미를 다시 넣고 계속"
    elif ext is not None:
        summary += "; 군집 멸종 없음"
    return {"rss_growth_second_half": g_half, "summary": summary,
            "accept": [{"item": "헤드리스 100만 tick 연속 실행",
                        "criterion": "크래시·NaN 없음, 앞 10%(+스냅샷 포화) 이후 RSS 증가 < 5%",
                        "result": summary, "pass": ok}]}


def _challenge_seeds(args, mp, ctype, max_ticks, seeds) -> tuple[list, list]:
    tasks = [{"map_data": mp, "ctype": ctype, "seed": s, "evolution": False, "max_ticks": max_ticks,
              "initial_ants": 300} for s in seeds]
    res = _map_pool(task_challenge, tasks, args.workers)
    return tasks, res


def bench_path(args) -> dict:
    seeds = _seeds(args, 10, 3)
    mx = args.ticks or (6000 if args.quick else 10000)
    _, res = _challenge_seeds(args, "open_field", "path", mx, seeds)
    recs = [r["record"] if r["success"] else None for r in res]
    within = [r is not None and r <= 3000 for r in recs]
    k = sum(within)
    ok = k >= math.ceil(PASS_FRACTION * len(seeds))
    vals = [r for r in recs if r is not None]
    med = float(np.median(vals)) if vals else None
    summary = (f"시드 {len(seeds)}개 경로 안정 tick: " + ", ".join(_fmt_ticks(r) for r in recs)
               + f" → 3,000 안 {k}/{len(seeds)}, 중앙값 {_fmt_ticks(med)}")
    return {"seeds": seeds, "records": recs, "results": res, "median": med, "within": k, "summary": summary,
            "accept": [{"item": "경로 형성 (평지 150셀, 개미 300, 진화 끔)",
                        "criterion": f"3,000 tick 안 경로 안정 (시드의 {int(100 * PASS_FRACTION)}% 이상)",
                        "result": summary, "pass": ok}]}


def bench_detour(args) -> dict:
    seeds = _seeds(args, 10, 3)
    mx = args.ticks or (10000 if args.quick else 20000)
    _, res = _challenge_seeds(args, "open_field", "detour", mx, seeds)
    recs = [r["record"] if r["success"] else None for r in res]
    within = [r is not None and r <= 5000 for r in recs]
    k = sum(within)
    ok = k >= math.ceil(PASS_FRACTION * len(seeds))
    vals = [r for r in recs if r is not None]
    med = float(np.median(vals)) if vals else None
    first = [r["stable_tick"] for r in res]
    summary = (f"시드 {len(seeds)}개 재안정 tick: " + ", ".join(_fmt_ticks(r) for r in recs)
               + f" → 5,000 안 {k}/{len(seeds)}, 중앙값 {_fmt_ticks(med)} (첫 안정: "
               + ", ".join(_fmt_ticks(v) for v in first) + ")")
    return {"seeds": seeds, "records": recs, "first_stable": first, "results": res, "median": med, "within": k,
            "summary": summary,
            "accept": [{"item": "우회 (안정 뒤 중간을 벽으로)",
                        "criterion": f"5,000 tick 안 다시 경로 안정 (시드의 {int(100 * PASS_FRACTION)}% 이상)",
                        "result": summary, "pass": ok}]}


def bench_bridge(args) -> dict:
    seeds = _seeds(args, 20, 4)
    mx = args.ticks or (3000 if args.quick else 15000)
    _, res = _challenge_seeds(args, "double_bridge", "double_bridge", mx, seeds)
    succ = [bool(r["success"]) for r in res]
    k = sum(succ)
    need = math.ceil(0.75 * len(seeds))
    ok = k >= need
    recs = [r["record"] for r in res]
    late_kw = {"map_data": "double_bridge_late", "ctype": "double_bridge_late", "seed": seeds[0], "evolution": False,
               "max_ticks": 8000 if args.quick else 40000, "initial_ants": 300}
    late = task_challenge(late_kw) if not args.quick else None
    summary = (f"짧은 다리 80% 달성 {k}/{len(seeds)} 시드 (기준 {need}/{len(seeds)}); 달성 tick: "
               + ", ".join(_fmt_ticks(r) for r in recs))
    if late is not None:
        summary += (f"; 늦게 열림(시드 {seeds[0]}): 문 열림 {_fmt_ticks(late['gate_tick'])} tick, "
                    f"{late['status_text']}")
    return {"seeds": seeds, "success": succ, "records": recs, "results": res, "late": late, "summary": summary,
            "accept": [{"item": "이중 다리", "criterion": "시드 20개 중 15개 이상 짧은 다리 비율 80%",
                        "result": summary, "pass": ok}]}


def bench_evolution(args) -> dict:
    seeds = _seeds(args, 5, 2)
    T = args.ticks or (10000 if args.quick else 200000)
    tasks = [{"map": m, "seed": s, "ticks": T} for m in ("rich", "barren") for s in seeds]
    res = _map_pool(task_eco_genes, tasks, args.workers)
    out = {"ticks": T, "seeds": seeds, "results": res}
    out.update(judge_evolution(res, T, seeds))
    return out


EVO_MIN_SURVIVORS = 3      # 진화 판정에 필요한 맵별 생존 시드 수 (멸종 시드의 유전자 평균은 마지막 몇 마리 값이라 뺀다)


def judge_evolution(res: list, T: int, seeds: list) -> dict:
    """진화 결과 판정. 멸종한 시드는 평균에서 빼고(마지막 생존 몇 마리의 값일 뿐), 맵별 생존 시드가
    ``EVO_MIN_SURVIVORS`` 보다 적으면 판정 불가(미달)로 본다. ``report`` 가 저장된 결과를 다시 판정할 때도 쓴다."""
    key = "explore_all_tail"
    by = {m: [r for r in res if r["map"] == m] for m in ("rich", "barren")}
    alive = {m: [r for r in by[m] if not r.get("extinct")] for m in by}

    def _mean(rows, k):
        return float(np.mean([r[k] for r in rows])) if rows else float("nan")

    mr, mb = _mean(alive["rich"], key), _mean(alive["barren"], key)
    wr, wb = _mean(alive["rich"], "explore_worker_tail"), _mean(alive["barren"], "explore_worker_tail")
    pairs = [(a, b) for a, b in zip(by["rich"], by["barren"]) if not a.get("extinct") and not b.get("extinct")]
    paired = sum(b[key] > a[key] for a, b in pairs)
    need = {m: min(EVO_MIN_SURVIVORS, len(by[m])) for m in by}          # quick(시드 2개)는 2개
    enough = all(len(alive[m]) >= max(1, need[m]) for m in by)
    ok = bool(enough and mb > mr)
    ext = {m: len(by[m]) - len(alive[m]) for m in by}
    summary = (f"{T:,} tick, 시드 {len(seeds)}개, 탐험 유전자 평균(전체 계급, 마지막 10% 시간 평균, 생존 시드만): "
               f"풍족한 땅 {mr:.3f} / 황무지 {mb:.3f} (차이 {mb - mr:+.3f}; 둘 다 생존한 시드 중 황무지가 높음 "
               f"{paired}/{len(pairs)}); 일개미만: {wr:.3f} / {wb:.3f}; 초기값 0.200; "
               f"멸종 풍족한 땅 {ext['rich']}/{len(by['rich'])}, 황무지 {ext['barren']}/{len(by['barren'])}")
    for m in ("rich", "barren"):
        summary += f"; {m} 최종 개체 수 " + ",".join(str(r["final_pop"]) for r in by[m])
    if not enough:
        summary += f" — 판정 불가: 맵별 생존 시드가 {min(need.values())}개 미만"
    return {"rich_mean": mr, "barren_mean": mb, "diff": mb - mr, "paired_barren_higher": paired,
            "extinct": ext, "summary": summary,
            "accept": [{"item": "진화: 풍족한 땅 vs 황무지 (200,000 tick)",
                        "criterion": "탐험 유전자 평균이 황무지에서 더 높음 (시드 5개 평균)", "result": summary,
                        "pass": ok}]}


def bench_anteater(args) -> dict:
    seeds = _seeds(args, 3, 1)
    T = args.ticks or (10000 if args.quick else 60000)
    tasks = [{"map": "empty", "seed": s, "ticks": T, "anteater_every": e} for e in (0, 5000) for s in seeds]
    res = _map_pool(task_eco_genes, tasks, args.workers)
    out = {"ticks": T, "seeds": seeds, "results": res}
    out.update(judge_anteater(res, T, seeds))
    return out


ANTEATER_MIN_SURVIVORS = 2   # 개미핥기 판정에 필요한 조건별 생존 시드 수 (멸종한 판은 뒤 절반이 개미 0 이라 뺀다)


def judge_anteater(res: list, T: int, seeds: list) -> dict:
    """개미핥기 판정. 멸종한 판은 평균에서 빼고(멸종 뒤 구간은 개체 수 0 → 비율 0 으로 들어가 비교를 왜곡),
    조건별 생존 판이 ``ANTEATER_MIN_SURVIVORS`` 보다 적으면 판정 불가(미달). ``report`` 도 쓴다."""
    off_all = [r for r in res if r["anteater_every"] == 0]
    on_all = [r for r in res if r["anteater_every"] > 0]
    off = [r for r in off_all if not r.get("extinct")]
    on = [r for r in on_all if not r.get("extinct")]

    def _mean(rows, k):
        return float(np.mean([r[k] for r in rows])) if rows else float("nan")

    s_off, s_on = _mean(off, "soldier_ratio_half"), _mean(on, "soldier_ratio_half")
    a_off, a_on = _mean(off, "aggr_all_half"), _mean(on, "aggr_all_half")
    need = min(ANTEATER_MIN_SURVIVORS, len(off_all), len(on_all))
    enough = len(off) >= max(1, need) and len(on) >= max(1, need)
    ok = bool(enough and s_on > s_off and a_on > a_off)
    summary = (f"{T:,} tick, 시드 {len(seeds)}개 (뒤 절반 시간 평균, 생존한 판만): 병정 비율 없음 {100 * s_off:.1f}% / "
               f"개미핥기 {100 * s_on:.1f}%, 공격성 평균 없음 {a_off:.3f} / 개미핥기 {a_on:.3f}; "
               f"소환 횟수 {[r['anteaters'] for r in on_all]}; 멸종 없음 {len(off_all) - len(off)}/{len(off_all)}, "
               f"개미핥기 {len(on_all) - len(on)}/{len(on_all)}; 최종 개체 수 없음 "
               + ",".join(str(r["final_pop"]) for r in off_all) + " / 개미핥기 "
               + ",".join(str(r["final_pop"]) for r in on_all))
    if not enough:
        summary += (f" — 판정 불가: 군집 멸종 (생존 없음 {len(off)}/{len(off_all)}, 개미핥기 {len(on)}/{len(on_all)}, "
                    f"조건별 {need}판 이상 필요)")
    return {"soldier_off": s_off, "soldier_on": s_on, "aggr_off": a_off, "aggr_on": a_on,
            "survivors": {"off": len(off), "on": len(on)}, "summary": summary,
            "accept": [{"item": "개미핥기 5,000 tick 마다 소환", "criterion": "없을 때보다 병정 비율과 공격성 평균이 높음 "
                        "(생존한 판끼리 비교)", "result": summary, "pass": ok}]}


def bench_evo_off(args) -> dict:
    from ant_kingdom.backend import to_numpy
    from ant_kingdom.config import GENE_NAMES
    from ant_kingdom.sim import Simulation
    T = args.ticks or (5000 if args.quick else 30000)
    cfg = _cfg(evolution=False)
    sim = Simulation(cfg, "empty", seed=3)
    m0, s0 = sim.colony_gene_stats(0)
    born0 = sim.colonies[0].born_total
    sim.step(T)
    m1, s1 = sim.colony_gene_stats(0)
    A = sim.ants
    g = to_numpy(A.genes[:A.n_hi])[to_numpy(A.alive[:A.n_hi])]
    ref = sim.colonies[0].blueprint.gene_mean
    caste = to_numpy(A.caste[:A.n_hi])[to_numpy(A.alive[:A.n_hi])]
    dev = float(np.abs(g - ref[caste]).max()) if g.size else 0.0
    born = sim.colonies[0].born_total - born0
    ok = dev == 0.0 and float(np.abs(m1 - m0).max()) < 1e-9 and float(s1.max()) == 0.0
    summary = (f"{T:,} tick, 새로 태어난 개미 {born}마리, 살아 있는 {len(g)}마리: 설계도 평균과의 최대 차이 {dev:.2e}, "
               f"평균 변화 최대 {float(np.abs(m1 - m0).max()):.2e}, 표준편차 최대 {float(s1.max()):.2e}")
    return {"ticks": T, "born": int(born), "alive": int(len(g)), "max_dev": dev,
            "mean_start": dict(zip(GENE_NAMES, map(float, m0))), "mean_end": dict(zip(GENE_NAMES, map(float, m1))),
            "std_end": dict(zip(GENE_NAMES, map(float, s1))), "summary": summary,
            "accept": [{"item": "진화 끄기", "criterion": "유전자 분포(평균·표준편차) 불변", "result": summary, "pass": ok}]}


def _league_run(args, names, n_games, max_ticks):
    from ant_kingdom.league import run_league
    t0 = time.perf_counter()

    def prog(d, t):
        print(f"    [{d:>3}/{t}] {time.perf_counter() - t0:7.1f}초", flush=True)

    return run_league(names, n_games=n_games, map_data="sym_plain", base_seed=0, progress=prog,
                      workers=args.workers, max_ticks=max_ticks)


def bench_mirror(args) -> dict:
    n = args.games or (4 if args.quick else 20)
    mx = 3000 if args.quick else None
    res = _league_run(args, ["basic", "basic"], n, mx)
    d = {"games": res.games, "standings": res.standings, "max_ticks": mx}
    d.update(judge_mirror_games(d))
    return d


def judge_mirror_games(d: dict) -> dict:
    """미러전 판정 (``report`` 가 저장된 판 기록으로 다시 판정할 때도 쓴다).

    같은 설계도를 좌우 교대로 두면 "첫 설계도" 승률은 왼쪽이 늘 이겨도 정확히 50% 가 된다(짝수 판 승, 홀수 판 패).
    맵·규칙의 공정성(좌우 편향)을 보는 값은 왼쪽(군집 0) 둥지 승률이다 → 그것으로 판정하고 첫 설계도 승률은 참고로.
    """
    games = d.get("games") or []
    standings = d.get("standings") or []
    wa = next((r for r in standings if r.get("index") == 0), None) or {"win_rate": float("nan"), "wins": 0,
                                                                         "losses": 0, "draws": 0, "avg_ticks": 0.0}
    rate_a = float(wa["win_rate"])
    left_w = sum(1 for g in games if g["winner"] >= 0 and (g["winner"] == (g["b"] if g["swap"] else g["a"])))
    draws = sum(1 for g in games if g["winner"] < 0)
    left_rate = (left_w + 0.5 * draws) / max(1, len(games))
    ok = 0.4 <= left_rate <= 0.6
    reasons = {"queen": 0, "score": 0, "draw": 0}
    for g in games:
        reasons[g["reason"] if g["winner"] >= 0 else "draw"] += 1
    summary = (f"기본형 vs 기본형 {len(games)}판 (좌우 교대): 왼쪽(군집 0) 둥지 승률 {100 * left_rate:.0f}% "
               f"(왼쪽 승 {left_w}, 무 {draws}), 참고: 첫 설계도 승률 {100 * rate_a:.0f}% "
               f"(승 {wa['wins']} 패 {wa['losses']} 무 {wa['draws']}), "
               f"평균 경기 {float(wa['avg_ticks']):,.0f} tick, 사유 여왕 {reasons['queen']}·점수 {reasons['score']}·"
               f"무 {reasons['draw']}")
    return {"rate_first": rate_a, "rate_left": left_rate, "win_reasons": reasons, "summary": summary,
            "accept": [{"item": "같은 설계도끼리 20판 (좌우 교대)", "criterion": "왼쪽(군집 0) 둥지 승률 40~60%",
                        "result": summary, "pass": ok}]}


def bench_league(args) -> dict:
    n = args.games or (2 if args.quick else 10)
    mx = 3000 if args.quick else None
    res = _league_run(args, ["basic", "swarm", "elite"], n, mx)
    print(res.format_table())
    if args.out:
        res.to_csv(str(Path(args.out) / "league"))
    bad = res.balance_issues()
    st = "; ".join(f"{r['rank']}위 {r['name']} {r['wins']}승 {r['losses']}패 {r['draws']}무 ({100 * r['win_rate']:.0f}%)"
                   for r in res.standings)
    pairs = []
    for i, a in enumerate(res.names):
        for j, b in enumerate(res.names):
            if j > i:
                p = res.pair_table[i][j]
                pairs.append(f"{a}–{b} {p['wins']}-{p['losses']}-{p['draws']}")
    summary = f"쌍마다 {n}판: {st}. 쌍별: {', '.join(pairs)}. " + (
        f"밸런스 문제: {', '.join(bad)} 가(이) 모든 상대를 90% 이상 이김" if bad else "밸런스 문제 없음")
    d = res.to_dict()
    d.update({"summary": summary, "max_ticks": mx,
              "accept": [{"item": "프리셋 3종 리그전 (쌍마다 10판)",
                          "criterion": "결과 보고; 한 설계도가 모든 상대를 90% 이상 이기면 밸런스 문제",
                          "result": summary, "pass": not bad}]})
    return d


def bench_win_types(args) -> dict:
    """리그·미러 결과에서 승리 사유를 모으고, 한쪽이 없으면 대칭 협곡에서 몇 판 더 둔다."""
    out_dir = Path(args.out)
    reasons = {"queen": 0, "score": 0, "draw": 0}
    sources = []
    for name in ("league", "mirror"):
        p = out_dir / f"bench_{name}.json"
        if p.is_file():
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            except ValueError:
                continue
            if bool(d.get("quick")) != bool(args.quick):
                continue                       # quick 결과와 전체 결과를 섞지 않는다
            for g in d.get("games", []):
                reasons[g["reason"] if g["winner"] >= 0 else "draw"] += 1
            sources.append(f"{name}({len(d.get('games', []))}판)")
    extra = []
    if reasons["queen"] == 0 or reasons["score"] == 0:
        n = 2 if args.quick else 8
        mx = 3000 if args.quick else None
        tasks = []
        for g in range(n):
            pair = (("basic", "basic"), ("elite", "elite"), ("swarm", "elite"), ("basic", "elite"))[g % 4]
            tasks.append({"bp_a": pair[0], "bp_b": pair[1], "map_data": "sym_canyon", "seed": 100 + g,
                          "swap": g % 2 == 1, "max_ticks": mx})
        extra = _map_pool(task_match, tasks, args.workers)
        for r in extra:
            reasons[r["reason"] if r["winner"] >= 0 else "draw"] += 1
        sources.append(f"대칭 협곡 추가 {len(extra)}판")
    ok = reasons["queen"] > 0 and reasons["score"] > 0
    summary = (f"여왕 처치 승리 {reasons['queen']}판, 시간 종료 점수 승리 {reasons['score']}판, 무승부 {reasons['draw']}판 "
               f"(출처: {', '.join(sources) or '없음'})")
    if args.quick:
        summary += " — quick 은 제한 시간을 3,000 tick 으로 줄여 점수 승리가 쉽게 나온다"
    return {"reasons": reasons, "extra_games": extra, "sources": sources, "summary": summary,
            "accept": [{"item": "승리 유형", "criterion": "여왕 처치 승리와 시간 종료 점수 승리가 모두 실제로 나옴",
                        "result": summary, "pass": ok}]}


def bench_repro(args) -> dict:
    from ant_kingdom.backend import BACKEND_NAME, IS_GPU
    from ant_kingdom.colony import Blueprint
    from ant_kingdom.sim import Simulation
    out = {}
    with tempfile.TemporaryDirectory() as td:
        # 생태계·대전: 저장 → 불러오기 → 1,000 tick == 원본
        for mode, mp, bps in (("ecosystem", "empty", None),
                              ("battle", "sym_plain", [Blueprint.load("basic"), Blueprint.load("swarm")])):
            cfg = _cfg(evolution=True)
            if mode == "ecosystem":
                cfg.rain_enabled = cfg.anteater_enabled = cfg.season_enabled = True
                cfg.rain_interval = 800
                cfg.anteater_interval = 900
            sim = Simulation(cfg, mp, bps, mode=mode, seed=7)
            sim.step(700)
            path = os.path.join(td, f"st_{mode}")
            sim.save(path)
            sim2 = Simulation.load(path)
            same_load = sim2.state_hash() == sim.state_hash()
            sim.step(1000)
            sim2.step(1000)
            out[mode] = {"same_after_load": same_load, "same_after_1000": sim.state_hash() == sim2.state_hash(),
                         "tick": sim.tick}
        # 되돌리기: 자동 스냅샷 시점의 상태로 정확히 돌아가는가 + 그 뒤 진행도 같은가
        cfg = _cfg(snapshot_interval=200, snapshot_keep=10)
        sim = Simulation(cfg, "empty", seed=11)
        hashes = {}
        for _ in range(10):
            sim.step(200)
            hashes[sim.tick] = sim.state_hash()
        h_end = hashes[2000]
        k = [t for t, _ in sim.snapshots].index(1200)
        sim.rewind(k)
        back = sim.tick == 1200 and sim.state_hash() == hashes[1200]
        sim.step(800)
        again = sim.state_hash() == h_end
        out["rewind"] = {"exact": back, "replay_equal": again, "snapshots_after": [t for t, _ in sim.snapshots]}
    ok = all(v["same_after_load"] and v["same_after_1000"] for k, v in out.items() if k != "rewind") \
        and out["rewind"]["exact"] and out["rewind"]["replay_equal"]
    summary = (f"백엔드 {BACKEND_NAME}: 생태계(비·계절·개미핥기 켬) 저장→불러오기 "
               f"{'같음' if out['ecosystem']['same_after_load'] else '다름'}, +1,000 tick "
               f"{'같음' if out['ecosystem']['same_after_1000'] else '다름'}; 대전 "
               f"{'같음' if out['battle']['same_after_1000'] else '다름'}; 되돌리기 정확 "
               f"{'예' if out['rewind']['exact'] else '아니오'}, 되돌린 뒤 재진행 일치 "
               f"{'예' if out['rewind']['replay_equal'] else '아니오'}")
    if IS_GPU:
        summary += " (GPU 에서는 재현성 보장 대상 아님)"
    return {"checks": out, "summary": summary,
            "accept": [{"item": "저장·불러오기 재현성", "criterion": "불러와 1,000 tick 진행한 결과가 원본과 같음 (CPU)",
                        "result": summary, "pass": out["ecosystem"]["same_after_1000"] and out["battle"]["same_after_1000"]},
                       {"item": "되돌리기", "criterion": "고른 스냅샷 시점으로 정확히 돌아감",
                        "result": summary, "pass": out["rewind"]["exact"] and out["rewind"]["replay_equal"]}],
            "pass": ok}


BENCHES = {
    "perf": bench_perf, "stability": bench_stability, "path": bench_path, "detour": bench_detour,
    "bridge": bench_bridge, "evolution": bench_evolution, "anteater": bench_anteater, "evo_off": bench_evo_off,
    "mirror": bench_mirror, "league": bench_league, "win_types": bench_win_types, "repro": bench_repro,
}


# ===========================================================================
# 실행·저장
# ===========================================================================
def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def run_one(name: str, args) -> dict:
    from ant_kingdom.backend import BACKEND_NAME
    print(f"\n=== {name} {'(quick)' if args.quick else ''} ===", flush=True)
    t0 = time.perf_counter()
    res = BENCHES[name](args)
    res["name"] = name
    res["quick"] = bool(args.quick)
    res["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    res.setdefault("backend", BACKEND_NAME)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"bench_{name}.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(_jsonable(res), f, ensure_ascii=False, indent=1)
    for a in res.get("accept", []):
        mark = "통과" if a["pass"] is True else ("미달" if a["pass"] is False else "해당 없음")
        print(f"  [{mark}] {a['item']} — 기준: {a['criterion']}")
    print(f"  요약: {res.get('summary', '')}")
    print(f"  ({res['elapsed_sec']:,.1f}초, 저장: {p})", flush=True)
    return res


def write_acceptance(results: list, args) -> Path:
    from ant_kingdom.backend import BACKEND_NAME
    lines = ["# 수용 기준 자체 검증 (명세 12장)", "",
             f"- 실행: `python scripts/benchmark.py {'report' if args.name == 'report' else 'all'}{' --quick' if args.quick else ''}`"
             f" (백엔드 {BACKEND_NAME}, CPU {os.cpu_count()}코어, workers {args.workers})",
             f"- 생성: {time.strftime('%Y-%m-%d %H:%M')}" + (" — **quick 모드: 수치는 판정용이 아님**" if args.quick else ""),
             "", "| 항목 | 기준 | 결과 | 판정 |", "|---|---|---|---|",
             "| `python -m ant_kingdom` 실행 | CuPy 없으면 NumPy 자동 전환·백엔드 표시 | UI 담당 확인 항목 | — |"]
    for r in results:
        for a in r.get("accept", []):
            mark = "통과" if a["pass"] is True else ("**미달**" if a["pass"] is False else "해당 없음")
            res = str(a["result"]).replace("|", "/").replace("\n", " ")
            lines.append(f"| {a['item']} | {a['criterion']} | {res} | {mark} |")
    lines += ["", "각 항목의 원자료는 같은 폴더의 `bench_<항목>.json` 에 있다."]
    p = Path(args.out) / "acceptance.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="개미 왕국 긴 시나리오 벤치마크 (명세 12장)")
    ap.add_argument("name", choices=BENCH_NAMES + ("all", "report"), help="항목")
    ap.add_argument("--quick", action="store_true", help="짧게 (스모크 테스트)")
    ap.add_argument("--seeds", default=None, help="시드 개수 N (1..N) 또는 쉼표 목록")
    ap.add_argument("--workers", type=int, default=1, help="병렬 프로세스 수")
    ap.add_argument("--out", default="results", help="결과 폴더 (기본 results)")
    ap.add_argument("--ticks", type=int, default=None, help="tick 수 덮어쓰기 (stability/evolution/anteater/evo_off 등)")
    ap.add_argument("--games", type=int, default=None, help="판 수 덮어쓰기 (mirror/league)")
    ap.add_argument("--no-events", action="store_true", help="stability: 비·계절·개미핥기 끄기 (기본 켬)")
    args = ap.parse_args(argv)
    if args.name == "report":
        results = []
        for n in BENCH_NAMES:
            p = Path(args.out) / f"bench_{n}.json"
            if p.is_file():
                d = json.loads(p.read_text(encoding="utf-8"))
                if n == "evolution" and d.get("results"):
                    d.update(judge_evolution(d["results"], d.get("ticks", 0), d.get("seeds", [])))   # 현재 규칙으로 다시 판정
                elif n == "stability" and d.get("points"):
                    d.update(judge_stability(d))
                elif n == "anteater" and d.get("results"):
                    d.update(judge_anteater(d["results"], d.get("ticks", 0), d.get("seeds", [])))
                elif n == "mirror" and d.get("games"):
                    d.update(judge_mirror_games(d))
                results.append(d)
            else:
                results.append({"name": n, "accept": [{"item": n, "criterion": "-", "result": "아직 실행하지 않음",
                                                        "pass": None}]})
        args.quick = any(r.get("quick") for r in results)
        p = write_acceptance(results, args)
        print(Path(p).read_text(encoding="utf-8"))
        return 0
    names = list(BENCH_NAMES) if args.name == "all" else [args.name]
    results = []
    for n in names:
        try:
            results.append(run_one(n, args))
        except Exception as e:  # 한 항목이 깨져도 나머지는 돈다 (all)
            import traceback
            traceback.print_exc()
            results.append({"name": n, "error": f"{type(e).__name__}: {e}",
                            "accept": [{"item": n, "criterion": "-", "result": f"오류: {e}", "pass": False}]})
            if args.name != "all":
                return 1
    if args.name == "all":
        p = write_acceptance(results, args)
        print(f"\n수용 기준 표: {p}")
        print(Path(p).read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
