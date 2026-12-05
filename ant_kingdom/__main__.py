"""실행 진입점: ``python -m ant_kingdom``.

예)
  python -m ant_kingdom                               # 화면 (생태계, 빈 맵)
  python -m ant_kingdom --mode battle --map sym_canyon
  python -m ant_kingdom --backend numpy --ants 2000
  python -m ant_kingdom --headless --ticks 5000 --report-every 1000
  python -m ant_kingdom --screenshot shot.png --frames 120   # 120 프레임 뒤 스크린샷 저장 후 종료
"""
from __future__ import annotations

import argparse
import os
import sys
import time


def _parse(argv=None):
    p = argparse.ArgumentParser(prog="python -m ant_kingdom",
                                description="개미 왕국 — 진화하는 개미 군집 시뮬레이션")
    p.add_argument("--backend", choices=("auto", "numpy", "cupy"), default=None,
                   help="배열 백엔드 (기본 auto: CuPy 가 되면 CuPy, 아니면 NumPy)")
    p.add_argument("--map", default=None, help="맵 프리셋 이름(예: empty, sym_plain) 또는 맵 JSON 경로")
    p.add_argument("--seed", type=int, default=None, help="난수 시드")
    p.add_argument("--ants", type=int, default=None, help="초기 개미 수 (생태계·도전 과제, 10~5000)")
    p.add_argument("--mode", choices=("ecosystem", "battle", "challenge"), default="ecosystem",
                   help="시작 모드")
    p.add_argument("--load", default=None, help="저장한 전체 상태(.json/.npz) 불러오기")
    p.add_argument("--headless", action="store_true", help="화면 없이 실행하고 tick/초·개체 수를 출력")
    p.add_argument("--ticks", type=int, default=10000, help="--headless 에서 돌릴 tick 수")
    p.add_argument("--report-every", type=int, default=1000, help="--headless 보고 간격 (tick)")
    p.add_argument("--width", type=int, default=1600, help="창 너비")
    p.add_argument("--height", type=int, default=900, help="창 높이")
    p.add_argument("--screenshot", default=None, help="N 프레임 뒤 스크린샷을 이 경로에 저장하고 종료")
    p.add_argument("--frames", type=int, default=120, help="--screenshot 까지의 프레임 수")
    p.add_argument("--font-size", type=int, default=15, help="글자 크기")
    p.add_argument("--no-vsync", action="store_true", help="수직 동기화 끄기")
    p.add_argument("--render-scale", type=float, default=None,
                   help="월드 뷰 해상도 배율 0.25~1 (기본: 자동 — 프레임이 30 fps 아래면 75%%·50%% 로 낮춤; "
                        "--screenshot 에서는 1)")
    return p.parse_args(argv)


def run_headless(args) -> int:
    from .backend import BACKEND_NAME, BACKEND_NOTE
    from .config import Config
    from .sim import Simulation

    cfg = Config()
    if args.ants is not None:
        cfg.initial_ants = int(args.ants)
    try:
        if args.load:
            sim = Simulation.load(args.load)
        else:
            sim = Simulation(cfg, args.map, mode=args.mode, seed=args.seed)
    except (OSError, ValueError, KeyError) as e:
        what = f"저장 파일 '{args.load}'" if args.load else f"맵 '{args.map}'"
        print(f"{what} 을(를) 불러오지 못했습니다: {e}", file=sys.stderr)
        return 2
    note = f" ({BACKEND_NOTE})" if BACKEND_NOTE else ""
    print(f"개미 왕국 헤드리스 — 백엔드 {BACKEND_NAME}{note}, 모드 {sim.mode}, "
          f"맵 {sim.map_data.get('name', '?')}, 시드 {sim.cfg.seed}, 개미 {sim.ants.count}")
    every = max(1, int(args.report_every))
    total = max(0, int(args.ticks))
    t0 = time.perf_counter()
    last_t, last_tick = t0, sim.tick
    done = 0
    while done < total and not sim.finished:
        n = min(every, total - done)
        sim.step(n)
        done += n
        now = time.perf_counter()
        tps = (sim.tick - last_tick) / max(1e-9, now - last_t)
        last_t, last_tick = now, sim.tick
        cols = " | ".join(f"{c.name}: 개미 {int(c.counts.sum())} (일 {c.counts[0]} 병 {c.counts[1]} 정 {c.counts[2]}) "
                          f"알 {c.n_eggs} 저장고 {c.storage:.0f}" for c in sim.colonies)
        print(f"tick {sim.tick:>8,}  {tps:8.1f} tick/초  {cols}", flush=True)
    el = time.perf_counter() - t0
    print(f"끝: {done:,} tick, {el:.1f}초, 평균 {done / max(1e-9, el):.1f} tick/초")
    if sim.finished and sim.result:
        print(f"대전 결과: {sim.result}")
    return 0


def main(argv=None) -> int:
    args = _parse(argv)
    if args.backend:
        os.environ["ANT_KINGDOM_BACKEND"] = args.backend      # backend 를 import 하기 전에 정한다
    if args.headless:
        return run_headless(args)
    try:
        import dearpygui.dearpygui  # noqa: F401
    except Exception as e:
        print("Dear PyGui 를 불러올 수 없습니다: "
              f"{type(e).__name__}: {e}\n"
              "  설치:  pip install -r requirements.txt   (또는 pip install dearpygui)\n"
              "  화면 없이 실행하려면:  python -m ant_kingdom --headless --ticks 10000", file=sys.stderr)
        return 2
    from .ui.app import App

    scale = args.render_scale
    if scale is None and args.screenshot:
        scale = 1.0                     # 스크린샷은 늘 같은 해상도로
    app = App(width=args.width, height=args.height, map_name=args.map, seed=args.seed, ants=args.ants,
              mode=args.mode, load=args.load, font_size=args.font_size,
              vsync=not args.no_vsync and not args.screenshot, render_scale=scale)
    try:
        if args.screenshot:
            app.run(screenshot=args.screenshot, screenshot_frame=max(1, int(args.frames)))
            ok = os.path.exists(args.screenshot)
            print(f"스크린샷 {'저장' if ok else '실패'}: {args.screenshot}")
            return 0 if ok else 1
        app.run()
    finally:
        app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
