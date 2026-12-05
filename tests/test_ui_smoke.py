"""UI 연기 테스트 (Dear PyGui). 화면(DISPLAY)이 없으면 건너뛴다.

가상 화면에서 돌리기:
  xvfb-run -a -s "-screen 0 1600x900x24" python -m pytest tests/test_ui_smoke.py -q

앱을 한 번 띄워 모든 탭을 오가고, 그리기 도구·줌·이동·선택·단축키·저장/불러오기·스크린샷·
설계도 에디터·설정 창·리그를 메서드로 직접 호출해 오류가 없는지 본다.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) and sys.platform.startswith("linux"):
    pytest.skip("화면(DISPLAY)이 없어 UI 테스트를 건너뜁니다 (xvfb-run 으로 실행하세요)", allow_module_level=True)

dpg = pytest.importorskip("dearpygui.dearpygui")

from ant_kingdom.backend import to_numpy  # noqa: E402
from ant_kingdom.colony import Blueprint  # noqa: E402
from ant_kingdom.config import EMPTY, MUD, WALL, WATER  # noqa: E402


def frames(app, n=1):
    for _ in range(n):
        app.frame_once()


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    home = tmp_path_factory.mktemp("home")
    work = tmp_path_factory.mktemp("work")
    old_env = os.environ.get("ANT_KINGDOM_HOME")
    old_cwd = os.getcwd()
    os.environ["ANT_KINGDOM_HOME"] = str(home)
    os.chdir(work)                                   # saves/, screenshots/, results/ 는 여기에
    from ant_kingdom.ui.app import App
    a = App(width=1400, height=860, ants=300, vsync=False)
    assert a.render_auto                             # 기본값: 뷰 해상도 자동
    a.set_render_scale(1.0)                          # 테스트는 고정 배율로 (자동 조절은 따로 시험)
    a.work_dir = work
    a.home_dir = home
    frames(a, 5)
    yield a
    a.close()
    os.chdir(old_cwd)
    if old_env is None:
        os.environ.pop("ANT_KINGDOM_HOME", None)
    else:
        os.environ["ANT_KINGDOM_HOME"] = old_env


def no_errors(app):
    errs = list(app.errors)
    app.errors.clear()
    assert errs == []


def test_starts_and_runs(app):
    assert app.mode == "ecosystem"
    t0 = app.sim.tick
    app.set_playing(True)
    app.set_speed(0)
    frames(app, 20)
    assert app.sim.tick > t0
    assert (app.view_w, app.view_h) == app._tex_size
    no_errors(app)


def test_render_scale(app):
    app.set_mode("ecosystem")
    app.set_render_scale(0.5)
    frames(app, 3)
    assert app._tex_size == app.tex_dims()
    assert abs(app._tex_size[0] - app.view_w * 0.5) <= 1
    # 화면 좌표 변환은 배율과 무관 (표시 크기 기준)
    wx, wy = app.view_to_world(app.view_w / 2, app.view_h / 2)
    assert (wx, wy) == pytest.approx((app.session.camera.cx, app.session.camera.cy))
    app.set_render_scale(1.0)
    frames(app, 2)
    assert app._tex_size == (app.view_w, app.view_h)
    no_errors(app)


def test_all_tabs(app):
    for mode in ("battle", "challenge", "editor", "league", "ecosystem"):
        app.set_mode(mode)
        frames(app, 6)
        assert app.mode == mode
        if mode in ("battle", "challenge", "ecosystem"):
            assert app.sim is not None and app.sim.mode == mode
    assert len(app.sim.colonies) == 1
    app.set_mode("battle")
    frames(app, 3)
    assert len(app.sim.colonies) == 2
    app.set_mode("ecosystem")
    frames(app, 2)
    no_errors(app)


def test_view_coordinates_zoom_pan(app):
    app.set_mode("ecosystem")
    frames(app, 1)
    app.fit_view()
    for sx, sy in ((0.0, 0.0), (app.view_w / 2, app.view_h / 2), (123.5, 77.25)):
        wx, wy = app.view_to_world(sx, sy)
        bx, by = app.world_to_view(wx, wy)
        assert bx == pytest.approx(sx, abs=1e-6) and by == pytest.approx(sy, abs=1e-6)
    # 휠 줌: 마우스 아래 점이 그대로
    sx, sy = app.view_w * 0.3, app.view_h * 0.6
    before = app.view_to_world(sx, sy)
    z0 = app.session.camera.zoom
    app.zoom_view(3, sx, sy)
    assert app.session.camera.zoom > z0
    assert app.view_to_world(sx, sy) == pytest.approx(before, abs=1e-6)
    # 화면 이동: 오른쪽으로 40픽셀 끌면 세상 좌표는 40/zoom 만큼 왼쪽 것이 보인다
    cx = app.session.camera.cx
    app.pan_view(40, 0)
    assert app.session.camera.cx == pytest.approx(cx - 40 / app.session.camera.zoom, abs=1e-6)
    app.fit_view()
    frames(app, 2)
    no_errors(app)


def test_drawing_tools(app):
    app.set_mode("ecosystem")
    app.set_playing(False)
    frames(app, 1)
    app.fit_view()
    world = app.sim.world
    app.left.set_tool("wall")
    assert app.tool == "wall"
    app.brush = 6
    sx, sy = app.view_w * 0.25, app.view_h * 0.25
    wx, wy = app.view_to_world(sx, sy)
    app.apply_tool(sx, sy, press=True)
    assert int(to_numpy(world.terrain)[int(wy), int(wx)]) == WALL
    # 끌기: 이전 월드 좌표에서 지금 위치까지 이어 칠한다
    ex, ey = sx + 120, sy + 10
    app.apply_tool(ex, ey, press=False, prev=(wx, wy))
    mx, my = app.view_to_world((sx + ex) / 2, (sy + ey) / 2)
    assert int(to_numpy(world.terrain)[int(my), int(mx)]) == WALL
    # 물·진흙·지우개
    for tool, val in (("water", WATER), ("mud", MUD), ("erase", EMPTY)):
        app.left.set_tool(tool)
        app.apply_tool(sx, sy, press=True)
        assert int(to_numpy(world.terrain)[int(wy), int(wx)]) == val
    # 먹이
    app.left.set_tool("food")
    fx, fy = app.view_w * 0.7, app.view_h * 0.7
    fwx, fwy = app.view_to_world(fx, fy)
    before = float(to_numpy(world.food)[int(fwy), int(fwx)])
    app.apply_tool(fx, fy, press=True)
    assert float(to_numpy(world.food)[int(fwy), int(fwx)]) > before
    # 페로몬 지우개
    app.left.set_tool("phero_erase")
    app.apply_tool(fx, fy, press=True)
    assert float(to_numpy(world.phero)[:, :, int(fwy), int(fwx)].sum()) == 0.0
    # 둥지 옮기기
    app.left.set_tool("nest")
    nx, ny = app.view_w * 0.6, app.view_h * 0.4
    nwx, nwy = app.view_to_world(nx, ny)
    app.apply_tool(nx, ny, press=True)
    assert app.sim.colonies[0].nest[0] == pytest.approx(nwx, abs=2.0)
    # 개미핥기 소환
    app.left.set_tool("anteater")
    n0 = int(app.sim.events.n_pred_alive)
    app.apply_tool(app.view_w * 0.2, app.view_h * 0.8, press=True)
    assert int(app.sim.events.n_pred_alive) == n0 + 1
    # 좌우 대칭
    app.mirror_map()
    t = to_numpy(world.terrain)
    assert np.array_equal(t[:, : world.W // 2], t[:, ::-1][:, : world.W // 2])
    frames(app, 3)
    app.left.set_tool("select")
    no_errors(app)


def test_select_follow_trail(app):
    app.set_mode("ecosystem")
    app.set_playing(True)
    app.set_speed(0)
    frames(app, 2)
    sess = app.session
    alive = np.flatnonzero(to_numpy(app.sim.ants.alive))
    slot = int(alive[0])
    px, py = (float(v) for v in to_numpy(app.sim.ants.pos)[slot])
    sx, sy = app.world_to_view(px, py)
    app.left.set_tool("select")
    app.apply_tool(sx, sy, press=True)
    assert sess.sel_slot >= 0
    picked = sess.sel_slot
    p2 = to_numpy(app.sim.ants.pos)[picked]
    assert np.hypot(p2[0] - px, p2[1] - py) <= max(4.0, 24.0 / sess.camera.zoom) + 1e-6
    app.toggle_follow()
    assert sess.follow
    frames(app, 25)
    if sess.sel_dead is None:
        assert len(sess.trail) >= 2
        p = to_numpy(app.sim.ants.pos)[sess.sel_slot]
        assert sess.camera.cx == pytest.approx(float(p[0]), abs=1.5)
    app.on_key(dpg.mvKey_F, ctrl=False)              # F: 따라가기 끄기
    assert not sess.follow
    no_errors(app)


def test_selected_ant_death_shown(app):
    from ant_kingdom.backend import xp
    from ant_kingdom.config import DEATH_PREDATOR
    app.set_mode("ecosystem")
    app.set_playing(False)
    frames(app, 1)
    sess = app.session
    alive = np.flatnonzero(to_numpy(app.sim.ants.alive))
    slot = int(alive[-1])
    sess.select(slot)
    app.ant_panel.reset()
    app.sim.kill_ants(xp.asarray([slot]), DEATH_PREDATOR)
    app.step_once()                                    # tick 콜백이 사망을 알아챈다
    frames(app, 1)
    app.ant_panel.update(sess)
    assert sess.sel_dead is not None and sess.sel_dead["cause"] == "포식자"
    assert "사망" in dpg.get_value(app.ant_panel.txt_dead)
    sess.select(-1)
    app.ant_panel.reset()
    no_errors(app)


def test_hotkeys(app):
    app.set_mode("ecosystem")
    frames(app, 1)
    # 키 처리기는 "모든 키"로 등록돼야 한다 (DPG 2.x 에서 key=-1 이면 아무 키도 오지 않는다)
    kinds = {}
    for h in dpg.get_item_children(app.handlers, 1) or []:
        kinds[dpg.get_item_type(h)] = dpg.get_item_configuration(h).get("key", None)
    key_cfg = [v for k, v in kinds.items() if "KeyPress" in k]
    assert key_cfg and all(v != -1 for v in key_cfg)
    app.set_playing(True)
    app.on_key(dpg.mvKey_Spacebar, ctrl=False)
    assert not app.playing
    t = app.sim.tick
    app.on_key(dpg.mvKey_Period, ctrl=False)
    assert app.sim.tick == t + 1
    keys = [dpg.mvKey_1, dpg.mvKey_2, dpg.mvKey_3, dpg.mvKey_4, dpg.mvKey_5, dpg.mvKey_6, dpg.mvKey_7]
    for i, k in enumerate(keys):
        app.on_key(k, ctrl=False)
        assert app.speed_idx == i
    assert app.speed is None                           # 7 = 최대
    app.on_key(keys[0], ctrl=False)
    assert app.speed == 1
    for k, name in ((dpg.mvKey_P, "pheromone"), (dpg.mvKey_T, "territory"), (dpg.mvKey_G, "gene_color")):
        v = getattr(app.ov, name)
        app.on_key(k, ctrl=False)
        assert getattr(app.ov, name) == (not v)
        app.on_key(k, ctrl=False)
        assert getattr(app.ov, name) == v
    # 글 입력 중에는 단축키를 무시한다
    orig = app._typing
    app._typing = lambda: True
    try:
        app.on_key(dpg.mvKey_Spacebar, ctrl=False)
        assert not app.playing
    finally:
        app._typing = orig
    app.on_key(dpg.mvKey_Spacebar, ctrl=False)
    assert app.playing
    frames(app, 3)
    no_errors(app)


def test_speed_ticks_per_second(app):
    """2배속 = 60 tick/초 근처 (프레임이 느리면 밀린 tick 은 버리므로 상한만 엄격히 본다)."""
    app.set_mode("ecosystem")
    app.set_playing(True)
    app.set_speed(1)
    frames(app, 3)
    t0, s0 = app.sim.tick, time.perf_counter()
    frames(app, 40)
    rate = (app.sim.tick - t0) / (time.perf_counter() - s0)
    assert rate <= 60 * 1.3
    assert rate > 5
    app.set_speed(0)
    no_errors(app)


def test_save_load_state_and_map(app, tmp_path):
    app.set_mode("ecosystem")
    app.set_playing(False)
    frames(app, 1)
    app.sim.step(5)
    tick = app.sim.tick
    n = app.sim.ants.count
    p = tmp_path / "state.json"
    assert app.save_state(p)
    assert p.exists()
    app.sim.step(7)
    assert app.load_state(p)
    frames(app, 2)
    assert app.mode == "ecosystem"
    assert app.sim.tick == tick and app.sim.ants.count == n
    # 맵만 저장·불러오기
    app.sim.world.paint_terrain(10, 10, 3, WALL)
    mp = tmp_path / "mymap.json"
    assert app.save_map(mp)
    assert mp.exists()
    assert app.load_map(mp)
    frames(app, 2)
    assert int(to_numpy(app.sim.world.terrain)[10, 10]) == WALL
    # 되돌리기 (스냅샷이 있으면)
    if app.sim.snapshots:
        app.left.rewind(0)
        frames(app, 1)
    no_errors(app)


def test_screenshot(app, tmp_path):
    p = tmp_path / "shot.png"
    app.screenshot(p)
    frames(app, 4)
    assert p.exists() and p.stat().st_size > 1000
    no_errors(app)


def test_battle_scoreboard_and_result(app):
    app.set_mode("battle")
    app.set_playing(True)
    app.set_speed(6)
    frames(app, 10)
    app.sim.cfg.battle_time_limit = app.sim.tick + 3
    for _ in range(60):
        frames(app, 1)
        if app.sim.finished:
            break
    assert app.sim.finished and app.sim.result
    frames(app, 3)
    assert app.result_window.is_shown()
    app.set_mode("ecosystem")                          # 다른 탭에서는 결과 창을 닫는다
    frames(app, 1)
    assert not app.result_window.is_shown()
    app.set_speed(0)
    no_errors(app)


def test_challenge_tab(app):
    app.set_mode("challenge")
    app.set_playing(True)
    app.set_speed(3)
    frames(app, 15)
    sess = app.session
    assert sess.sim.mode == "challenge"
    if sess.runner is not None:
        assert isinstance(sess.runner.status_text, str)
    app.set_speed(0)
    no_errors(app)


def test_challenge_runner_state_survives_save_load_and_rewind(app, tmp_path):
    """과제 진행 중 전체 저장 → 불러오기: 러너 측정이 그대로 이어지고 기록 키(map_id)도 같다.
    러너 상태 없이 진행 중인 과제를 불러오면 '기록 저장 안 함', 자동 스냅샷으로 되돌리면 그때 상태로."""
    app.set_mode("challenge")
    app.set_playing(False)
    frames(app, 1)
    sess = app.session
    r = sess.runner
    assert r is not None and r.map_id == sess.map_id and "#" not in r.map_id     # 프리셋은 파일 stem
    sess.sim.cfg.snapshot_interval = 50
    sess.sim.step(120)
    st = r.get_state()
    p = tmp_path / "chal.json"
    assert app.save_state(p)
    assert app.load_state(p)
    frames(app, 1)
    s2 = app.session
    assert s2 is not sess and s2.runner is not None and s2.map_id == sess.map_id
    assert s2.runner.get_state() == st and not s2.runner.record_invalid
    assert "기록 저장 안 함" not in s2.runner.status_text
    # 되돌리기: 자동 스냅샷(50 tick 마다) 시점이면 그때 러너 상태 그대로
    s2.sim.cfg.snapshot_interval = 50
    t_load = s2.sim.tick
    s2.sim.step(130)
    snaps = [t for t, _ in s2.sim.snapshots]
    target = max(t for t in snaps if t_load < t < s2.sim.tick)
    app.left.rewind(snaps.index(target))
    frames(app, 1)
    assert s2.sim.tick == target and s2.runner._last_tick == target and not s2.runner.record_invalid
    # 러너 상태가 없는 옛 저장 파일 → 이어 받은 측정은 기록 저장 안 함
    import json as _json
    doc = _json.loads(p.read_text(encoding="utf-8"))
    doc.get("extra", {}).pop("challenge_runner", None)
    p.write_text(_json.dumps(doc), encoding="utf-8")
    assert app.load_state(p)
    frames(app, 1)
    assert app.session.runner.record_invalid and app.session.map_id == sess.map_id
    app.start_mode("challenge")
    frames(app, 1)
    no_errors(app)


def test_map_record_ids_and_blank_size(app, tmp_path):
    from ant_kingdom import mapio
    ids = {"평지": "open_field", "빈": "__blank__", "f": None}
    md, mid, lab = app._resolve_map_choice(ids, "평지", "challenge")
    assert md == "open_field" and mid == "open_field"
    old = (app.base_cfg.width, app.base_cfg.height)
    app.base_cfg.width, app.base_cfg.height = 300, 200
    try:
        from ant_kingdom.ui import app as app_mod
        ids["빈"] = app_mod.BLANK_MAP_ID
        md, mid, lab = app._resolve_map_choice(ids, "빈", "battle")
        assert (md["width"], md["height"]) == (300, 200) and mid.startswith("blank#")
        assert md["nests"][0]["x"] + md["nests"][1]["x"] == 300           # 대전 빈 맵 둥지도 거울 대칭
    finally:
        app.base_cfg.width, app.base_cfg.height = old
    f = tmp_path / "maze_copy.json"
    mapio.save_map(f, mapio.load_map("maze_easy"))
    ids["f"] = str(f)
    md, mid, lab = app._resolve_map_choice(ids, "f", "challenge")
    assert isinstance(md, dict) and mid.startswith("file:maze_copy#") and len(mid) < 40
    # 같은 이름이라도 내용이 다르면 다른 키
    d2 = mapio.load_map("maze_easy")
    d2["nests"][0]["x"] += 1
    mapio.save_map(f, d2)
    assert app._resolve_map_choice(ids, "f", "challenge")[1] != mid


def test_battle_result_window_closes_on_new_battle(app):
    app.set_mode("battle")
    app.set_playing(False)
    frames(app, 1)
    app.show_battle_result(force=True)
    frames(app, 1)
    assert app.result_window.is_shown()
    app.start_mode("battle")                             # 새 대전: 아직 안 끝났으니 옛 결과 창은 닫는다
    frames(app, 1)
    assert not app.result_window.is_shown()
    app.set_mode("ecosystem")
    frames(app, 1)
    no_errors(app)


def test_editor_budget_and_save(app):
    app.set_mode("editor")
    frames(app, 2)
    ed = app.editor
    bp = Blueprint.load("elite")
    bp.counts = [bp.counts[0] + 100, bp.counts[1], bp.counts[2]]
    ed.set_blueprint(bp)
    frames(app, 1)
    assert not ed.read_blueprint().is_within_budget(app.base_cfg)
    assert ed.save() is None                           # 예산 초과면 저장하지 않는다
    bp = Blueprint.load("basic")
    bp.name = "테스트 설계도"
    ed.set_blueprint(bp)
    frames(app, 1)
    path = ed.save()
    assert path and os.path.exists(path)
    assert str(app.home_dir) in str(path)
    names = [e["name"] for e in __import__("ant_kingdom.ui.common", fromlist=["x"]).list_blueprints()]
    assert "테스트 설계도" in names
    no_errors(app)


def test_settings_window(app):
    app.set_mode("ecosystem")
    frames(app, 1)
    app.settings.open()
    frames(app, 2)
    vals = app.settings.read_values()
    assert "evap_food" in vals and "width" in vals
    name = "evap_food"
    new = dict(vals)
    new[name] = float(vals[name]) * 0.5 + 0.0001
    changed = app.settings.apply(new)
    assert name in changed
    assert getattr(app.sim.cfg, name) == pytest.approx(new[name])
    dpg.configure_item(app.settings.win, show=False)
    frames(app, 1)
    no_errors(app)


def test_file_dialog_opens(app):
    app.set_mode("ecosystem")
    app.open_save_state_dialog()
    frames(app, 2)
    assert dpg.does_item_exist(app._dialog)
    dpg.delete_item(app._dialog)
    app._dialog = None
    frames(app, 1)
    no_errors(app)


def test_league_tab(app):
    from ant_kingdom.ui.league_tab import _league_mod
    if _league_mod() is None:
        pytest.skip("league.run_league 없음")
    app.set_mode("league")
    frames(app, 2)
    lg = app.league
    lg.set_selection(["basic", "swarm"])
    assert len(lg.selected()) == 2
    dpg.set_value(lg.in_games, 1)
    dpg.set_value(lg.in_limit, 1000)
    dpg.set_value(lg.in_workers, 1)
    assert lg.start()
    t0 = time.time()
    while lg.running and time.time() - t0 < 240:
        frames(app, 1)
    assert not lg.running
    frames(app, 3)
    assert lg.result is not None and len(lg.result.games) == 1
    paths = lg.save_csv(str(app.work_dir / "league_test"))
    assert len(paths) == 3 and all(os.path.exists(p) for p in paths)
    app.set_mode("ecosystem")
    frames(app, 1)
    no_errors(app)


def test_auto_render_scale(app):
    """뷰 해상도 자동: 프레임 비용이 크면 낮추고(크게 넘으면 두 단계), 낮춘 직후엔 다시 올리지 않으며,
    멈춘 동안은 재지 않고, 직접 고르면 자동이 꺼진다. 시간은 가짜 값으로 넣는다."""
    from ant_kingdom.ui import app as app_mod
    app.set_mode("ecosystem")
    app.set_render_scale(None)
    assert app.render_auto and app.render_scale_label() == "자동"
    assert dpg.get_value(app.left.combo_scale) == "자동"
    app.render_scale = 1.0
    app.set_playing(True)
    t = time.perf_counter() + 1000.0

    def feed(cost, seconds, fps=30):
        nonlocal t
        for _ in range(int(seconds * fps)):
            t += 1.0 / fps
            app._auto_scale(t, cost)

    feed(0.025, 4)                                    # 30 ms 미만: 그대로
    assert app.render_scale == 1.0
    feed(0.035, 4)                                    # 30~42 ms: 한 단계
    assert app.render_scale == 0.75
    feed(0.060, 4)                                    # 크게 넘음: 남은 단계 (50%)
    assert app.render_scale == 0.5
    feed(0.010, 10)                                   # 여유가 있어도 막 낮춘 해상도로는 바로 안 올림
    assert app.render_scale == 0.5
    feed(0.010, app_mod.AUTO_RAISE_BLOCK + 5)         # 차단 시간이 지나면 한 단계씩 올림
    assert app.render_scale > 0.5
    app.set_playing(False)
    s0 = app.render_scale
    feed(0.2, 10)                                     # 멈춘 동안은 재지 않는다
    assert app.render_scale == s0
    app.set_render_scale(1.0)                         # 직접 고르면 자동 끔
    assert not app.render_auto and dpg.get_value(app.left.combo_scale) == "100%"
    app.set_playing(True)
    feed(0.2, 10)
    assert app.render_scale == 1.0
    frames(app, 3)
    assert app._tex_size == app.tex_dims()
    no_errors(app)


def test_texture_parked_on_editor_and_league(app):
    """편집기·리그 탭에서는 월드 텍스처를 1×1 로 줄였다가(숨은 텍스처 전송 비용) 돌아오면 제 크기."""
    app.set_mode("ecosystem")
    frames(app, 2)
    for mode in ("editor", "league"):
        app.set_mode(mode)
        frames(app, 3)
        assert app._tex_size == (1, 1)
        assert len(dpg.get_item_children(app.tex_registry, 1) or []) == 1
    app.set_mode("ecosystem")
    frames(app, 2)
    assert app._tex_size == app.tex_dims() and app._tex_size[0] > 100
    assert len(dpg.get_item_children(app.tex_registry, 1) or []) == 1
    no_errors(app)


def test_brush_one_paints_one_cell(app):
    """브러시 1 은 마우스 아래 셀 하나만 칠한다 (실수 중심이면 아무 셀도 안 칠해지던 버그)."""
    app.set_mode("ecosystem")
    app.set_playing(False)
    app.fit_view()
    app.zoom_view(8)
    frames(app, 1)
    world = app.sim.world
    app.left.set_tool("erase")
    app.brush = 6
    sx, sy = app.view_w * 0.4, app.view_h * 0.45
    app.apply_tool(sx, sy, press=True)
    app.left.set_tool("wall")
    app.brush = 1
    before = int((to_numpy(world.terrain) == WALL).sum())
    app.apply_tool(sx, sy, press=True)
    t = to_numpy(world.terrain)
    wx, wy = app.view_to_world(sx, sy)
    assert int((t == WALL).sum()) == before + 1
    assert int(t[int(wy), int(wx)]) == WALL
    app.left.set_tool("erase")
    app.brush = 6
    app.apply_tool(sx, sy, press=True)
    app.left.set_tool("select")
    no_errors(app)


def test_settings_apply_without_change(app):
    """설정 창: 아무것도 안 바꾸고 적용하면 바뀐 필드가 없다 (float32 반올림으로 28개가 바뀌던 버그)."""
    app.set_mode("ecosystem")
    app.settings.open()
    frames(app, 2)
    assert app.settings.apply() == []
    dpg.configure_item(app.settings.win, show=False)
    frames(app, 1)
    no_errors(app)


def test_bad_files_show_error(app, tmp_path):
    """잘못된 상태·맵·설계도 파일: 앱이 죽지 않고 오류 문구를 보이며 지금 세션을 유지한다."""
    import json
    app.set_mode("ecosystem")
    frames(app, 1)
    sess = app.session
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    other = tmp_path / "map.json"
    other.write_text(json.dumps({"format": "ant_kingdom.map", "width": 64, "height": 64}), encoding="utf-8")
    assert not app.load_state(str(bad))
    assert app.session is sess and "실패" in dpg.get_value(app.txt_status)
    assert not app.load_state(str(tmp_path / "없음.json"))
    assert not app.load_map(str(bad))
    assert "실패" in dpg.get_value(app.txt_status)
    assert app.session is sess
    assert not app.editor.load(str(bad))
    assert not app.editor.load(str(other))               # 맵 파일은 설계도가 아니다
    assert "설계도 파일이 아닙니다" in dpg.get_value(app.txt_status)
    frames(app, 2)
    app.errors.clear()                                    # 위 실패들은 의도한 오류


def test_extreme_zoom_and_outside_clicks(app):
    app.set_mode("ecosystem")
    frames(app, 1)
    cam = app.session.camera
    app.zoom_view(1e6)
    app.zoom_view(float("nan"))
    assert np.isfinite(cam.zoom) and cam.zoom == pytest.approx(8.0)
    app.zoom_view(-1e6)
    assert cam.zoom == pytest.approx(0.5)
    app.pan_view(1e7, -1e7)
    W, H = app.sim.world.W, app.sim.world.H
    assert -1 <= cam.cx <= W + 1 and -1 <= cam.cy <= H + 1
    app.fit_view()
    for tool in ("wall", "food", "phero_erase", "nest", "anteater", "select"):
        app.left.set_tool(tool)
        for sx, sy in ((-80, -80), (app.view_w + 500, app.view_h + 500), (-1e7, 1e7)):
            app.apply_tool(sx, sy, press=True)
            app.apply_tool(sx + 5, sy + 5, press=False, prev=app.view_to_world(sx, sy))
    nx, ny = app.sim.colonies[0].nest
    assert 0 <= nx < W and 0 <= ny < H
    app.left.set_tool("select")
    frames(app, 3)
    no_errors(app)


def test_long_status_is_truncated(app):
    """긴 알림은 창 오른쪽 끝에서 "..." 로 줄이고 전체 문구는 풍선 도움말에 둔다."""
    app.set_mode("ecosystem")
    frames(app, 2)
    long = "아주 긴 알림 " * 60
    app.notify(long)
    shown = dpg.get_value(app.txt_status)
    assert shown.endswith("...") and len(shown) < len(long)
    assert dpg.get_value(app.txt_status_full) == long
    app.notify("짧은 알림")
    assert dpg.get_value(app.txt_status) == "짧은 알림"
    frames(app, 1)
    no_errors(app)
