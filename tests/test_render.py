"""화면 합성기(render.py) 테스트 — Dear PyGui 없이 돈다.

실행: 저장소 루트에서 `python -m pytest tests/test_render.py -q`
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ant_kingdom.backend import to_numpy  # noqa: E402
from ant_kingdom.colony import Blueprint  # noqa: E402
from ant_kingdom.config import WALL, WATER, Config  # noqa: E402
from ant_kingdom.render import (  # noqa: E402
    ANT_MODES, BACKGROUND, TERRAIN_COLORS, ZOOM_MAX, ZOOM_MIN, Camera, Renderer, RenderOptions, gene_colormap,
)
from ant_kingdom.sim import Simulation  # noqa: E402


def small_map(w=128, h=96, nests=((40, 48),), kind="ecosystem"):
    return {
        "format": "ant_kingdom.map", "version": 1, "name": "렌더 테스트", "kind": kind,
        "width": w, "height": h, "terrain_shapes": [],
        "nests": [{"x": x, "y": y} for x, y in nests],
        "food_sources": [{"x": w * 0.75, "y": h * 0.5, "r": 4, "amount": 30, "infinite": False}],
        "settings": {},
    }


def make_sim(ants=150, mode="ecosystem", steps=40, **kw):
    cfg = Config()
    cfg.initial_ants = ants
    md = small_map(**kw)
    bps = None
    if mode == "battle":
        md = small_map(nests=((24, 48), (104, 48)), kind="battle")
        bps = [Blueprint.load("basic"), Blueprint.load("swarm")]
    sim = Simulation(cfg, md, bps, mode=mode, seed=3)
    if steps:
        sim.step(steps)
    return sim


def check_image(img, vw, vh, channels=4):
    assert isinstance(img, np.ndarray)
    assert img.shape == (vh, vw, channels)
    assert img.dtype == np.float32
    assert np.isfinite(img).all()
    assert img.min() >= 0.0 and img.max() <= 1.0
    if channels == 4:
        assert np.all(img[..., 3] == 1.0)


@pytest.fixture(scope="module")
def eco():
    return make_sim()


@pytest.fixture(scope="module")
def battle():
    return make_sim(ants=0, mode="battle", steps=60)


# ---------------------------------------------------------------------------
# 카메라
# ---------------------------------------------------------------------------
def test_camera_round_trip():
    cam = Camera(64.0, 48.0, 3.0)
    vw, vh = 640, 480
    for sx, sy in ((0, 0), (320, 240), (639.5, 10.25), (17, 470)):
        wx, wy = cam.screen_to_world(sx, sy, vw, vh)
        bx, by = cam.world_to_screen(wx, wy, vw, vh)
        assert bx == pytest.approx(sx, abs=1e-9) and by == pytest.approx(sy, abs=1e-9)
    # 화면 가운데 = 카메라 중심
    assert cam.screen_to_world(vw / 2, vh / 2, vw, vh) == pytest.approx((64.0, 48.0))
    # 배열도 받는다
    xs = np.array([0.0, 100.0, 200.0])
    wx, wy = cam.screen_to_world(xs, xs, vw, vh)
    bx, by = cam.world_to_screen(wx, wy, vw, vh)
    assert np.allclose(bx, xs) and np.allclose(by, xs)


def test_camera_zoom_keeps_point_under_mouse():
    cam = Camera(100.0, 80.0, 2.0)
    vw, vh = 800, 600
    sx, sy = 123.0, 456.0
    before = cam.screen_to_world(sx, sy, vw, vh)
    cam.zoom_at(1.5, sx, sy, vw, vh)
    assert cam.zoom == pytest.approx(3.0)
    after = cam.screen_to_world(sx, sy, vw, vh)
    assert after == pytest.approx(before, abs=1e-9)
    # 한계 밖으로는 줌하지 않는다
    for _ in range(40):
        cam.zoom_at(1.5, sx, sy, vw, vh)
    assert cam.zoom == pytest.approx(ZOOM_MAX)
    for _ in range(80):
        cam.zoom_at(0.5, sx, sy, vw, vh)
    assert cam.zoom == pytest.approx(ZOOM_MIN)


def test_camera_pan_fit_clamp():
    cam = Camera(50.0, 50.0, 2.0)
    cam.pan(20, -10)                      # 오른쪽으로 끌면 세상은 왼쪽으로 → 중심 x 감소
    assert cam.cx == pytest.approx(40.0) and cam.cy == pytest.approx(55.0)
    cam.fit(512, 384, 900, 700)
    assert cam.cx == pytest.approx(256.0) and cam.cy == pytest.approx(192.0)
    assert 512 * cam.zoom <= 900 + 1e-6 and 384 * cam.zoom <= 700 + 1e-6
    cam.center_on(-1000, 5000)
    cam.clamp(512, 384)
    assert 0.0 <= cam.cx <= 512 and 0.0 <= cam.cy <= 384


def test_gene_colormap_endpoints():
    c = gene_colormap(np.array([0.0, 0.5, 1.0], dtype=np.float32))
    c = to_numpy(c)
    assert c.shape == (3, 3)
    assert np.all(c >= 0) and np.all(c <= 1)
    assert c[0, 2] > c[0, 0]              # 낮음: 파랑
    assert c[2, 0] > c[2, 2]              # 높음: 노랑


# ---------------------------------------------------------------------------
# 합성
# ---------------------------------------------------------------------------
def test_compose_basic_shape_and_range(eco):
    r = Renderer()
    cam = Camera()
    cam.fit(eco.world.W, eco.world.H, 320, 240)
    img = r.compose(eco, cam, 320, 240, RenderOptions())
    check_image(img, 320, 240)
    # 맵을 다 보이게 맞췄으니 모서리 밖(여백)은 바탕색
    bg = np.asarray(BACKGROUND, dtype=np.float32)
    assert np.allclose(img[0, 0, :3], bg) or np.allclose(img[-1, -1, :3], bg)
    assert r.last_stats["ants_drawn"] > 0


def test_compose_rgb_channels(eco):
    r = Renderer(channels=3)
    cam = Camera()
    cam.fit(eco.world.W, eco.world.H, 200, 150)
    img = r.compose(eco, cam, 200, 150)
    check_image(img, 200, 150, channels=3)
    img4 = Renderer().compose(eco, cam, 200, 150)
    assert np.allclose(img, img4[..., :3])
    with pytest.raises(ValueError):
        Renderer(channels=2)


@pytest.mark.parametrize("mode", ANT_MODES)
@pytest.mark.parametrize("zoom", [0.7, 2.0, 6.0])
def test_compose_ant_modes(eco, mode, zoom):
    r = Renderer()
    cam = Camera(eco.colonies[0].nest[0], eco.colonies[0].nest[1], zoom)
    opts = RenderOptions(ant_mode=mode, gene_color=(mode == "caste"), gene_index=3)
    img = r.compose(eco, cam, 240, 180, opts)
    check_image(img, 240, 180)


def test_overlay_combinations_change_pixels(eco):
    r = Renderer()
    cam = Camera()
    cam.fit(eco.world.W, eco.world.H, 256, 192)
    base = r.compose(eco, cam, 256, 192, RenderOptions(pheromone=False, show_ants=False)).copy()
    with_ph = r.compose(eco, cam, 256, 192, RenderOptions(pheromone=True, show_ants=False)).copy()
    with_ants = r.compose(eco, cam, 256, 192, RenderOptions(pheromone=False, show_ants=True)).copy()
    assert not np.allclose(base, with_ph)            # 페로몬이 깔려 있다
    assert not np.allclose(base, with_ants)          # 개미가 보인다
    # 페로몬 종류를 다 끄면 페로몬 끈 것과 같다
    none_kind = r.compose(eco, cam, 256, 192, RenderOptions(pheromone=True, phero_kinds=(False, False, False),
                                                            show_ants=False))
    assert np.allclose(none_kind, base)


def test_terrain_colors_follow_painting():
    sim = make_sim(ants=10, steps=0)
    sim.world.paint_terrain(20, 20, 3, WALL)
    sim.world.paint_terrain(100, 70, 3, WATER)
    r = Renderer()
    cam = Camera(64, 48, 2.0)                        # 128×96 맵을 256×192 픽셀에 정확히
    opts = RenderOptions(pheromone=False, show_ants=False, show_nests=False, show_eggs=False)
    img = r.compose(sim, cam, 256, 192, opts)
    check_image(img, 256, 192)
    # 셀 (20,20) → 화면 (40..41, 40..41)
    assert np.allclose(img[41, 41, :3], TERRAIN_COLORS[WALL], atol=1e-6)
    assert np.allclose(img[141, 201, :3], TERRAIN_COLORS[WATER], atol=1e-6)
    # 지형 캐시: 다시 칠하면 화면도 바뀐다
    sim.world.paint_terrain(20, 20, 3, 0)
    img2 = r.compose(sim, cam, 256, 192, opts)
    assert not np.allclose(img2[41, 41, :3], TERRAIN_COLORS[WALL])


def test_battle_territory_selection_trail_cursor(battle):
    r = Renderer()
    cam = Camera()
    cam.fit(battle.world.W, battle.world.H, 300, 220)
    alive = np.flatnonzero(to_numpy(battle.ants.alive))
    assert alive.size > 0
    slot = int(alive[0])
    p = to_numpy(battle.ants.pos)[slot]
    trail = np.stack([p + np.array([i * 0.5, i * 0.3]) for i in range(30)]).astype(np.float32)
    opts = RenderOptions(territory=True, selected_slot=slot, trail=trail, cursor=(64.0, 48.0, 6.0),
                         phero_colony=1, time=1.25)
    img = r.compose(battle, cam, 300, 220, opts).copy()        # 버퍼는 재사용되므로 복사
    check_image(img, 300, 220)
    plain = r.compose(battle, cam, 300, 220, RenderOptions(phero_colony=1)).copy()
    assert not np.allclose(img, plain)


def test_rain_and_predators_render():
    sim = make_sim(ants=60, steps=5)
    sim.events.trigger_rain()
    p = sim.events.spawn_anteater(70.0, 40.0)
    assert p >= 0
    r = Renderer()
    cam = Camera()
    cam.fit(sim.world.W, sim.world.H, 256, 192)
    with_fx = r.compose(sim, cam, 256, 192, RenderOptions(rain_fx=True, show_predators=True)).copy()
    check_image(with_fx, 256, 192)
    no_fx = r.compose(sim, cam, 256, 192, RenderOptions(rain_fx=False, show_predators=False)).copy()
    assert not np.allclose(with_fx, no_fx)


def test_compose_view_outside_map_and_resize(eco):
    r = Renderer()
    cam = Camera(-5000.0, -5000.0, 1.0)              # 맵이 전혀 안 보임
    img = r.compose(eco, cam, 64, 48)
    check_image(img, 64, 48)
    assert np.allclose(img[..., :3], np.asarray(BACKGROUND, dtype=np.float32))
    # 크기가 바뀌면 버퍼도 바뀐다
    cam = Camera(64, 48, 1.0)
    for vw, vh in ((50, 40), (333, 211), (1, 1)):
        img = r.compose(eco, cam, vw, vh)
        check_image(img, vw, vh)


def test_season_ground_changes_color():
    sim = make_sim(ants=10, steps=0)
    sim.cfg.season_enabled = True
    r = Renderer()
    cam = Camera(64, 48, 2.0)
    opts = RenderOptions(pheromone=False, show_ants=False, show_nests=False, show_eggs=False, show_food=False)
    a = r.compose(sim, cam, 256, 192, opts)[5, 5, :3].copy()
    sim.events.season = (int(sim.events.season) + 2) % 4
    b = r.compose(sim, cam, 256, 192, opts)[5, 5, :3].copy()
    assert not np.allclose(a, b)


def test_ant_outline_option(eco):
    """어두운 테두리(ant_outline): 켜면 개미 둘레 픽셀이 바뀌고, 끄면 예전 그림과 같다."""
    r = Renderer(channels=3)
    cam = Camera(eco.world.W * 0.5, eco.world.H * 0.5, 4.0)
    on = r.compose(eco, cam, 200, 160, RenderOptions(ant_outline=True)).copy()
    off = r.compose(eco, cam, 200, 160, RenderOptions(ant_outline=False)).copy()
    check_image(on, 200, 160, channels=3)
    assert not np.array_equal(on, off)
    # 테두리는 어둡게만 칠한다 (밝아진 픽셀이 없어야 한다)
    diff = on.sum(axis=2) - off.sum(axis=2)
    assert diff.max() <= 1e-5


def test_carry_halo_with_gene_color():
    """유전자 색칠 + 먹이 강조: 먹이 든 개미는 노랑으로 덮지 않고 흰 후광."""
    sim = make_sim(ants=60, steps=5)
    A = sim.ants
    alive = np.flatnonzero(to_numpy(A.alive[:A.n_hi]))
    A.carrying[:] = 0
    A.carrying[alive[: len(alive) // 2]] = 1
    r = Renderer(channels=3)
    nx, ny = sim.colonies[0].nest
    cam = Camera(float(nx), float(ny), 5.0)
    base = dict(gene_color=True, pheromone=False, show_nests=False, show_eggs=False)
    with_halo = r.compose(sim, cam, 240, 200, RenderOptions(highlight_carry=True, **base)).copy()
    no_halo = r.compose(sim, cam, 240, 200, RenderOptions(highlight_carry=False, **base)).copy()
    white = (with_halo > 0.97).all(axis=2).sum()
    white0 = (no_halo > 0.97).all(axis=2).sum()
    assert white > white0 + 10
    # 강조 없이 유전자 색칠만 하면 먹이 든 개미도 유전자 색 그대로 (CARRY_COLOR 노랑으로 바뀌지 않음)
    plain = r.compose(sim, cam, 240, 200, RenderOptions(highlight_carry=False, gene_color=True,
                                                         pheromone=False, show_nests=False, show_eggs=False))
    assert np.array_equal(plain, no_halo)


def test_axis_range_helper():
    """그래프 축 범위 도우미 (ui.common 은 Dear PyGui 없이 import 된다)."""
    from ant_kingdom.ui.common import axis_range
    lo, hi = axis_range([0.0, 10.0], pad=0.1)
    assert lo == pytest.approx(-1.0) and hi == pytest.approx(11.0)
    # 범위가 0 이면 min_span 으로 넓힌다 ("100 100 100" 눈금 방지)
    lo, hi = axis_range([100.0, 100.0], min_span=10.0)
    assert hi - lo == pytest.approx(10.0) and lo < 100.0 < hi
    # floor 아래로 내려가지 않는다 (개체 수·tick 축)
    lo, hi = axis_range([0.0, 3.0], min_span=200.0, floor=0.0, pad=0.0)
    assert lo == 0.0 and hi == pytest.approx(200.0)
    # 빈 자료·NaN 은 무시
    lo, hi = axis_range([], [np.nan, np.inf], min_span=5.0, floor=0.0)
    assert lo == 0.0 and hi == pytest.approx(5.0)
    # 여러 자료(기준선 포함)를 한꺼번에
    lo, hi = axis_range([500.0, 600.0], [530.0, 893.0], pad=0.0)
    assert lo == pytest.approx(500.0) and hi == pytest.approx(893.0)
