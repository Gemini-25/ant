"""프리셋 맵·설계도와 경로 유틸(다익스트라, 미로) 검증.

저장소의 presets/ 파일을 그대로 읽어 확인한다(생성 스크립트의 자체 검증과는 따로 계산한다).
"""
from __future__ import annotations

import functools
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ant_kingdom import challenges as ch  # noqa: E402
from ant_kingdom import mapio  # noqa: E402
from ant_kingdom.config import GENE_MAX, GENE_MIN, GENE_NAMES  # noqa: E402

W, H = 512, 384
MAP_KINDS = {
    "empty": "ecosystem", "rich": "ecosystem", "barren": "ecosystem", "mud_shortcut": "ecosystem",
    "open_field": "challenge", "double_bridge": "challenge", "double_bridge_late": "challenge",
    "maze_easy": "challenge", "maze_normal": "challenge", "maze_hard": "challenge",
    "sym_plain": "battle", "sym_canyon": "battle",
}
STEMS = sorted(MAP_KINDS)
BLUEPRINTS = ("basic", "swarm", "elite")
EGG_COST = {"worker": 5.0, "soldier": 10.0, "scout": 4.0}        # 명세 6장: 알 비용 (× body)
BUDGET = 500.0


# ---------------------------------------------------------------------------
# 공용 도우미 (맵·래스터·거리장은 한 번만 계산)
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _load(stem: str):
    d = mapio.load_map(stem)
    return d, mapio.rasterize(d)


@functools.lru_cache(maxsize=None)
def _field(stem: str, nest: int = 0) -> np.ndarray:
    d, ras = _load(stem)
    n = d["nests"][nest]
    return ch.dijkstra_field(ras["terrain"], ch.nest_mask(W, H, n["x"], n["y"], 6.0))


def _source_times(stem: str, nest: int = 0) -> list[float]:
    d, ras = _load(stem)
    f = _field(stem, nest)
    return [float(f[ras["source_id"] == i].min()) for i in range(len(d["food_sources"]))]


def _rect_mask(region) -> np.ndarray:
    x, y, w, h = region
    return mapio.shape_mask({"type": "rect", "x": x, "y": y, "w": w, "h": h}, W, H)


def _walled(terrain: np.ndarray, *regions) -> np.ndarray:
    t = terrain.copy()
    for reg in regions:
        t[_rect_mask(reg)] = 1
    return t


def _cell(xy) -> np.ndarray:
    m = np.zeros((H, W), dtype=bool)
    m[int(xy[1]), int(xy[0])] = True
    return m


def _trip(stem: str, terrain: np.ndarray) -> float:
    """둥지 원 → 먹이 셀 최단 편도 tick (주어진 지형에서)."""
    d, ras = _load(stem)
    n = d["nests"][0]
    return ch.shortest_time(terrain, ch.nest_mask(W, H, n["x"], n["y"], 6.0), ras["food"] > 0)


# ---------------------------------------------------------------------------
# 모든 프리셋 맵 공통
# ---------------------------------------------------------------------------
def test_preset_list():
    listed = mapio.list_presets()
    ids = [p["id"] for p in listed]
    assert set(ids) == set(STEMS)
    assert ids == [s for s in mapio.PRESET_ORDER if s in MAP_KINDS]          # 명세 표 순서
    for p in listed:
        assert p["kind"] == MAP_KINDS[p["id"]] and p["name"] and Path(p["path"]).is_file()
    for kind in ("ecosystem", "battle", "challenge"):
        assert {p["id"] for p in mapio.list_presets(kind)} == {s for s, k in MAP_KINDS.items() if k == kind}
    assert mapio.PRESET_MAP_DIR == ROOT / "presets" / "maps"
    assert mapio.PRESET_BLUEPRINT_DIR == ROOT / "presets" / "blueprints"


@pytest.mark.parametrize("stem", STEMS)
def test_map_opens_and_is_well_formed(stem):
    d, ras = _load(stem)
    assert (d["width"], d["height"]) == (W, H) and d["kind"] == MAP_KINDS[stem]
    assert d["name"] and d["description"]
    assert ras["terrain"].shape == (H, W) and ras["terrain"].dtype == np.uint8
    assert ras["food"].shape == (H, W) and ras["food"].max() <= 50.0
    assert "terrain_raster" not in d and "food_raster" not in d          # 사람이 읽을 수 있는 도형 목록
    assert len(d["nests"]) == (2 if d["kind"] == "battle" else 1)
    assert len(d["food_sources"]) >= 1
    assert (d["kind"] == "challenge") == ("challenge" in d)
    assert mapio.load_map(mapio.PRESET_MAP_DIR / f"{stem}.json") == d    # 경로로 열어도 같다
    assert isinstance(d["settings"].get("food_regen"), bool)


@pytest.mark.parametrize("stem", STEMS)
def test_nests_and_food_on_passable_ground(stem):
    d, ras = _load(stem)
    terrain = ras["terrain"]
    free = mapio.passable_mask(terrain)
    for n in d["nests"]:
        assert free[int(n["y"]), int(n["x"])]
        clear = mapio.shape_mask({"type": "circle", "x": n["x"], "y": n["y"], "r": 12}, W, H)
        assert (terrain[clear] == 0).all(), "둥지 주변 반경 12셀은 빈 땅"
        assert 12 <= n["x"] <= W - 13 and 12 <= n["y"] <= H - 13
    for i, s in enumerate(d["food_sources"]):
        disc = mapio.shape_mask({"type": "circle", "x": s["x"], "y": s["y"], "r": s["r"]}, W, H)
        assert disc.sum() > 0 and free[disc].all(), f"먹이원 {i} 가 벽·물·맵 밖에 걸린다"
        assert (ras["source_id"][disc] == i).all() and (ras["food"][disc] == s["amount"]).all()
        assert (ras["infinite"][disc] == s["infinite"]).all()
        # 먹이원 주변(반지름 + 2)도 통과 가능
        ring = mapio.shape_mask({"type": "circle", "x": s["x"], "y": s["y"], "r": s["r"] + 2}, W, H)
        assert free[ring].all()
        # 둥지 원과 겹치지 않는다
        for n in d["nests"]:
            assert math.hypot(s["x"] - n["x"], s["y"] - n["y"]) > s["r"] + 12
    assert (ras["food"][~free] == 0).all()


@pytest.mark.parametrize("stem", STEMS)
def test_every_food_source_reachable_from_every_nest(stem):
    d, _ = _load(stem)
    for k in range(len(d["nests"])):
        times = _source_times(stem, k)
        assert all(math.isfinite(t) and t > 0 for t in times), times


@pytest.mark.parametrize("stem", STEMS)
def test_challenge_maps_use_infinite_food_and_no_regen(stem):
    d, _ = _load(stem)
    if d["kind"] == "challenge":
        assert all(s["infinite"] for s in d["food_sources"]) and len(d["food_sources"]) == 1
        assert d["settings"]["food_regen"] is False
    if d["kind"] == "battle":
        assert d["settings"]["food_regen"] is False and not any(s["infinite"] for s in d["food_sources"])


# ---------------------------------------------------------------------------
# 생태계 맵
# ---------------------------------------------------------------------------
def _center_dists(stem: str) -> list[float]:
    d, _ = _load(stem)
    n = d["nests"][0]
    return [math.hypot(s["x"] - n["x"], s["y"] - n["y"]) for s in d["food_sources"]]


def test_empty_rich_barren_layout():
    d, ras = _load("empty")
    assert not ras["terrain"].any() and d["settings"]["food_regen"] is True
    dist = sorted(_center_dists("empty"))
    assert len(dist) == 3 and all(abs(a - b) <= 1.0 for a, b in zip(dist, (80, 140, 200)))
    assert all(s["r"] == 5 and s["amount"] == 30 for s in d["food_sources"])

    r, _ = _load("rich")
    assert 3 <= len(r["food_sources"]) <= 4
    assert all(45 <= v <= 70 for v in _center_dists("rich"))
    assert all(s["r"] == 12 and s["amount"] == 50 for s in r["food_sources"])
    assert r["settings"] == {"food_regen": True, "regen_delay": 2000, "food_src_radius": 12,
                             "food_src_amount": 50.0, "regen_dist_max": 90.0}

    b, _ = _load("barren")
    assert 6 <= len(b["food_sources"]) <= 8
    assert all(110 <= v <= 231 for v in _center_dists("barren"))
    assert all(s["r"] == 3 and s["amount"] == 20 for s in b["food_sources"])
    assert b["settings"] == {"food_regen": True, "regen_delay": 100, "food_src_radius": 3,
                             "food_src_amount": 20.0, "regen_dist_min": 110.0}
    # 풍족한 땅은 가깝고 많고, 황무지는 멀고 적다
    assert max(_center_dists("rich")) < min(_center_dists("barren"))
    assert _load("rich")[1]["food"].sum() > 10 * _load("barren")[1]["food"].sum()


def test_preset_settings_are_known_config_fields():
    from ant_kingdom.config import Config
    known = set(Config().to_dict())
    for stem in STEMS:
        d, _ = _load(stem)
        assert set(d["settings"]) <= known, f"{stem}: Config 에 없는 설정 키"


def test_mud_shortcut_time_ratio():
    d, ras = _load("mud_shortcut")
    terrain, meta = ras["terrain"], d["meta"]
    assert (terrain == 3).any() and (terrain[_rect_mask(meta["mud_region"])] == 3).all()
    t_mud = _trip("mud_shortcut", _walled(terrain, meta["firm_region"]))          # 진흙 길만
    t_firm = _trip("mud_shortcut", _walled(terrain, meta["mud_region"]))          # 단단한 길만
    assert math.isinf(_trip("mud_shortcut", _walled(terrain, meta["mud_region"], meta["firm_region"])))
    assert 1.2 <= t_mud / t_firm <= 1.4, (t_mud, t_firm)        # 진흙 길이 시간으로는 조금 더 걸린다
    assert abs(_source_times("mud_shortcut")[0] - t_firm) < 0.01   # 그래서 최단 시간 경로는 단단한 길
    n, s = d["nests"][0], d["food_sources"][0]
    start = ch.nest_mask(W, H, n["x"], n["y"], 6.0)
    d_mud = ch.shortest_time(_walled(terrain, meta["firm_region"]), start, ras["food"] > 0, mud_cost=1.0)
    d_firm = ch.shortest_time(_walled(terrain, meta["mud_region"]), start, ras["food"] > 0, mud_cost=1.0)
    assert d_mud < 0.8 * d_firm                                  # 거리로는 진흙 길이 뚜렷이 짧다
    # 진흙 길은 벽 안쪽 구간이 전부 진흙이다: 진흙 비용을 올리면 그만큼 느려진다
    t_mud3 = ch.shortest_time(_walled(terrain, meta["firm_region"]), start, ras["food"] > 0, mud_cost=3.0)
    assert abs((t_mud3 - t_mud) - meta["mud_region"][2]) <= 2.0
    assert s["infinite"]


# ---------------------------------------------------------------------------
# 도전 과제 맵
# ---------------------------------------------------------------------------
def test_open_field_distance_150_and_detour_block():
    d, ras = _load("open_field")
    assert not ras["terrain"].any()
    n, s = d["nests"][0], d["food_sources"][0]
    assert math.hypot(s["x"] - n["x"], s["y"] - n["y"]) == 150.0
    assert d["challenge"]["type"] == "detour"
    block = mapio.shape_mask(d["challenge"]["block"], W, H)
    ys, xs = np.nonzero(block)
    assert 70 <= ys.max() - ys.min() + 1 <= 90 and xs.max() - xs.min() + 1 == 4       # 길이 약 80, 두께 4
    assert abs((xs.min() + xs.max()) / 2 - (n["x"] + s["x"]) / 2) <= 1                # 둘 사이 중간
    assert abs((ys.min() + ys.max()) / 2 - n["y"]) <= 1 and n["y"] == s["y"]          # 경로와 수직, 가운데
    direct = _source_times("open_field")[0]
    assert abs(direct - (150 - 6 - 5)) <= 0.5
    blocked = ras["terrain"].copy()
    blocked[block] = 1
    detour = _trip("open_field", blocked)
    assert direct * 1.05 < detour < direct * 1.25        # 막히지만 양끝으로 돌아갈 수 있다
    # 위·아래 어느 쪽으로도 돌아갈 수 있다 (한쪽을 마저 막아도 연결)
    for half in ([0, 0, W, int(ys.min())], [0, int(ys.max()) + 1, W, H]):
        t = blocked.copy()
        t[_rect_mask([int(xs.min()), half[1], 4, half[3] - half[1]])] = 1
        assert math.isfinite(_trip("open_field", t))


def _bridge_lengths(stem: str):
    """(짧은 다리 길이, 긴 다리 길이, 열린 지형). 갈림목~합류점 구간, 다익스트라."""
    d, ras = _load(stem)
    c = d["challenge"]
    terrain = ras["terrain"].copy()
    if "gate" in c:
        terrain[mapio.shape_mask(c["gate"], W, H)] = 0
    fork, merge = _cell(c["fork"]), _cell(c["merge"])
    short = ch.shortest_time(_walled(terrain, c["long_region"]), fork, merge)
    long_ = ch.shortest_time(_walled(terrain, c["short_region"]), fork, merge)
    return short, long_, terrain


@pytest.mark.parametrize("stem", ["double_bridge", "double_bridge_late"])
def test_double_bridge_ratio_and_exclusive_regions(stem):
    d, _ = _load(stem)
    c = d["challenge"]
    assert c["type"] == stem
    short, long_, terrain = _bridge_lengths(stem)
    assert math.isfinite(short) and math.isfinite(long_)
    assert abs(short / long_ - 0.5) <= 0.03, (short, long_)                 # 길이 비 1 : 2
    # 두 다리 말고는 길이 없다
    assert math.isinf(_trip(stem, _walled(terrain, c["short_region"], c["long_region"])))
    # 한쪽을 막으면 다른 다리로만 이어진다 (둥지 → 먹이 전체 경로로도 확인)
    via_short = _trip(stem, _walled(terrain, c["long_region"]))
    via_long = _trip(stem, _walled(terrain, c["short_region"]))
    # (전체 경로는 갈림목·합류점 셀을 정확히 밟지 않고 모서리를 깎으므로 몇 셀 차이는 난다)
    assert abs((via_long - via_short) - (long_ - short)) < 6.0
    assert abs(_trip(stem, terrain) - via_short) < 1e-6
    # 줄기(둥지 → 갈림목, 합류점 → 먹이)를 뺀 값으로 봐도 1 : 2
    n = d["nests"][0]
    stems = (ch.shortest_time(terrain, ch.nest_mask(W, H, n["x"], n["y"], 6.0), _cell(c["fork"]))
             + ch.shortest_time(terrain, _cell(c["merge"]), _load(stem)[1]["food"] > 0))
    assert abs((via_short - stems) / (via_long - stems) - 0.5) <= 0.03
    # 구역은 서로 겹치지 않고 크기가 같으며, 각자 한 다리를 온 폭으로 가로지른다
    rs, rl = _rect_mask(c["short_region"]), _rect_mask(c["long_region"])
    assert not (rs & rl).any() and c["short_region"][2:] == c["long_region"][2:]
    for reg in (c["short_region"], c["long_region"]):
        sub = terrain[reg[1]:reg[1] + reg[3], reg[0]:reg[0] + reg[2]]
        widths = (sub == 0).sum(axis=0)
        assert widths.min() == widths.max() and 10 <= widths.min() <= 12     # 다리 폭 10~12셀
        assert (sub[0] == 1).all() and (sub[-1] == 1).all()                  # 위·아래는 벽
    # 갈림목(과 합류점)에서 두 다리는 축에 대해 거울 대칭으로 갈라진다: 대각 구간이 끝나기 전까지 지형이 상하 대칭
    fx, fy = c["fork"]
    local = terrain[fy - 24:fy + 25, fx - 12:fx + 15]
    assert np.array_equal(local, local[::-1])
    assert (local[24 - 14:24 - 9, -1] == 0).any() and (local[24, -6:] == 1).all()   # 위·아래 가지가 있고 사이는 벽
    mx, my = c["merge"]
    local = terrain[my - 24:my + 25, mx - 14:mx + 13]
    assert np.array_equal(local, local[::-1])
    # 갈림목 주변은 합류점 주변의 좌우 거울상이기도 하다
    assert np.array_equal(terrain[fy - 24:fy + 25, fx - 12:fx + 15], local[:, ::-1])
    assert d["nests"][0]["y"] == fy == my == d["food_sources"][0]["y"]


def test_double_bridge_late_gate():
    d, ras = _load("double_bridge_late")
    c = d["challenge"]
    gate = mapio.shape_mask(c["gate"], W, H)
    closed = ras["terrain"]
    assert gate.any() and (closed[gate] == 1).all()            # 초기 지형에 차단물이 그려져 있다
    short, long_, opened = _bridge_lengths("double_bridge_late")
    # 닫힌 상태: 긴 다리로만 연결된다
    t_closed = _trip("double_bridge_late", closed)
    assert math.isfinite(t_closed)
    assert math.isinf(_trip("double_bridge_late", _walled(closed, c["long_region"])))
    assert abs(_trip("double_bridge_late", _walled(closed, c["short_region"])) - t_closed) < 1e-6
    fork, merge = _cell(c["fork"]), _cell(c["merge"])
    assert abs(ch.shortest_time(closed, fork, merge) - long_) < 1e-6
    # 열면 짧아진다 (다리 길이 차이만큼)
    t_open = _trip("double_bridge_late", opened)
    assert t_open < t_closed and abs((t_closed - t_open) - (long_ - short)) < 6.0
    # 연 지형은 "이중 다리" 프리셋과 똑같다
    base, base_ras = _load("double_bridge")
    assert np.array_equal(opened, base_ras["terrain"])
    assert base["nests"] == d["nests"] and base["food_sources"] == d["food_sources"]
    for k in ("short_region", "long_region", "fork", "merge"):
        assert base["challenge"][k] == c[k]
    assert "gate" not in base["challenge"]


def _maze_params(stem: str):
    m = _load(stem)[0]["meta"]
    return m["cols"], m["rows"], m["wall"], m["seed"], m["braid"]


def test_mazes_get_longer_and_wider_grids():
    times = [_source_times(s)[0] for s in ("maze_easy", "maze_normal", "maze_hard")]
    assert times[0] < times[1] < times[2], times                # 최단 거리: 쉬움 < 보통 < 어려움
    cells = [_maze_params(s)[0] * _maze_params(s)[1] for s in ("maze_easy", "maze_normal", "maze_hard")]
    assert cells[0] < cells[1] < cells[2]
    for stem, min_corridor in (("maze_easy", 16), ("maze_normal", 16), ("maze_hard", 14)):
        d, ras = _load(stem)
        cols, rows, wall, seed, braid = _maze_params(stem)
        assert d["challenge"]["type"] == "maze"
        assert np.array_equal(ras["terrain"], ch.make_maze(W, H, cols, rows, wall, seed, braid))
        lay = ch.maze_layout(W, H, cols, rows, wall, seed, braid)
        assert min(lay["corridor"]) >= min_corridor
        # 둥지는 한쪽 구석 칸, 먹이는 반대쪽 구석 칸
        n, s = d["nests"][0], d["food_sources"][0]
        assert (n["x"], n["y"]) == tuple(lay["centers"][0][0])
        assert (s["x"], s["y"]) == tuple(lay["centers"][rows - 1][cols - 1])
        # 미로 전체가 이어져 있다 (닿지 않는 통로 없음)
        assert np.isfinite(_field(stem)[ras["terrain"] == 0]).all()
        # 실제로 돌아가야 하는 미로다: 직선 거리보다 길다
        assert _source_times(stem)[0] > 1.15 * math.hypot(s["x"] - n["x"], s["y"] - n["y"])


# ---------------------------------------------------------------------------
# 대전 맵: 정확한 좌우 거울 대칭
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("stem", ["sym_plain", "sym_canyon"])
def test_battle_maps_exact_mirror_symmetry(stem):
    d, ras = _load(stem)
    assert np.array_equal(ras["terrain"], ras["terrain"][:, ::-1])
    assert np.array_equal(ras["food"], ras["food"][:, ::-1])
    assert np.array_equal(ras["infinite"], ras["infinite"][:, ::-1])
    a, b = d["nests"]
    # 둥지는 개미의 연속 좌표(셀 i = [i, i+1))라서 거울이 x' = W - x 다 (셀 인덱스 거울 W-1-x 이면 1셀 어긋남)
    assert a["x"] + b["x"] == W and a["y"] == b["y"] and a["x"] < b["x"]
    # 먹이원 목록 자체가 거울 대칭이다 (x' = W-1-x)
    key = sorted((s["x"], s["y"], s["r"], s["amount"]) for s in d["food_sources"])
    mir = sorted((W - 1 - s["x"], s["y"], s["r"], s["amount"]) for s in d["food_sources"])
    assert key == mir
    # 두 둥지에서 본 거리장이 거울상이다 — 개미가 둥지에 닿는 원(연속 좌표)에 중심이 드는 셀에서 출발
    fa, fb = (ch.dijkstra_field(ras["terrain"], ch.nest_mask(W, H, n["x"] - 0.5, n["y"] - 0.5, 6.0))
              for n in (a, b))
    assert np.array_equal(fa, fb[:, ::-1])
    sid = ras["source_id"]
    ta = sorted(float(fa[sid == i].min()) for i in range(len(d["food_sources"])))
    tb = sorted(float(fb[sid == i].min()) for i in range(len(d["food_sources"])))
    assert ta == tb
    # 직접 "좌우 대칭" 버튼을 눌러도 달라지지 않는다
    t, f = ras["terrain"].copy(), ras["food"].copy()
    mapio.mirror_left_to_right(t, f)
    assert np.array_equal(t, ras["terrain"]) and np.array_equal(f, ras["food"])


def test_sym_plain_layout():
    d, ras = _load("sym_plain")
    assert not ras["terrain"].any()
    big = [s for s in d["food_sources"] if s["r"] >= 12]
    small = [s for s in d["food_sources"] if s["r"] < 12]
    assert len(big) == 1 and big[0]["x"] == (W - 1) / 2 and 4 <= len(small) <= 6
    assert all(s["r"] <= 6 for s in small)
    # 작은 먹이원은 중앙 먹이원보다 가장자리 쪽에 있다
    assert all(abs(s["y"] - big[0]["y"]) >= 80 for s in small)


def test_sym_canyon_three_passages():
    d, ras = _load("sym_canyon")
    terrain = ras["terrain"]
    col = terrain[:, W // 2] == 0                      # 가운데 열에서 뚫린 구간
    edges = np.flatnonzero(np.diff(np.concatenate([[0], col.astype(np.int8), [0]])))
    runs = [(int(a), int(b - a)) for a, b in zip(edges[::2], edges[1::2])]
    assert len(runs) == 3                              # 길 3개 (위·중앙·아래)
    widths = [w for _, w in runs]
    assert 14 <= widths[1] <= 18 and all(10 <= w <= 24 for w in widths)
    # 길을 모두 막으면 두 진영이 끊긴다, 하나만 열어도 이어진다
    a, b = d["nests"]
    start = ch.nest_mask(W, H, a["x"], a["y"], 6.0)
    goal = ch.nest_mask(W, H, b["x"], b["y"], 6.0)
    regions = [[W // 2 - 2, y, 4, w] for y, w in runs]
    assert math.isinf(ch.shortest_time(_walled(terrain, *regions), start, goal))
    for keep in range(3):
        others = [r for i, r in enumerate(regions) if i != keep]
        assert math.isfinite(ch.shortest_time(_walled(terrain, *others), start, goal))
    # 길마다 먹이원이 있고, 중앙 협곡의 것이 가장 크다
    in_pass = [[s for s in d["food_sources"] if s["x"] == (W - 1) / 2 and y <= s["y"] < y + w] for y, w in runs]
    assert all(len(v) == 1 for v in in_pass)
    assert in_pass[1][0]["r"] > in_pass[0][0]["r"] == in_pass[2][0]["r"]
    # 각 진영 쪽에 가까운 작은 먹이원
    near = [s for s in d["food_sources"] if s["x"] < W // 2 - 60]
    assert len(near) >= 1 and all(math.hypot(s["x"] - a["x"], s["y"] - a["y"]) <= 120 for s in near)


# ---------------------------------------------------------------------------
# 군집 설계도
# ---------------------------------------------------------------------------
def _blueprint(stem: str) -> dict:
    with open(mapio.PRESET_BLUEPRINT_DIR / f"{stem}.json", "r", encoding="utf-8") as f:
        return json.load(f)


def _cost(bp: dict) -> float:
    prod = sum(c["count"] * EGG_COST[k] * c["gene_mean"]["body"] for k, c in bp["castes"].items())
    return prod + bp["initial_food"]


@pytest.mark.parametrize("stem", BLUEPRINTS)
def test_blueprint_format_and_budget(stem):
    bp = _blueprint(stem)
    assert bp["format"] == "ant_kingdom.blueprint" and bp["version"] == 1 and bp["name"]
    assert len(bp["color"]) == 3 and all(isinstance(v, int) and 0 <= v <= 255 for v in bp["color"])
    assert set(bp["castes"]) == {"worker", "soldier", "scout"}
    for caste in bp["castes"].values():
        assert isinstance(caste["count"], int) and caste["count"] >= 0
        assert list(caste["gene_mean"]) == list(GENE_NAMES) and list(caste["gene_std"]) == list(GENE_NAMES)
        for g, lo, hi in zip(GENE_NAMES, GENE_MIN, GENE_MAX):
            assert lo <= caste["gene_mean"][g] <= hi
            assert caste["gene_std"][g] == pytest.approx(0.05 * (hi - lo), rel=0.2)     # 범위의 약 5%
    total = _cost(bp)
    assert total <= BUDGET, f"예산 초과: {total}"
    assert total >= 450.0, f"예산을 덜 썼다: {total}"
    # float32 로 계산해도(코어의 gene_mean 은 float32) 예산을 넘지 않는다
    total32 = sum(np.float32(c["count"]) * np.float32(EGG_COST[k]) * np.float32(c["gene_mean"]["body"])
                  for k, c in bp["castes"].items()) + np.float32(bp["initial_food"])
    assert float(total32) <= BUDGET
    assert bp["initial_food"] >= 0 and bp["castes"]["worker"]["count"] > 0
    rule = bp["caste_rule"]
    assert rule["mode"] in ("weights", "fixed") and len(rule["weights"]) == 5 and len(rule["fixed"]) == 3
    assert sum(rule["fixed"]) > 0
    assert 10 <= bp["guard_radius"] <= 200 and 0.0 <= bp["raid"] <= 1.0 and bp["evolve"] is True


def test_blueprint_archetypes():
    basic, swarm, elite = (_blueprint(s) for s in BLUEPRINTS)
    n = [sum(c["count"] for c in bp["castes"].values()) for bp in (swarm, basic, elite)]
    assert n[0] > n[1] > n[2]                                     # 물량형 > 기본형 > 정예형 (마릿수)
    body = [bp["castes"]["worker"]["gene_mean"]["body"] for bp in (swarm, basic, elite)]
    assert body[0] < body[1] == 1.0 < body[2] and 1.6 <= body[2] <= 1.8 and body[0] <= 0.7
    assert elite["raid"] == 0.8 and basic["raid"] == 0.2 and swarm["raid"] == 0.3
    assert swarm["castes"]["worker"]["gene_mean"]["speed"] > 1.0
    assert basic["caste_rule"] == {"mode": "weights", "weights": [2, 0, 3, 0, 2], "fixed": [70, 20, 10]}
    assert basic["guard_radius"] == 60 and elite["caste_rule"]["mode"] == "fixed"
    frac = [bp["castes"]["soldier"]["count"] / sum(c["count"] for c in bp["castes"].values())
            for bp in (swarm, basic, elite)]
    assert frac[2] > frac[1] and frac[2] > frac[0]                # 정예형은 병정 비중이 높다
    # 색이 서로 뚜렷이 다르다 (빨강 / 파랑 / 초록 계열)
    colors = [bp["color"] for bp in (basic, swarm, elite)]
    assert [int(np.argmax(c)) for c in colors] == [0, 2, 1]
    for i in range(3):
        for j in range(i + 1, 3):
            assert sum(abs(a - b) for a, b in zip(colors[i], colors[j])) >= 150
    assert len({bp["name"] for bp in (basic, swarm, elite)}) == 3


def test_generator_reproduces_committed_files():
    """scripts/make_presets.py 를 다시 돌리면 저장소의 파일과 글자 하나까지 같다."""
    spec = importlib.util.spec_from_file_location("_make_presets", ROOT / "scripts" / "make_presets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    files = mod.render_files()
    assert {p.name for p in files if p.parent == mapio.PRESET_MAP_DIR} == {f"{s}.json" for s in STEMS}
    assert {p.name for p in files if p.parent == mapio.PRESET_BLUEPRINT_DIR} == {f"{s}.json" for s in BLUEPRINTS}
    for path, text in files.items():
        assert path.is_file(), f"없는 프리셋 파일: {path.name}"
        assert path.read_text(encoding="utf-8") == text, f"생성 결과와 다르다: {path.name}"
    on_disk = set(mapio.PRESET_MAP_DIR.glob("*.json")) | set(mapio.PRESET_BLUEPRINT_DIR.glob("*.json"))
    assert on_disk == set(files)


# ---------------------------------------------------------------------------
# 다익스트라
# ---------------------------------------------------------------------------
def test_dijkstra_straight_line_error_within_3_percent():
    terrain = np.zeros((H, W), dtype=np.uint8)
    f = ch.dijkstra_field(terrain, _cell((200, 150)))
    assert f.dtype == np.float32 and f.shape == (H, W) and f[150, 200] == 0.0
    yy, xx = np.mgrid[0:H, 0:W]
    eu = np.hypot(xx - 200, yy - 150)
    far = eu > 0
    ratio = f[far] / eu[far]
    assert ratio.min() >= 1.0 - 1e-5 and ratio.max() <= 1.03          # 어느 각도로도 3% 이내
    assert f[150, 350] == pytest.approx(150.0) and f[250, 300] == pytest.approx(100 * math.sqrt(2), rel=1e-6)
    assert f[200, 300] == pytest.approx(50 * math.sqrt(5), rel=1e-6)   # 나이트 방향은 정확


def test_dijkstra_matches_heapq_reference():
    rng = np.random.default_rng(42)
    terrain = np.zeros((70, 90), dtype=np.uint8)
    terrain[rng.random(terrain.shape) < 0.22] = 1
    terrain[rng.random(terrain.shape) < 0.05] = 2
    terrain[rng.random(terrain.shape) < 0.12] = 3
    terrain[30:33, 40:43] = 0
    start = np.zeros(terrain.shape, dtype=bool)
    start[31, 41] = start[5, 5] = True
    for mud in (2.0, 3.5, 0.5):
        a = ch.dijkstra_field(terrain, start, mud_cost=mud)
        b = ch.dijkstra_field_ref(terrain, start, mud_cost=mud)
        assert np.array_equal(np.isinf(a), np.isinf(b))
        ok = np.isfinite(a)
        assert ok.sum() > 1000 and np.allclose(a[ok], b[ok], rtol=1e-6, atol=1e-5)
        assert np.isinf(a[(terrain == 1) | (terrain == 2)]).all()
    # shortest_time 은 거리장의 최솟값과 같다 (일찍 멈춰도)
    a = ch.dijkstra_field(terrain, start)
    goal = np.zeros(terrain.shape, dtype=bool)
    goal[60:, 80:] = True
    reach = goal & np.isfinite(a)
    assert reach.any() and ch.shortest_time(terrain, start, goal) == pytest.approx(float(a[reach].min()), rel=1e-6)


def test_dijkstra_rules():
    # 모서리 끼어들기 금지: 대각선 양옆이 모두 뚫려 있어야 한다
    t = np.zeros((6, 6), dtype=np.uint8)
    t[0, 1] = 1
    f = ch.dijkstra_field(t, np.pad(np.ones((1, 1), bool), ((0, 5), (0, 5))))
    assert f[1, 1] == pytest.approx(2.0) and f[1, 0] == pytest.approx(1.0)
    t[1, 0] = 1                                              # 이제 (0,0) 은 갇힌다
    f = ch.dijkstra_field(t, np.pad(np.ones((1, 1), bool), ((0, 5), (0, 5))))
    assert f[0, 0] == 0 and np.isinf(f[1, 1]) and np.isinf(f).sum() == 35
    # 물도 벽처럼 막는다. 진흙은 들어가는 셀 기준으로 ×mud_cost
    strip = np.zeros((1, 10), dtype=np.uint8)
    strip[0, 3:7] = 3
    s = np.zeros((1, 10), dtype=bool)
    s[0, 0] = True
    assert ch.dijkstra_field(strip, s)[0].tolist() == [0, 1, 2, 4, 6, 8, 10, 11, 12, 13]
    assert ch.dijkstra_field(strip, s, mud_cost=3.0)[0, 9] == pytest.approx(17.0)
    strip[0, 5] = 2
    assert np.isinf(ch.dijkstra_field(strip, s)[0, 5:]).all()
    assert math.isinf(ch.shortest_time(strip, s, ~s & (np.arange(10) > 5)[None, :]))
    # 출발 셀이 벽이면 어디에도 닿지 못한다. 출발 셀 여러 개는 가까운 쪽 기준
    w = np.zeros((4, 9), dtype=np.uint8)
    w[:, 0] = 1
    s2 = np.zeros((4, 9), dtype=bool)
    s2[2, 0] = True
    assert np.isinf(ch.dijkstra_field(w, s2)).all()
    s2[2, 1] = s2[2, 8] = True
    assert ch.dijkstra_field(w, s2)[2].tolist()[1:] == [0, 1, 2, 3, 3, 2, 1, 0]
    with pytest.raises(ValueError):
        ch.dijkstra_field(w, np.zeros((3, 3), dtype=bool))


def test_masks_and_trace_path():
    m = ch.nest_mask(W, H, 100, 80, 6.0)
    assert m.shape == (H, W) and m.sum() == 113 and m[80, 106] and not m[80, 107]
    food = np.zeros((H, W), dtype=np.float32)
    food[10, 10], food[20, 20], food[30, 30] = 30.0, 0.1, 5.0
    sid = np.full((H, W), -1, dtype=np.int16)
    sid[10, 10], sid[30, 30] = 0, 1
    assert ch.food_mask(food).sum() == 2 and ch.food_mask(food, min_amount=0.05).sum() == 3
    assert np.flatnonzero(ch.food_mask(food, source_id=sid, source=1)).tolist() == [30 * W + 30]
    with pytest.raises(ValueError):
        ch.food_mask(food, source=1)
    # 경로 추적: 미로에서 둥지 → 먹이까지 이웃한 통과 가능 셀만 밟고, 길이가 거리장과 맞는다
    d, ras = _load("maze_normal")
    n, s = d["nests"][0], d["food_sources"][0]
    start = _cell((n["x"], n["y"]))
    f = ch.dijkstra_field(ras["terrain"], start)
    path = ch.trace_path(ras["terrain"], f, (s["x"], s["y"]))
    assert path.dtype == np.int32 and path.shape[1] == 2
    assert tuple(path[0]) == (n["x"], n["y"]) and tuple(path[-1]) == (s["x"], s["y"])
    assert (ras["terrain"][path[:, 1], path[:, 0]] == 0).all()
    steps = np.abs(np.diff(path, axis=0))
    assert steps.max() <= 2 and (steps.sum(axis=1) <= 3).all() and (steps.sum(axis=1) >= 1).all()
    length = float(np.hypot(*np.diff(path, axis=0).T).sum())
    assert length == pytest.approx(float(f[s["y"], s["x"]]), rel=1e-4)
    assert ch.trace_path(ras["terrain"], f, (0, 0)).shape == (0, 2)          # 벽 안 → 빈 경로
    # map_shortest_time: 프리셋 이름으로 한 줄에
    assert ch.map_shortest_time("maze_normal") == pytest.approx(_source_times("maze_normal")[0], rel=1e-6)
    assert ch.map_shortest_time("empty", source=2) == pytest.approx(_source_times("empty")[2], rel=1e-6)


def test_region_mask_and_auto_detour_block():
    assert np.array_equal(ch.region_mask([10, 20, 30, 5], W, H), _rect_mask([10, 20, 30, 5]))
    d, ras = _load("open_field")
    n, s = d["nests"][0], d["food_sources"][0]
    f = ch.dijkstra_field(ras["terrain"], _cell((n["x"], n["y"])))
    path = ch.trace_path(ras["terrain"], f, (s["x"], s["y"]))
    shape = ch.detour_block_shape(path, length=80.0, thickness=4.0)
    assert shape["type"] == "line" and abs(shape["x1"] - 256) <= 1 and abs(shape["x2"] - 256) <= 1
    assert sorted((shape["y1"], shape["y2"])) == [152.0, 232.0]              # 경로 중간, 경로와 수직, 길이 80
    auto = mapio.shape_mask(shape, W, H)
    given = mapio.shape_mask(d["challenge"]["block"], W, H)
    assert (auto & given).sum() >= 0.7 * given.sum()                          # 프리셋의 block 과 거의 같은 자리
    blocked = ras["terrain"].copy()
    blocked[auto] = 1
    direct = _source_times("open_field")[0]
    assert direct * 1.05 < _trip("open_field", blocked) < direct * 1.25
    assert ch.detour_block_shape(path[:2]) is None
    # 꺾인 경로에서도 그 지점의 진행 방향에 수직이다
    diag = np.stack([np.arange(100), np.arange(100)], axis=1)
    sh = ch.detour_block_shape(diag, length=20.0, at=0.5)
    assert (sh["x2"] - sh["x1"]) * 1 + (sh["y2"] - sh["y1"]) * 1 == pytest.approx(0.0, abs=0.2)
    assert math.hypot(sh["x2"] - sh["x1"], sh["y2"] - sh["y1"]) == pytest.approx(20.0, abs=0.2)


# ---------------------------------------------------------------------------
# 미로 생성
# ---------------------------------------------------------------------------
def test_make_maze_deterministic_and_connected():
    a = ch.make_maze(200, 160, 6, 5, wall=4, seed=7)
    assert a.dtype == np.uint8 and a.shape == (160, 200) and set(np.unique(a).tolist()) == {0, 1}
    assert np.array_equal(a, ch.make_maze(200, 160, 6, 5, wall=4, seed=7))            # 같은 시드 → 같은 미로
    assert not np.array_equal(a, ch.make_maze(200, 160, 6, 5, wall=4, seed=8))
    assert (a[0] == 1).all() and (a[-1] == 1).all() and (a[:, 0] == 1).all() and (a[:, -1] == 1).all()
    lay = ch.maze_layout(200, 160, 6, 5, wall=4, seed=7)
    # 완전 미로: 뚫린 벽 수 = 칸 수 - 1 (신장 트리), 모든 통로가 이어져 있다
    assert int(lay["open_right"].sum() + lay["open_down"].sum()) == 6 * 5 - 1
    x0, y0 = lay["centers"][0][0]
    start = np.zeros(a.shape, dtype=bool)
    start[y0, x0] = True
    f = ch.dijkstra_field(a, start)
    assert np.isfinite(f[a == 0]).all()
    assert min(lay["corridor"]) >= 160 // 5 - 4 - 2
    for row in lay["centers"]:
        for cx, cy in row:
            assert a[cy, cx] == 0
    # 직사각형 목록을 맵 JSON 으로 그려도 같은 지형
    d = mapio.blank_map(200, 160)
    d["terrain_shapes"] = lay["rects"]
    assert np.array_equal(mapio.rasterize(d)["terrain"], a)
    # braid: 고리가 생긴다 (뚫린 벽이 늘고, 기존 통로는 그대로)
    b = ch.maze_layout(200, 160, 6, 5, wall=4, seed=7, braid=1.0)
    assert int(b["open_right"].sum() + b["open_down"].sum()) > 6 * 5 - 1
    assert (b["open_right"] | ~lay["open_right"]).all() and (b["open_down"] | ~lay["open_down"]).all()
    braided = ch.make_maze(200, 160, 6, 5, wall=4, seed=7, braid=1.0)
    assert (braided <= a).all() and (braided < a).any()
    with pytest.raises(ValueError):
        ch.make_maze(40, 40, 10, 10, wall=4)
