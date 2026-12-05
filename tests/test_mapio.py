"""mapio: 도형 래스터, 래스터 인코딩, 저장/불러오기, 좌우 대칭, make_map_dict 왕복."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ant_kingdom import mapio  # noqa: E402

W, H = 64, 48


def _map(**over) -> dict:
    d = {"format": "ant_kingdom.map", "version": 1, "name": "시험 맵", "kind": "ecosystem",
         "width": W, "height": H, "terrain_shapes": [], "nests": [{"x": 10, "y": 10}],
         "food_sources": [], "settings": {}}
    d.update(over)
    return d


# ---------------------------------------------------------------------------
# 도형별 마스크
# ---------------------------------------------------------------------------
def test_fill_and_rect():
    assert mapio.shape_mask({"type": "fill"}, W, H).all()
    m = mapio.shape_mask({"type": "rect", "x": 10, "y": 20, "w": 7, "h": 3}, W, H)
    assert m.shape == (H, W) and m.dtype == bool
    assert m.sum() == 21
    ys, xs = np.nonzero(m)
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (10, 16, 20, 22)


def test_rect_clips_and_float():
    m = mapio.shape_mask({"type": "rect", "x": -5, "y": 40, "w": 10, "h": 100}, W, H)
    assert m.sum() == 5 * 8 and m[40:, :5].all()
    assert not mapio.shape_mask({"type": "rect", "x": 100, "y": 0, "w": 5, "h": 5}, W, H).any()
    assert not mapio.shape_mask({"type": "rect", "x": 5, "y": 5, "w": 0, "h": 5}, W, H).any()
    # 실수 좌표: x <= i < x+w
    m = mapio.shape_mask({"type": "rect", "x": 1.5, "y": 0, "w": 3, "h": 1}, W, H)
    assert np.flatnonzero(m[0]).tolist() == [2, 3, 4]


def test_circle():
    m = mapio.shape_mask({"type": "circle", "x": 30, "y": 20, "r": 5}, W, H)
    assert m.sum() == 81                                  # 반지름 5 원판의 격자점 수
    assert m[20, 25] and m[20, 35] and m[15, 30] and m[25, 30]
    assert not m[20, 24] and not m[16, 26]
    ys, xs = np.nonzero(m)                                # 중심 x = 30 에 대해 좌우 대칭
    assert set(zip((60 - xs).tolist(), ys.tolist())) == set(zip(xs.tolist(), ys.tolist()))
    # r = 0 은 한 셀, 맵 밖 중심은 걸친 만큼만
    assert mapio.shape_mask({"type": "circle", "x": 3, "y": 4, "r": 0}, W, H).sum() == 1
    edge = mapio.shape_mask({"type": "circle", "x": 0, "y": 0, "r": 3}, W, H)
    assert edge[0, 3] and edge[3, 0] and not edge[3, 3] and edge.sum() == 11


def test_circle_half_cell_center_is_mirror_symmetric():
    m = mapio.shape_mask({"type": "circle", "x": (W - 1) / 2, "y": 20, "r": 6}, W, H)
    assert m.any() and np.array_equal(m, m[:, ::-1])


def test_line_capsule():
    m = mapio.shape_mask({"type": "line", "x1": 10, "y1": 20, "x2": 40, "y2": 20, "width": 11}, W, H)
    assert m[:, 25].sum() == 11 and np.flatnonzero(m[:, 25]).tolist() == list(range(15, 26))
    assert m[20, 5] and not m[20, 4]              # 끝은 둥글다 (반지름 5.5)
    assert not m[15, 5]
    d = mapio.shape_mask({"type": "line", "x1": 5, "y1": 5, "x2": 30, "y2": 30, "width": 5}, W, H)
    assert d[5, 5] and d[30, 30] and d[17, 17] and d[17, 19] and not d[17, 22]
    assert np.array_equal(d[:H, :H], d[:H, :H].T)  # y = x 에 대해 대칭
    # 길이 0 인 선분은 원
    p = mapio.shape_mask({"type": "line", "x1": 20, "y1": 20, "x2": 20, "y2": 20, "width": 6}, W, H)
    assert np.array_equal(p, mapio.shape_mask({"type": "circle", "x": 20, "y": 20, "r": 3}, W, H))


def test_polygon_includes_boundary():
    sq = mapio.shape_mask({"type": "polygon", "points": [[10, 10], [20, 10], [20, 15], [10, 15]]}, W, H)
    assert np.array_equal(sq, mapio.shape_mask({"type": "rect", "x": 10, "y": 10, "w": 11, "h": 6}, W, H))
    tri = mapio.shape_mask({"type": "polygon", "points": [[30, 10], [50, 10], [40, 30]]}, W, H)
    assert tri[10, 30] and tri[10, 50] and tri[30, 40]          # 꼭짓점
    assert tri[20, 35] and tri[20, 45]                          # 변 위
    assert tri[15, 40] and not tri[20, 34] and not tri[31, 40] and not tri[9, 40]
    assert not mapio.shape_mask({"type": "polygon", "points": [[1, 1], [5, 5]]}, W, H).any()


@pytest.mark.parametrize("shape", [
    {"type": "rect", "x": 3, "y": 4, "w": 9, "h": 5},
    {"type": "circle", "x": 12.5, "y": 20, "r": 7},
    {"type": "line", "x1": 4, "y1": 40, "x2": 25, "y2": 9, "width": 7},
    {"type": "polygon", "points": [[2, 3], [22, 12], [9, 44], [5, 20]]},
])
def test_mirrored_shape_gives_mirrored_mask(shape):
    """x' = W-1-x 로 뒤집은 도형은 정확히 거울상 마스크가 된다."""
    mir = dict(shape)
    if shape["type"] == "rect":
        mir["x"] = W - shape["x"] - shape["w"]
    elif shape["type"] == "circle":
        mir["x"] = W - 1 - shape["x"]
    elif shape["type"] == "line":
        mir["x1"], mir["x2"] = W - 1 - shape["x1"], W - 1 - shape["x2"]
    else:
        mir["points"] = [[W - 1 - x, y] for x, y in shape["points"]]
    a, b = mapio.shape_mask(shape, W, H), mapio.shape_mask(mir, W, H)
    assert a.any() and np.array_equal(a[:, ::-1], b)


def test_unknown_shape_raises():
    with pytest.raises(ValueError):
        mapio.shape_mask({"type": "star", "x": 1, "y": 1}, W, H)
    with pytest.raises(ValueError):
        mapio.shape_mask({"type": "rect", "x": "a", "y": 1, "w": 2, "h": 2}, W, H)


# ---------------------------------------------------------------------------
# rasterize
# ---------------------------------------------------------------------------
def test_rasterize_layers_and_order():
    d = _map(terrain_shapes=[
        {"type": "fill", "value": 1},
        {"type": "rect", "x": 4, "y": 4, "w": 40, "h": 30, "value": 0},
        {"type": "circle", "x": 20, "y": 20, "r": 4, "value": 2},
        {"type": "rect", "x": 30, "y": 10, "w": 5, "h": 5, "value": 3},
    ])
    r = mapio.rasterize(d)
    t = r["terrain"]
    assert t.dtype == np.uint8 and t.shape == (H, W)
    assert r["food"].dtype == np.float32 and r["source_id"].dtype == np.int16 and r["infinite"].dtype == bool
    assert t[0, 0] == 1 and t[5, 5] == 0 and t[20, 20] == 2 and t[12, 32] == 3
    assert (t == 3).sum() == 25 and (t == 2).sum() == 49
    assert (r["source_id"] == -1).all() and not r["food"].any() and not r["infinite"].any()
    # 순서를 바꾸면 결과가 달라진다(뒤에 그린 도형이 덮는다)
    d2 = _map(terrain_shapes=list(reversed(d["terrain_shapes"])))
    assert (mapio.rasterize(d2)["terrain"] == 1).all()


def test_rasterize_food_sources():
    d = _map(
        terrain_shapes=[{"type": "rect", "x": 20, "y": 0, "w": 4, "h": H, "value": 1},
                        {"type": "rect", "x": 0, "y": 30, "w": 20, "h": 2, "value": 3}],
        food_sources=[{"x": 18, "y": 10, "r": 5, "amount": 30},
                      {"x": 40, "y": 20, "r": 3, "amount": 12.5, "infinite": True},
                      {"x": 42, "y": 20, "r": 1, "amount": 50},
                      {"x": 10, "y": 30, "r": 2}])
    r = mapio.rasterize(d)
    disc = mapio.shape_mask({"type": "circle", "x": 18, "y": 10, "r": 5}, W, H)
    wall = r["terrain"] == 1
    assert (r["food"][disc & ~wall] == 30).all() and (r["food"][wall] == 0).all()
    assert (r["source_id"][disc & ~wall] == 0).all() and (r["source_id"][wall] == -1).all()
    assert (disc & wall).any()                              # 실제로 벽에 걸친 부분이 있었다
    assert r["food"][20, 38] == np.float32(12.5) and r["infinite"][20, 38] and r["source_id"][20, 38] == 1
    assert r["food"][20, 42] == 50 and r["source_id"][20, 42] == 2 and not r["infinite"][20, 42]   # 뒤 먹이원이 이긴다
    assert r["food"][30, 10] == 30 and r["source_id"][30, 10] == 3     # 진흙 위에는 놓인다, 기본 amount 30
    assert not r["infinite"][10, 18]


def test_rasters_override_shapes():
    rng = np.random.default_rng(3)
    terrain = rng.integers(0, 4, size=(H, W)).astype(np.uint8)
    food = (rng.random((H, W)) * 50).astype(np.float32)
    d = _map(terrain_shapes=[{"type": "fill", "value": 1}],
             food_sources=[{"x": 30, "y": 20, "r": 4, "amount": 30}],
             terrain_raster=mapio.encode_raster(terrain), food_raster=mapio.encode_raster(food))
    r = mapio.rasterize(d)
    assert np.array_equal(r["terrain"], terrain)
    free = (terrain != 1) & (terrain != 2)
    assert np.array_equal(r["food"][free], food[free]) and (r["food"][~free] == 0).all()
    disc = mapio.shape_mask({"type": "circle", "x": 30, "y": 20, "r": 4}, W, H)
    assert np.array_equal(r["source_id"] == 0, disc & free)   # source_id 는 먹이원 원 그대로


# ---------------------------------------------------------------------------
# 래스터 인코딩
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.int16, np.bool_])
def test_encode_decode_roundtrip(dtype):
    rng = np.random.default_rng(1)
    a = (rng.random((H, W)) * 200).astype(dtype)
    s = mapio.encode_raster(a)
    assert isinstance(s, str) and s.isascii()
    b = mapio.decode_raster(s, dtype, (H, W))
    assert b.dtype == np.dtype(dtype) and b.shape == (H, W) and np.array_equal(a, b)
    b[0, 0] = b[0, 0]                                   # 쓰기 가능
    # 비연속 배열·big-endian 도 같은 문자열
    assert mapio.encode_raster(np.asfortranarray(a)) == s
    if np.dtype(dtype).itemsize > 1:
        assert mapio.encode_raster(a.astype(np.dtype(dtype).newbyteorder(">"))) == s


def test_decode_errors():
    s = mapio.encode_raster(np.zeros((4, 4), np.uint8))
    with pytest.raises(ValueError):
        mapio.decode_raster(s, np.uint8, (4, 5))
    with pytest.raises(ValueError):
        mapio.decode_raster("이건 래스터가 아니다!!", np.uint8, (4, 4))


# ---------------------------------------------------------------------------
# 검증, 저장/불러오기
# ---------------------------------------------------------------------------
def test_validate_fills_defaults_and_keeps_unknown_keys():
    src = {"terrain_shapes": [{"type": "rect", "x": 1, "y": 1, "w": 2, "h": 2}],
           "nests": [[100, 50.5]], "food_sources": [{"x": 5, "y": 6}], "meta": {"메모": 1}}
    before = json.dumps(src, ensure_ascii=False)
    d = mapio.validate_map(src)
    assert json.dumps(src, ensure_ascii=False) == before          # 입력은 건드리지 않는다
    assert d["format"] == "ant_kingdom.map" and d["version"] == 1 and d["kind"] == "ecosystem"
    assert (d["width"], d["height"]) == (512, 384)
    assert d["nests"] == [{"x": 100, "y": 50.5}]
    assert d["food_sources"] == [{"x": 5, "y": 6, "r": 5, "amount": 30, "infinite": False}]
    assert d["settings"] == {} and d["meta"] == {"메모": 1} and "challenge" not in d
    assert mapio.rasterize(src)["terrain"][1, 1] == 1             # value 기본값은 벽


@pytest.mark.parametrize("bad", [
    {"format": "something.else"},
    {"version": 99},
    {"kind": "race"},
    {"width": 4},
    {"height": "384"},
    {"terrain_shapes": [{"type": "rect", "x": 1, "y": 1, "w": 2}]},
    {"terrain_shapes": [{"type": "blob"}]},
    {"terrain_shapes": [{"type": "fill", "value": 7}]},
    {"terrain_shapes": [{"type": "polygon", "points": [[1, 2], [3], [4, 5]]}]},
    {"terrain_shapes": [{"type": "polygon", "points": 7}]},
    {"terrain_shapes": ["rect"]},
    {"challenge": {"type": "detour", "block": "rect"}},
    {"nests": [{"x": 9999, "y": 1}]},
    {"food_sources": [{"x": 1}]},
    {"food_sources": [{"x": 1, "y": 1, "r": -2}]},
    {"settings": []},
    {"challenge": {"type": "race"}},
    {"challenge": {"type": "double_bridge", "short_region": [1, 2, 3]}},
    {"challenge": {"type": "detour", "block": {"type": "rect", "x": 1}}},
    {"terrain_raster": 5},
])
def test_validate_rejects(bad):
    with pytest.raises(ValueError):
        mapio.validate_map(_map(**bad))
    with pytest.raises(ValueError):
        mapio.validate_map([1, 2, 3])


def test_save_load_roundtrip(tmp_path):
    d = _map(
        description="한글 설명", kind="challenge",
        terrain_shapes=[{"type": "fill", "value": 1},
                        {"type": "line", "x1": 5, "y1": 5, "x2": 50, "y2": 40, "width": 9, "value": 0},
                        {"type": "polygon", "points": [[30, 5], [40, 5], [35, 15]], "value": 3}],
        nests=[{"x": 6, "y": 6}],
        food_sources=[{"x": 49, "y": 39, "r": 3, "amount": 30, "infinite": True}],
        settings={"food_regen": False, "regen_delay": 300},
        challenge={"type": "double_bridge_late", "short_region": [1, 2, 3, 4], "long_region": [5, 6, 7, 8],
                   "gate": {"type": "rect", "x": 20, "y": 20, "w": 4, "h": 4}})
    path = tmp_path / "sub" / "my_map.json"
    mapio.save_map(path, d)
    text = path.read_text(encoding="utf-8")
    assert "한글 설명" in text and "\\u" not in text                     # ensure_ascii=False
    assert '{"type": "fill", "value": 1}' in text                         # 도형은 한 줄
    assert text.startswith("{\n  \"format\"") and text.endswith("}\n")   # indent=2
    assert json.loads(text) == mapio.validate_map(d)
    for arg in (path, str(path)):
        back = mapio.load_map(arg)
        assert back == mapio.validate_map(d)
        ra, rb = mapio.rasterize(d), mapio.rasterize(back)
        assert all(np.array_equal(ra[k], rb[k]) for k in ra)
    assert mapio.load_map(d) == mapio.validate_map(d)                     # dict 도 받는다
    mapio.save_map(path, mapio.load_map(path))                            # 다시 저장해도 같은 글자
    assert path.read_text(encoding="utf-8") == text


def test_load_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        mapio.load_map("이런_프리셋은_없다")
    bad = tmp_path / "bad.json"
    bad.write_text("{ not json", encoding="utf-8")
    with pytest.raises(ValueError):
        mapio.load_map(bad)
    bad.write_text('{"format": "ant_kingdom.blueprint"}', encoding="utf-8")
    with pytest.raises(ValueError):
        mapio.load_map(bad)


def test_dumps_json_is_plain_json():
    obj = {"a": [1, 2.5, "글"], "b": {"c": [{"x": 1}, {"x": 2}], "d": {}}, "e": [], "f": None, "g": True,
           "long": list(range(200))}
    text = mapio.dumps_json(obj)
    assert json.loads(text) == obj
    assert '"a": [1, 2.5, "글"]' in text and '{"x": 1},\n' in text


def test_blank_map():
    d = mapio.blank_map(200, 100)
    assert (d["width"], d["height"]) == (200, 100) and d["nests"] == [{"x": 100, "y": 50}]
    r = mapio.rasterize(d)
    assert r["terrain"].shape == (100, 200) and not r["terrain"].any() and not r["food"].any()
    b = mapio.blank_map(200, 100, kind="battle")
    # 둥지는 개미의 연속 좌표라 거울이 W - x (mirror_nest_x)
    assert len(b["nests"]) == 2 and b["nests"][0]["x"] + b["nests"][1]["x"] == 200
    assert mapio.mirror_nest_x(b["nests"][0]["x"], 200) == b["nests"][1]["x"]


# ---------------------------------------------------------------------------
# 좌우 대칭
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("width", [64, 65])
def test_mirror_left_to_right(width):
    rng = np.random.default_rng(5)
    terrain = rng.integers(0, 4, size=(H, width)).astype(np.uint8)
    food = rng.random((H, width)).astype(np.float32)
    t0, f0 = terrain.copy(), food.copy()
    assert mapio.mirror_left_to_right(terrain, food) is None       # 제자리 수정
    half = width // 2
    for a, a0 in ((terrain, t0), (food, f0)):
        assert np.array_equal(a[:, :half], a0[:, :half])           # 왼쪽 절반은 그대로
        assert np.array_equal(a, a[:, ::-1])                       # 결과는 좌우 대칭
        if width % 2:
            assert np.array_equal(a[:, half], a0[:, half])         # 가운데 열은 그대로
    x = np.arange(half)
    assert np.array_equal(terrain[:, mapio.mirror_x(x, width)], t0[:, x])
    only = t0.copy()
    mapio.mirror_left_to_right(only)                               # food 없이도 된다
    assert np.array_equal(only, terrain)


# ---------------------------------------------------------------------------
# make_map_dict → rasterize
# ---------------------------------------------------------------------------
def _world_like():
    rng = np.random.default_rng(11)
    terrain = np.zeros((H, W), dtype=np.uint8)
    terrain[rng.random((H, W)) < 0.15] = 1
    terrain[rng.random((H, W)) < 0.05] = 2
    terrain[rng.random((H, W)) < 0.10] = 3
    sources = [{"x": 20, "y": 15, "r": 5, "amount": 30, "infinite": False, "alive": True},
               {"x": 45.5, "y": 30, "r": 4, "amount": 12, "infinite": True, "alive": True}]
    return terrain, sources


def test_make_map_dict_identity_sources_only():
    terrain, sources = _world_like()
    base = mapio.rasterize(mapio.make_map_dict(terrain, None, [(5.5, 6.25)], sources))
    assert np.array_equal(base["terrain"], terrain)
    d = mapio.make_map_dict(terrain, base["food"], [(5.5, 6.25)], sources, name="내 맵", kind="battle",
                            settings={"food_regen": False}, description="설명")
    assert "food_raster" not in d and "terrain_raster" in d and d["terrain_shapes"] == []
    assert (d["name"], d["kind"], d["description"], d["settings"]) == ("내 맵", "battle", "설명", {"food_regen": False})
    assert d["nests"] == [{"x": 5.5, "y": 6.25}] and (d["width"], d["height"]) == (W, H)
    assert d["food_sources"][1] == {"x": 45.5, "y": 30, "r": 4, "amount": 12, "infinite": True}
    r = mapio.rasterize(d)
    assert all(np.array_equal(r[k], base[k]) for k in r)


def test_make_map_dict_identity_painted_and_eaten(tmp_path):
    terrain, sources = _world_like()
    base = mapio.rasterize(mapio.make_map_dict(terrain, None, [(5, 6)], sources))
    free = mapio.passable_mask(terrain)
    food = base["food"].copy()
    food[base["source_id"] == 0] *= 0.37                         # 일부 먹힘
    paint = mapio.shape_mask({"type": "circle", "x": 50, "y": 8, "r": 3}, W, H) & free
    food[paint] = 44.0                                           # 붓으로 칠한 먹이
    dead = sources + [{"x": 10, "y": 40, "r": 3, "amount": 30, "infinite": False, "alive": False}]
    d = mapio.make_map_dict(terrain, food, [(5, 6)], dead, challenge={"type": "maze"})
    assert "food_raster" in d and len(d["food_sources"]) == 2 and d["challenge"] == {"type": "maze"}
    r = mapio.rasterize(d)
    assert np.array_equal(r["terrain"], terrain) and np.array_equal(r["food"], food)
    assert np.array_equal(r["source_id"], base["source_id"]) and np.array_equal(r["infinite"], base["infinite"])
    # 파일을 거쳐도 같다
    mapio.save_map(tmp_path / "m.json", d)
    r2 = mapio.rasterize(mapio.load_map(tmp_path / "m.json"))
    assert all(np.array_equal(r[k], r2[k]) for k in r)
    # 벽 위에 남은 먹이는 저장하지 않는다
    dirty = food.copy()
    dirty[~free] = 9.0
    assert np.array_equal(mapio.rasterize(mapio.make_map_dict(terrain, dirty, [], sources))["food"], food)


def test_make_map_dict_empty_terrain_has_no_raster():
    d = mapio.make_map_dict(np.zeros((H, W), np.uint8), np.zeros((H, W), np.float32), [(3, 3)], [])
    assert "terrain_raster" not in d and "food_raster" not in d
    r = mapio.rasterize(d)
    assert not r["terrain"].any() and not r["food"].any()
    with pytest.raises(ValueError):
        mapio.make_map_dict(np.zeros((H, W), np.uint8), np.zeros((H, W + 1), np.float32), [], [])
