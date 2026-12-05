"""개미 왕국 Dear PyGui 앱: 화면 배치, UI 루프, 월드 뷰 조작, 시간 막대, 단축키, 저장 (명세 9장).

화면 구성
---------
상단 모드 탭(생태계 · 대전 · 도전 과제 · 설계도 에디터 · 리그, 탭마다 설정 줄과 "새로 시작")
아래로 왼쪽 도구 패널 | 가운데 월드 뷰(대전이면 위에 점수판) | 오른쪽 정보 패널, 맨 아래 시간 막대.
설계도 에디터·리그 탭은 탭 안에 자기 화면을 그리고 시뮬레이션 영역은 숨긴다.

시뮬레이션은 모드(생태계·대전·도전 과제)마다 따로 둔다(`Session`). 지금 보이는 탭의 시뮬레이션만
진행한다. UI 루프는 실시간 tick 예산(배속 × 30 × 경과 시간)만큼 `sim.step()` 을 부르되 프레임당
시간 상한을 둬서 화면이 멈추지 않게 한다. "최대" 배속은 화면을 초당 4회만 갱신하고 그 사이에 tick 을
최대로 돌린다.

자동 검증용 훅: ``App.run(max_frames=N, script=[(frame, callable), ...])`` 은 정해진 프레임에
callable(app) 을 부르고 N 프레임 뒤 끝낸다. 오류는 ``app.errors`` 에 쌓인다.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np

import dearpygui.dearpygui as dpg

from .. import backend, mapio
from ..backend import to_numpy
from ..colony import Blueprint
from ..config import DEATH_NAMES, EMPTY, MUD, SEASON_NAMES, WALL, WATER, Config
from ..render import ANT_MODES, Camera, Renderer, RenderOptions
from ..sim import Simulation
from . import common
from .common import SPEED_LABELS, SPEEDS
from .fonts import load_korean_font

try:  # 도전 과제 러너 (다른 담당이 만든다; 없으면 탭에 "준비 중")
    from .. import challenges as _challenges

    ChallengeRunner = getattr(_challenges, "ChallengeRunner", None)
except Exception:  # pragma: no cover
    _challenges = None
    ChallengeRunner = None

SIM_MODES = ("ecosystem", "battle", "challenge")
MODE_LABELS = {"ecosystem": "생태계", "battle": "대전", "challenge": "도전 과제",
               "editor": "설계도 에디터", "league": "리그"}
TAB_ORDER = ("ecosystem", "battle", "challenge", "editor", "league")

LEFT_W = 272
RIGHT_W = 410
TIMEBAR_H = 34
SCORE_H = 82
MIN_VIEW_W, MIN_VIEW_H = 240, 160

TOOLS = (
    ("wall", "벽"), ("water", "물"), ("mud", "진흙"), ("erase", "지우개 (빈 땅)"),
    ("food", "먹이"), ("nest", "둥지 배치"), ("phero_erase", "페로몬 지우개"),
    ("anteater", "개미핥기 소환"), ("select", "개미 선택"),
)
TERRAIN_TOOL_VALUE = {"wall": WALL, "water": WATER, "mud": MUD, "erase": EMPTY}
CTRL_KEYS = tuple(getattr(dpg, n) for n in ("mvKey_LControl", "mvKey_RControl", "mvKey_ModCtrl") if hasattr(dpg, n))

# 뷰 해상도 "자동": 재생 중 시뮬레이션을 뺀 프레임 비용(합성·전송·패널·그리기)을 AUTO_WINDOW 초마다 평균 내어
# AUTO_DROP_COST 보다 크면(≈30 fps 미만) 한 단계 낮추고, AUTO_RAISE_COST 보다 작으면 한 단계 올린다.
# GPU 가 있는 PC 는 100% 그대로, 소프트웨어 GL(GPU 없음)에서는 75%·50% 로 내려가 30 fps 이상을 지킨다.
AUTO_SCALES = (1.0, 0.75, 0.5)
AUTO_WINDOW = 3.0
AUTO_DROP_COST = 0.030
AUTO_RAISE_COST = 0.018
AUTO_RAISE_BLOCK = 90.0        # 낮춘 뒤 그 해상도로는 이 시간(초) 동안 다시 올리지 않는다 (오르내림 방지)
BLANK_MAP_ID = "__blank__"
CURRENT_MAP_ID = "__current__"


# ======================================================================
class Session:
    """모드 하나의 시뮬레이션과 그 화면 상태(카메라, 선택 개미, 따라가기 꼬리, 과제 러너)."""

    TRAIL_LEN = 200

    def __init__(self, mode: str, sim: Simulation, map_id: str = "", map_label: str = ""):
        self.mode = mode
        self.sim = sim
        self.map_id = map_id
        self.map_label = map_label
        self.camera = Camera(sim.world.W * 0.5, sim.world.H * 0.5, 1.0)
        self.camera_fitted = False
        self.runner = None
        self.sel_slot = -1
        self.sel_uid = -1
        self.sel_dead = None            # {"cause", "tick"} — 선택 개미가 죽었을 때
        self.sel_last = None            # 마지막으로 읽은 ant_info
        self.trail: deque = deque(maxlen=self.TRAIL_LEN)
        self.follow = False
        self.result_shown = False
        self.record_done = False
        self.record_best = None
        sim.callbacks.append(self._on_tick)

    # -- 선택 개미 추적 (매 tick, sim.callbacks) -------------------------------
    def _on_tick(self, sim) -> None:
        s = self.sel_slot
        if s < 0 or self.sel_dead is not None:
            return
        A = sim.ants
        if int(A.uid[s]) != self.sel_uid:
            self.sel_dead = {"cause": "알 수 없음", "tick": int(sim.tick)}
            return
        if not bool(A.alive[s]):
            cause = DEATH_NAMES[int(A.death_cause[s])] or "알 수 없음"
            self.sel_dead = {"cause": cause, "tick": int(A.death_t[s])}
            return
        self.trail.append((float(A.pos[s, 0]), float(A.pos[s, 1])))

    def select(self, slot: int) -> None:
        self.trail.clear()
        self.sel_dead = None
        self.sel_last = None
        if slot is None or slot < 0:
            self.sel_slot = -1
            self.sel_uid = -1
            self.follow = False
            return
        A = self.sim.ants
        self.sel_slot = int(slot)
        self.sel_uid = int(A.uid[slot])
        if bool(A.alive[slot]):
            self.trail.append((float(A.pos[slot, 0]), float(A.pos[slot, 1])))
        else:
            self.sel_dead = {"cause": DEATH_NAMES[int(A.death_cause[slot])] or "알 수 없음",
                             "tick": int(A.death_t[slot])}

    def after_restore(self) -> None:
        """되돌리기·불러오기 뒤: 선택 개미를 다시 확인하고 꼬리를 비운다."""
        s = self.sel_slot
        self.trail.clear()
        if s >= 0:
            A = self.sim.ants
            if int(A.uid[s]) == self.sel_uid and bool(A.alive[s]):
                self.sel_dead = None
            else:
                self.select(-1)
        self.result_shown = bool(self.sim.finished)
        if self.runner is not None:
            # 과제 러너도 그 tick 의 상태로 (자동 스냅샷 시점이면 그때 상태, 아니면 다시 재고 기록은 저장 안 함)
            self.runner.on_restore()
            self.record_done = self.runner.phase == "done"

    def close(self) -> None:
        cbs = self.sim.callbacks
        while self._on_tick in cbs:
            cbs.remove(self._on_tick)
        if self.runner is not None:
            try:
                self.runner.detach()
            except Exception:
                pass
            self.runner = None


# ======================================================================
class App:
    def __init__(self, width: int = 1600, height: int = 900, map_name: str | None = None,
                 seed: int | None = None, ants: int | None = None, mode: str = "ecosystem",
                 load: str | None = None, cfg: Config | None = None, font_size: int = 15,
                 vsync: bool = True, start_playing: bool = True, render_scale: float | None = None):
        self.width = int(width)
        # 월드 뷰 텍스처 해상도 배율 (1 = 화면 픽셀 그대로). GPU 없는 PC(소프트웨어 GL)에서 낮추면 빨라진다.
        # None = 자동 (100% 에서 시작해 프레임 비용을 보고 75%·50% 로 조절)
        self.render_auto = render_scale is None
        self.render_scale = 1.0 if render_scale is None else float(min(1.0, max(0.25, render_scale)))
        self._auto_t0 = 0.0
        self._auto_costs: list[float] = []
        self._auto_block: dict[float, float] = {}
        self.height = int(height)
        self.base_cfg = (cfg or Config()).copy()
        self.init_map = map_name
        self.init_seed = int(seed) if seed is not None else int(self.base_cfg.seed)
        self.init_ants = int(ants) if ants is not None else int(self.base_cfg.initial_ants)
        self.init_mode = mode if mode in SIM_MODES else "ecosystem"
        self.init_load = load
        self.font_size = int(font_size)
        self.vsync = bool(vsync)

        self.sessions: dict[str, Session] = {}
        self.mode = self.init_mode
        self.last_sim_mode = self.init_mode
        self.playing = bool(start_playing)
        self.speed_idx = 0
        self.tool = "select"
        self.brush = 6
        self.food_amount = 30.0
        self.nest_colony = 0
        # 오버레이
        self.ov = RenderOptions()
        self.event_prefs = {"rain_enabled": False, "season_enabled": False, "anteater_enabled": False,
                            "rain_interval": int(self.base_cfg.rain_interval),
                            "anteater_interval": int(self.base_cfg.anteater_interval)}
        self.renderer = Renderer(channels=3)      # RGB 텍스처: 전송량 25% 감소
        self.view_w, self.view_h = 900, 700
        self.errors: list[str] = []
        self.status = ""
        self.status_t = 0.0
        self.font_path = None
        self.frame = 0
        self.fps = 0.0
        self.tps = 0.0
        self._fps_acc = deque(maxlen=60)
        self._tick_hist: deque = deque(maxlen=90)
        self._tick_budget = 0.0
        self._last_time = time.perf_counter()
        self._render_cost = 0.03
        self._mouse_prev = (False, False)
        self._hover_world = None
        self._last_paint = None
        self._pan_last = None
        self._text_inputs: list = []
        self._pending_delete: list = []
        self._pending_frame = 0
        self._throttle: dict[str, float] = {}
        self._script: list = []
        self._closed = False
        self._built = False
        self._exit_requested = False
        self.timing = {"step": 0.0, "compose": 0.0, "upload": 0.0, "panels": 0.0, "render": 0.0}
        self._build()

    # ==================================================================
    # 만들기
    # ==================================================================
    def _build(self) -> None:
        dpg.create_context()
        _, self.font_path = load_korean_font(dpg, self.font_size)
        self._make_themes()
        with dpg.texture_registry() as self.tex_registry:
            self.tex = dpg.add_raw_texture(self.view_w, self.view_h,
                                           np.zeros((self.view_h, self.view_w, 3), dtype=np.float32),
                                           format=dpg.mvFormat_Float_rgb)
        self._tex_size = (self.view_w, self.view_h)
        self._img_size = (self.view_w, self.view_h)
        self._view_key = None
        self._view_time = 0.0
        self._view_dirty = 0          # 도구로 칠할 때마다 올려서 멈춘 상태에서도 바로 다시 그린다

        from .battle import ResultWindow, Scoreboard
        from .challenge_tab import ChallengeTab
        from .editor import BlueprintEditor
        from .graphs import GraphPanel
        from .league_tab import LeagueTab
        from .panels import AntPanel, EventLogPanel, LeftPanel
        from .settings import SettingsWindow

        with dpg.window(tag="main_window", no_scrollbar=True) as self.main_window:
            with dpg.tab_bar(callback=self._on_tab) as self.tab_bar:
                self.tab_ids = {}
                with dpg.tab(label="생태계") as t:
                    self.tab_ids[t] = "ecosystem"
                    self._build_eco_tab()
                with dpg.tab(label="대전") as t:
                    self.tab_ids[t] = "battle"
                    self._build_battle_tab()
                with dpg.tab(label="도전 과제") as t:
                    self.tab_ids[t] = "challenge"
                    self.challenge = ChallengeTab(self)
                    self.challenge.build_tab()
                with dpg.tab(label="설계도 에디터") as t:
                    self.tab_ids[t] = "editor"
                    self.editor = BlueprintEditor(self)
                    self.editor.build()
                with dpg.tab(label="리그") as t:
                    self.tab_ids[t] = "league"
                    self.league = LeagueTab(self)
                    self.league.build()
            self.mode_tabs = {m: t for t, m in self.tab_ids.items()}

            with dpg.group(horizontal=True) as self.sim_area:
                with dpg.child_window(width=LEFT_W, height=600) as self.left_win:
                    self.left = LeftPanel(self)
                    self.left.build()
                with dpg.group() as self.center:
                    self.scoreboard = Scoreboard(self)
                    self.scoreboard.build()
                    self.view_image = dpg.add_image(self.tex, width=self.view_w, height=self.view_h)
                with dpg.child_window(width=RIGHT_W, height=600) as self.right_win:
                    self.challenge.build_panel()
                    self.ant_panel = AntPanel(self)
                    self.ant_panel.build()
                    self.graphs = GraphPanel(self)
                    self.graphs.build()
                    self.event_log = EventLogPanel(self)
                    self.event_log.build()
            with dpg.group(horizontal=True) as self.time_bar:
                self._build_time_bar()
            # 설계도 에디터·리그 탭에는 시간 막대가 없으니 알림을 이 줄에 (모든 탭에서 알림이 보이게)
            with dpg.group(horizontal=True, show=False) as self.status_bar:
                dpg.add_text("알림", color=(140, 140, 140))
                self.txt_status_alt = dpg.add_text("", color=(200, 200, 200))

        self.result_window = ResultWindow(self)
        self.result_window.build()
        self.settings = SettingsWindow(self)

        with dpg.handler_registry() as self.handlers:
            dpg.add_mouse_wheel_handler(callback=self._on_wheel)
            # key 인자를 주지 않아야 "모든 키" (DPG 2.x 기본값 mvKey_None, 1.x 는 -1 — key=-1 은 2.x 에서 아무 키도 안 옴)
            dpg.add_key_press_handler(callback=self._on_key_cb)

        dpg.create_viewport(title="개미 왕국", width=self.width, height=self.height, vsync=self.vsync,
                            min_width=1000, min_height=640, clear_color=(30, 30, 33, 255))
        dpg.setup_dearpygui()
        dpg.show_viewport()
        dpg.set_primary_window(self.main_window, True)
        self._built = True

        # 첫 시뮬레이션
        if self.init_load:
            try:
                self.load_state(self.init_load)
            except Exception as e:
                self._error(f"불러오기 실패: {e}")
        if self.mode not in self.sessions:
            self.start_mode(self.init_mode)
        self.set_mode(self.mode)
        warn = self._check_init_map()
        if warn:
            self.notify(warn, error=True)
            print(f"[개미 왕국] {warn}")

    def _check_init_map(self) -> str:
        """--map 으로 받은 이름이 프리셋도 파일도 아니면 경고 문구 (기본 맵으로 시작한다)."""
        m = self.init_map
        if not m or self.init_load:
            return ""
        ids = {"ecosystem": self.eco_map_ids, "battle": self.battle_map_ids}.get(self.init_mode)
        if ids is None:
            ids = getattr(self.challenge, "map_ids", {}) or {}
        known = {str(v) for v in ids.values() if isinstance(v, (str, Path))}
        if m in known or Path(m).is_file():
            return ""
        return f"맵 '{m}' 을(를) 찾을 수 없어 기본 맵으로 시작했습니다 (프리셋 이름 또는 맵 JSON 경로)"

    def _make_themes(self) -> None:
        # 소프트웨어 렌더러(가상 디스플레이·GPU 없는 PC)에서는 화면을 덮는 반투명 사각형 하나하나가 비싸다.
        # 주 창·자식 창·그래프 바탕을 투명하게 두고 뷰포트 지우기 색으로 바탕을 대신하면
        # 같은 화면을 두세 배 빠르게 그린다(측정: 빈 3단 배치 40 → 111 fps). 떠 있는 창은 불투명 테마를 따로 쓴다.
        with dpg.theme() as self.theme_global:
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (0, 0, 0, 0))
                dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (0, 0, 0, 0))
                dpg.add_theme_color(dpg.mvPlotCol_FrameBg, (0, 0, 0, 0), category=dpg.mvThemeCat_Plots)
                dpg.add_theme_color(dpg.mvPlotCol_PlotBg, (0, 0, 0, 0), category=dpg.mvThemeCat_Plots)
                dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 6, 5)
                dpg.add_theme_style(dpg.mvStyleVar_ItemSpacing, 6, 4)
                dpg.add_theme_style(dpg.mvStyleVar_FramePadding, 5, 3)
                dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 3)
                dpg.add_theme_style(dpg.mvStyleVar_GrabRounding, 3)
            common.add_disabled_button_colors(dpg)
        dpg.bind_theme(self.theme_global)
        with dpg.theme() as self.theme_opaque:          # 떠 있는 창(설정·결과·파일 대화상자)
            with dpg.theme_component(dpg.mvAll):
                dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (30, 30, 34, 252))
                dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (30, 30, 34, 0))
        self.theme_active = common.button_theme(dpg, (60, 130, 200))
        self.theme_go = common.button_theme(dpg, (50, 140, 80))
        self.theme_warn = common.button_theme(dpg, (170, 60, 50))
        self.theme_bar_ok = common.progress_theme(dpg, (70, 160, 90))
        self.theme_bar_bad = common.progress_theme(dpg, (200, 60, 50))
        self.series_themes: dict = {}

    def series_theme(self, color, weight: float = 1.6, fill_alpha=None):
        key = (tuple(int(c) for c in color), weight, fill_alpha)
        th = self.series_themes.get(key)
        if th is None:
            th = common.line_theme(dpg, key[0], weight, fill_alpha)
            self.series_themes[key] = th
        return th

    def track_input(self, item):
        """텍스트·숫자 입력 위젯 등록 (포커스가 있으면 단축키를 무시하기 위해)."""
        self._text_inputs.append(item)
        return item

    # -- 탭 설정 줄 -------------------------------------------------------
    def _map_combo_items(self, kinds, extra_first=(), extra_last=()):
        ch = common.map_choices(kinds)
        items = [lab for lab, _ in extra_first] + [c["label"] for c in ch] + [lab for lab, _ in extra_last]
        ids = {lab: mid for lab, mid in extra_first}
        ids.update({c["label"]: c["id"] for c in ch})
        ids.update({lab: mid for lab, mid in extra_last})
        return items, ids

    def _label_for(self, ids: dict, map_id: str, default: str) -> str:
        for lab, mid in ids.items():
            if mid == map_id:
                return lab
        return default

    def _build_eco_tab(self) -> None:
        items, self.eco_map_ids = self._map_combo_items(
            ("ecosystem", "challenge", "battle"),
            extra_last=(("빈 맵 (직접 그리기)", BLANK_MAP_ID), ("현재 그린 맵", CURRENT_MAP_ID)))
        init_id = self.init_map if (self.init_map and self.init_mode == "ecosystem") else "empty"
        default = self._label_for(self.eco_map_ids, init_id, items[0] if items else "")
        if self.init_map and self.init_mode == "ecosystem" and default == (items[0] if items else ""):
            default = self._register_custom_map(self.eco_map_ids, items, self.init_map) or default
        with dpg.group(horizontal=True):
            dpg.add_text("맵")
            self.eco_map = dpg.add_combo(items, default_value=default, width=190)
            dpg.add_text("시드")
            self.eco_seed = self.track_input(dpg.add_input_int(default_value=self.init_seed, width=95))
            dpg.add_text("초기 개미")
            self.eco_ants = self.track_input(dpg.add_input_int(default_value=self.init_ants, width=95,
                                                               min_value=10, max_value=5000,
                                                               min_clamped=True, max_clamped=True))
            self.eco_evo_off = dpg.add_checkbox(label="진화 끄기", default_value=not self.base_cfg.evolution)
            b = dpg.add_button(label="새로 시작", callback=lambda: self.start_mode("ecosystem"))
            dpg.bind_item_theme(b, self.theme_go)
            dpg.add_text("  단일 군집: 페로몬 길(1단계)과 유전자 진화(2단계)", color=(160, 160, 160))

    def _register_custom_map(self, ids: dict, items: list, path: str):
        """--map 으로 받은 파일 경로를 콤보에 추가한다."""
        p = Path(path)
        if not p.is_file():
            return None
        lab = f"파일: {p.name}"
        ids[lab] = str(p)
        items.append(lab)
        return lab

    def _build_battle_tab(self) -> None:
        items, self.battle_map_ids = self._map_combo_items(
            ("battle", "ecosystem", "challenge"), extra_last=(("현재 그린 맵", CURRENT_MAP_ID),))
        init_id = self.init_map if (self.init_map and self.init_mode == "battle") else "sym_plain"
        default = self._label_for(self.battle_map_ids, init_id, items[0] if items else "")
        if self.init_map and self.init_mode == "battle" and self._label_for(self.battle_map_ids, init_id, "") == "":
            default = self._register_custom_map(self.battle_map_ids, items, self.init_map) or default
        bps = common.list_blueprints()
        labels = [b["label"] for b in bps]
        with dpg.group(horizontal=True):
            dpg.add_text("맵")
            self.battle_map = dpg.add_combo(items, default_value=default, width=150)
            dpg.add_text("시드")
            self.battle_seed = self.track_input(dpg.add_input_int(default_value=self.init_seed, width=90))
            dpg.add_text("군집 A")
            self.battle_bp_a = dpg.add_combo(labels, default_value=labels[0] if labels else "", width=160)
            dpg.add_text("군집 B")
            self.battle_bp_b = dpg.add_combo(labels, default_value=labels[1] if len(labels) > 1 else
                                             (labels[0] if labels else ""), width=160)
            dpg.add_text("제한 시간")
            self.battle_limit = self.track_input(dpg.add_input_int(
                default_value=int(self.base_cfg.battle_time_limit), width=100, step=0,
                min_value=1000, min_clamped=True))
            b = dpg.add_button(label="새로 시작", callback=lambda: self.start_mode("battle"))
            dpg.bind_item_theme(b, self.theme_go)
            dpg.add_button(label="결과 보기", callback=lambda: self.show_battle_result(force=True))

    def refresh_blueprint_lists(self) -> None:
        """설계도를 저장·삭제한 뒤 대전·리그 탭의 목록을 다시 읽는다."""
        labels = [b["label"] for b in common.list_blueprints()]
        for combo in (self.battle_bp_a, self.battle_bp_b):
            cur = dpg.get_value(combo)
            dpg.configure_item(combo, items=labels)
            if cur not in labels and labels:
                dpg.set_value(combo, labels[0])
        self.league.refresh_blueprints()
        self.editor.refresh_list()

    # -- 시간 막대 ---------------------------------------------------------
    def _build_time_bar(self) -> None:
        self.btn_play = dpg.add_button(label="일시정지", width=78, callback=lambda: self.toggle_play())
        dpg.add_button(label="한 tick", callback=lambda: self.step_once())
        dpg.add_text("배속")
        self.speed_btns = []
        for i, lab in enumerate(SPEED_LABELS):
            b = dpg.add_button(label=lab, width=40 if i < 6 else 46, callback=self._speed_cb, user_data=i)
            self.speed_btns.append(b)
        dpg.add_text("|", color=(120, 120, 120))
        self.txt_time = dpg.add_text("tick 0")
        dpg.add_text("|", color=(120, 120, 120))
        self.txt_perf = dpg.add_text("")
        dpg.add_text("|", color=(120, 120, 120))
        # 시간 막대는 짧게: "NumPy (CPU)" — 자세한 사유(CuPy 를 못 쓴 까닭)는 풍선 도움말로
        short = f"{backend.BACKEND_NAME} ({'GPU' if backend.IS_GPU else 'CPU'})"
        self.txt_backend = dpg.add_text(f"백엔드: {short}",
                                        color=(150, 220, 150) if backend.IS_GPU else (220, 200, 120))
        with dpg.tooltip(self.txt_backend):
            dpg.add_text(f"시뮬레이션 백엔드: {backend.BACKEND_NAME}"
                         + (f"\n{backend.BACKEND_NOTE}" if backend.BACKEND_NOTE else "")
                         + ("" if backend.IS_GPU else "\nGPU(CuPy) 없이 CPU(NumPy)로 계산합니다."))
        self.txt_status = dpg.add_text("", color=(200, 200, 200))
        with dpg.tooltip(self.txt_status, show=False) as self.tip_status:
            self.txt_status_full = dpg.add_text("", wrap=700)
        self._refresh_speed_buttons()

    def _speed_cb(self, sender, app_data, user_data) -> None:
        self.set_speed(int(user_data))

    def _refresh_speed_buttons(self) -> None:
        for i, b in enumerate(self.speed_btns):
            dpg.bind_item_theme(b, self.theme_active if i == self.speed_idx else 0)
        dpg.configure_item(self.btn_play, label="일시정지" if self.playing else "재생")

    # ==================================================================
    # 세션 (모드별 시뮬레이션)
    # ==================================================================
    @property
    def session(self) -> Session | None:
        if self.mode in SIM_MODES:
            return self.sessions.get(self.mode)
        return None

    @property
    def sim(self) -> Simulation | None:
        s = self.session
        return s.sim if s is not None else None

    def display_session(self) -> Session | None:
        """지금 보이는(또는 마지막으로 보인) 시뮬레이션 세션."""
        s = self.session
        if s is not None:
            return s
        return self.sessions.get(self.last_sim_mode) or next(iter(self.sessions.values()), None)

    def current_map_dict(self, kind: str | None = None) -> dict:
        """지금 보이는 시뮬레이션의 지형·먹이·둥지를 맵 dict 로 ("현재 그린 맵", "맵만 저장")."""
        sess = self.display_session()
        if sess is None:
            return mapio.blank_map()
        sim = sess.sim
        w = sim.world
        terrain = to_numpy(w.terrain).copy()
        pud = to_numpy(w.puddle)
        terrain[pud & (terrain == WATER)] = EMPTY          # 비가 만든 물웅덩이는 맵에 남기지 않는다
        food = to_numpy(w.food).copy()
        nests = [{"x": float(x), "y": float(y)} for x, y in w.nests]
        srcs = [dict(s) for s in w.sources if s.get("alive", True)]
        md = sim.map_data or {}
        name = md.get("name", "사용자 맵")
        if not str(name).startswith("사용자"):
            name = f"사용자 맵 ({name})"
        return mapio.make_map_dict(terrain, food, nests, srcs, name=name,
                                   kind=kind or md.get("kind", "ecosystem"),
                                   settings=dict(md.get("settings", {}) or {}),
                                   challenge=md.get("challenge"))

    @staticmethod
    def map_record_id(md: dict, prefix: str) -> str:
        """프리셋이 아닌 맵의 기록 키: ``prefix#내용해시``. 이름이 같아도 지형·먹이·둥지가 다르면 기록이 섞이지 않는다."""
        body = {k: v for k, v in md.items() if k not in ("name", "description")}
        h = hashlib.sha1(json.dumps(body, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:8]
        return f"{prefix}#{h}"

    def _resolve_map_choice(self, ids: dict, label: str, kind: str):
        """콤보 항목 → (Simulation 에 줄 맵, 기록 키 map_id, 화면 이름).

        기록 키: 프리셋은 파일 stem(예 ``open_field``), 파일 맵은 ``file:<stem>#해시``,
        빈 맵·현재 그린 맵은 ``blank#해시`` / ``custom#해시``.
        """
        mid = ids.get(label, label)
        if mid == BLANK_MAP_ID:
            cfg = self.base_cfg
            md = mapio.blank_map(width=int(cfg.width), height=int(cfg.height),
                                 kind=kind if kind in ("ecosystem", "battle") else "ecosystem")
            return md, self.map_record_id(md, "blank"), "빈 맵"
        if mid == CURRENT_MAP_ID:
            md = self.current_map_dict(kind=kind if kind != "challenge" else None)
            return md, self.map_record_id(md, "custom"), "현재 그린 맵"
        if isinstance(mid, dict):                                    # (옛 방식) 맵 dict 를 직접 넣은 항목
            return mid, self.map_record_id(mid, "custom"), label
        mid = str(mid)
        if mid not in common.preset_map_ids() and Path(mid).is_file():
            md = mapio.load_map(mid)
            return md, self.map_record_id(md, f"file:{Path(mid).stem}"), label
        return mid, mid, label

    def _apply_event_prefs(self, sim) -> None:
        for k, v in self.event_prefs.items():
            setattr(sim.cfg, k, v)

    def install_session(self, sess: Session, switch: bool = True) -> None:
        old = self.sessions.get(sess.mode)
        if old is not None and old is not sess:
            old.close()
        self.sessions[sess.mode] = sess
        self._tick_budget = 0.0
        self._tick_hist.clear()
        if switch:
            self.set_mode(sess.mode)
        self.left.sync_from_sim()
        self.graphs.reset()
        self.event_log.reset()
        self.ant_panel.reset()
        if sess.mode == "challenge":
            self.challenge.reset()
        if sess.mode == "battle" and self._built:
            self.result_window.sync(sess.sim)                       # 옛 대전 결과 창이 남지 않게
        self.settings.sync_from_sim()

    def start_mode(self, mode: str) -> Session | None:
        """탭의 설정으로 그 모드의 시뮬레이션을 새로 시작한다."""
        try:
            if mode == "ecosystem":
                sess = self._start_ecosystem()
            elif mode == "battle":
                sess = self._start_battle()
            elif mode == "challenge":
                sess = self.challenge.start()
            else:
                return None
        except Exception as e:
            self._error(f"시작하지 못했습니다: {e}", tb=True)
            return None
        if sess is not None:
            self.install_session(sess, switch=(self.mode == mode or not self._built))
            self.notify(f"{MODE_LABELS[mode]}: 새로 시작 ({sess.map_label}, 시드 {sess.sim.cfg.seed})")
        return sess

    def _start_ecosystem(self) -> Session:
        cfg = self.base_cfg.copy()
        cfg.initial_ants = int(min(5000, max(10, dpg.get_value(self.eco_ants))))
        cfg.evolution = not bool(dpg.get_value(self.eco_evo_off))
        md, mid, lab = self._resolve_map_choice(self.eco_map_ids, dpg.get_value(self.eco_map), "ecosystem")
        seed = int(dpg.get_value(self.eco_seed))
        sim = Simulation(cfg, md, mode="ecosystem", seed=seed)
        self._apply_event_prefs(sim)
        return Session("ecosystem", sim, mid, lab)

    def _blueprint_from_label(self, label: str) -> Blueprint:
        for b in common.list_blueprints():
            if b["label"] == label:
                return Blueprint.load(b["path"])
        return Blueprint.load("basic")

    def _start_battle(self) -> Session:
        cfg = self.base_cfg.copy()
        cfg.battle_time_limit = int(max(1000, dpg.get_value(self.battle_limit)))
        md, mid, lab = self._resolve_map_choice(self.battle_map_ids, dpg.get_value(self.battle_map), "battle")
        bp_a = self._blueprint_from_label(dpg.get_value(self.battle_bp_a))
        bp_b = self._blueprint_from_label(dpg.get_value(self.battle_bp_b))
        seed = int(dpg.get_value(self.battle_seed))
        sim = Simulation(cfg, md, [bp_a, bp_b], mode="battle", seed=seed)
        sim.cfg.battle_time_limit = cfg.battle_time_limit
        self._apply_event_prefs(sim)
        return Session("battle", sim, mid, lab)

    # ==================================================================
    # 모드 전환
    # ==================================================================
    def _on_tab(self, sender, app_data) -> None:
        mode = self.tab_ids.get(app_data)
        if mode and mode != self.mode:
            self.set_mode(mode)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        if mode != "battle" and self._built and self.result_window.is_shown():
            dpg.configure_item(self.result_window.win, show=False)      # 대전 결과 창은 대전 탭에서만
        if self._built:
            tab = self.mode_tabs.get(mode)
            if tab is not None and dpg.get_value(self.tab_bar) != tab:
                dpg.set_value(self.tab_bar, tab)
        is_sim = mode in SIM_MODES
        dpg.configure_item(self.sim_area, show=is_sim)
        dpg.configure_item(self.time_bar, show=is_sim)
        dpg.configure_item(self.status_bar, show=not is_sim)
        if is_sim:
            if mode not in self.sessions:
                self.start_mode(mode)
                if mode not in self.sessions:
                    return
            self.last_sim_mode = mode
            self._tick_budget = 0.0
            self.left.on_mode_change()
            self.scoreboard.set_visible(mode == "battle")
            self.challenge.set_panel_visible(mode == "challenge")
            self.graphs.on_mode_change()
            self.event_log.reset()
            self.ant_panel.reset()
            self.settings.sync_from_sim()
            self._throttle.clear()
        elif mode == "editor":
            self.editor.on_show()
        elif mode == "league":
            self.league.on_show()

    # ==================================================================
    # 시간 조작
    # ==================================================================
    def toggle_play(self) -> None:
        self.playing = not self.playing
        self._tick_budget = 0.0
        self._refresh_speed_buttons()

    def set_playing(self, on: bool) -> None:
        self.playing = bool(on)
        self._tick_budget = 0.0
        self._refresh_speed_buttons()

    def step_once(self) -> None:
        sim = self.sim
        if sim is None:
            return
        if self.playing:
            self.set_playing(False)
        t0 = time.perf_counter()
        sim.step(1)
        self._tick_hist.append((time.perf_counter(), 1))
        self.timing["step"] = time.perf_counter() - t0

    def set_speed(self, idx: int) -> None:
        self.speed_idx = int(min(len(SPEEDS) - 1, max(0, idx)))
        self._tick_budget = 0.0
        self._refresh_speed_buttons()

    @property
    def speed(self):
        return SPEEDS[self.speed_idx]

    def _advance(self, now: float, dt: float) -> None:
        sim = self.sim
        t0 = time.perf_counter()
        done = 0
        if sim is None or not self.playing or sim.finished:
            self._tick_budget = 0.0
            self.timing["step"] = 0.0
            return
        base = float(sim.cfg.base_tps or 30)
        if self.speed is None:
            # 최대: 화면을 초당 4회만 갱신하고 그 사이 tick 을 최대로
            deadline = now + max(0.05, 0.25 - self._render_cost)
            while not sim.finished:
                sim.step(1)
                done += 1
                if time.perf_counter() >= deadline:
                    break
        else:
            rate = base * self.speed
            self._tick_budget = min(self._tick_budget + rate * dt, max(2.0, rate * 0.2))
            n = int(self._tick_budget)
            cap = 0.045 if self.speed <= 10 else 0.08     # 프레임당 시뮬레이션 시간 상한 (초)
            while done < n and not sim.finished:
                sim.step(1)
                done += 1
                if time.perf_counter() - t0 > cap:
                    break
            self._tick_budget -= done
            if done < n:                                  # 따라가지 못한 몫은 버린다 (밀리지 않게)
                self._tick_budget = min(self._tick_budget, 1.0)
        if done:
            self._tick_hist.append((time.perf_counter(), done))
        self.timing["step"] = time.perf_counter() - t0

    # ==================================================================
    # 월드 뷰 좌표·조작 (테스트에서 직접 부를 수 있는 메서드)
    # ==================================================================
    def view_to_world(self, sx: float, sy: float):
        sess = self.session
        if sess is None:
            return 0.0, 0.0
        return sess.camera.screen_to_world(sx, sy, self.view_w, self.view_h)

    def world_to_view(self, wx: float, wy: float):
        sess = self.session
        if sess is None:
            return 0.0, 0.0
        return sess.camera.world_to_screen(wx, wy, self.view_w, self.view_h)

    def zoom_view(self, wheel: float, sx: float | None = None, sy: float | None = None) -> None:
        """휠 한 칸 = 1.18배. (sx, sy) 는 뷰 픽셀 좌표 (없으면 가운데)."""
        sess = self.session
        if sess is None:
            return
        if sx is None:
            sx, sy = self.view_w * 0.5, self.view_h * 0.5
        wheel = float(wheel)
        if not math.isfinite(wheel):
            return
        wheel = min(60.0, max(-60.0, wheel))       # 1.18^60 ≈ 2만 배: 줌 한계(0.5~8)를 넘기기에 충분
        sess.camera.zoom_at(1.18 ** wheel, sx, sy, self.view_w, self.view_h)
        sess.camera.clamp(sess.sim.world.W, sess.sim.world.H)

    def pan_view(self, dx_px: float, dy_px: float) -> None:
        sess = self.session
        if sess is None:
            return
        sess.camera.pan(dx_px, dy_px)
        sess.camera.clamp(sess.sim.world.W, sess.sim.world.H)
        sess.follow = False

    def center_view(self, wx: float, wy: float) -> None:
        sess = self.session
        if sess is not None:
            sess.camera.center_on(wx, wy)
            sess.follow = False

    def fit_view(self) -> None:
        sess = self.session
        if sess is not None:
            sess.camera.fit(sess.sim.world.W, sess.sim.world.H, self.view_w, self.view_h)

    def brush_radius(self) -> float:
        return max(0.5, self.brush * 0.5)

    def apply_tool(self, sx: float, sy: float, press: bool = True, prev=None) -> None:
        """뷰 픽셀 (sx, sy) 에 현재 도구를 쓴다. press=False 는 끌기 중(붓 도구만 동작).

        prev: 끌기 중 직전 월드 좌표 — 붓 자국을 이어서 칠한다.
        """
        sess = self.session
        if sess is None:
            return
        self._view_dirty += 1
        sim = sess.sim
        world = sim.world
        wx, wy = self.view_to_world(sx, sy)
        tool = self.tool
        r = self.brush_radius()

        def brush_center(x, y):
            # 셀 인덱스 = 점 규약: 마우스 실수 좌표에서 0.5 를 빼야 셀 중심 기준 원이 된다.
            # 작은 붓(반지름 < 1.5)은 마우스 아래 셀 중심에 맞춘다 — 실수 중심이면 브러시 1 이
            # 어느 셀 중심에도 0.5 안에 들지 않아 아무것도 칠하지 못한다.
            if r < 1.5:
                return float(math.floor(x)), float(math.floor(y))
            return x - 0.5, y - 0.5

        px, py = brush_center(wx, wy)
        if tool in TERRAIN_TOOL_VALUE:
            if prev is not None:
                qx, qy = brush_center(*prev)
                shape = {"type": "line", "x1": qx, "y1": qy, "x2": px, "y2": py,
                         "width": 2.0 * max(r, 0.5)}
                mask = mapio.shape_mask(shape, world.W, world.H)
                if mask.any():
                    world.apply_mask_terrain(mask, TERRAIN_TOOL_VALUE[tool])
            else:
                world.paint_terrain(px, py, r, TERRAIN_TOOL_VALUE[tool])
        elif tool in ("food", "phero_erase"):
            pts = [(px, py)]
            if prev is not None:
                qx, qy = brush_center(*prev)
                d = math.hypot(px - qx, py - qy)
                k = int(min(64, d / max(0.5, r * 0.5)))
                pts = [(qx + (px - qx) * i / (k + 1), qy + (py - qy) * i / (k + 1)) for i in range(1, k + 1)] + pts
                if r < 1.5:
                    pts = [(float(round(x)), float(round(y))) for x, y in pts]
            for x, y in pts:
                if tool == "food":
                    world.paint_food(x, y, r, self.food_amount)
                else:
                    c = self.ov.phero_colony
                    world.erase_pheromone(x, y, r, None if c < 0 else c)
        elif not press:
            return
        elif tool == "nest":
            c = min(max(0, self.nest_colony), len(sim.colonies) - 1)
            sim.place_nest(c, wx, wy)
            self.notify(f"{sim.colonies[c].name} 둥지를 ({wx:.0f}, {wy:.0f}) 로 옮겼습니다")
        elif tool == "anteater":
            p = sim.events.spawn_anteater(wx, wy)
            if p < 0:
                self.notify("개미핥기는 최대 4마리까지입니다")
        elif tool == "select":
            slot = sim.nearest_ant(wx, wy, max_dist=max(4.0, 24.0 / max(1.0, sess.camera.zoom)))
            sess.select(slot)
            self.ant_panel.reset()
            if slot < 0:
                self.notify("근처에 개미가 없습니다")

    def mirror_map(self) -> None:
        """좌우 대칭: 왼쪽 절반을 오른쪽에 거울로 복사 (대전이면 군집 2 둥지도 거울 위치로)."""
        sess = self.session
        if sess is None:
            return
        sim = sess.sim
        w = sim.world
        w.mirror_left_to_right()            # 지형·먹이·물웅덩이 + 먹이원 목록(오른쪽 것은 왼쪽의 거울로)
        self._view_dirty += 1
        if len(sim.colonies) >= 2:
            x0, y0 = w.nests[0]
            if x0 < w.W * 0.5:
                sim.place_nest(1, mapio.mirror_nest_x(x0, w.W), y0)
        self.notify("왼쪽 절반을 오른쪽에 거울로 복사했습니다")

    def toggle_follow(self) -> None:
        sess = self.session
        if sess is None:
            return
        if sess.sel_slot < 0 or sess.sel_dead is not None:
            sess.follow = False
            self.notify("따라갈 개미를 먼저 선택하세요 (개미 선택 도구)")
        else:
            sess.follow = not sess.follow
        self.ant_panel.sync_follow()

    # -- 마우스 (매 프레임 폴링) -------------------------------------------
    def _view_mouse(self):
        mx, my = dpg.get_mouse_pos(local=False)
        rx, ry = dpg.get_item_rect_min(self.view_image)
        return mx - rx, my - ry

    def _on_wheel(self, sender, app_data) -> None:
        if self.mode not in SIM_MODES or not dpg.is_item_hovered(self.view_image):
            return
        sx, sy = self._view_mouse()
        self.zoom_view(float(app_data), sx, sy)

    def _poll_mouse(self) -> None:
        if self.mode not in SIM_MODES or self.session is None:
            self._last_paint = None
            self._pan_last = None
            return
        left = dpg.is_mouse_button_down(dpg.mvMouseButton_Left)
        right = dpg.is_mouse_button_down(dpg.mvMouseButton_Right)
        hovered = dpg.is_item_hovered(self.view_image)
        sx, sy = self._view_mouse()
        pl, pr = self._mouse_prev
        # 왼쪽: 도구
        if left and hovered:
            wx, wy = self.view_to_world(sx, sy)
            if not pl:
                self.apply_tool(sx, sy, press=True)
                self._last_paint = (wx, wy)
            elif self._last_paint is not None:
                if (wx, wy) != self._last_paint:
                    self.apply_tool(sx, sy, press=False, prev=self._last_paint)
                    self._last_paint = (wx, wy)
        if not left:
            self._last_paint = None
        # 오른쪽 끌기: 화면 이동
        if right and (hovered or self._pan_last is not None):
            if self._pan_last is None:
                if not pr:
                    self._pan_last = (sx, sy)
            else:
                dx, dy = sx - self._pan_last[0], sy - self._pan_last[1]
                if dx or dy:
                    self.pan_view(dx, dy)
                self._pan_last = (sx, sy)
        if not right:
            self._pan_last = None
        self._mouse_prev = (left, right)
        self._hover_world = self.view_to_world(sx, sy) if hovered else None

    # ==================================================================
    # 단축키
    # ==================================================================
    def _typing(self) -> bool:
        for it in self._text_inputs:
            try:
                if dpg.does_item_exist(it) and dpg.is_item_active(it):
                    return True
            except Exception:
                continue
        return False

    def _on_key_cb(self, sender, app_data) -> None:
        try:
            self.on_key(int(app_data))
        except Exception as e:
            self._error(f"단축키 처리 오류: {e}", tb=True)

    def on_key(self, key: int, ctrl: bool | None = None) -> None:
        if self._typing():
            return
        if ctrl is None:
            ctrl = any(dpg.is_key_down(k) for k in CTRL_KEYS)
        if key == dpg.mvKey_F12:
            self.screenshot()
            return
        if ctrl:
            if key == dpg.mvKey_S:
                self.open_save_state_dialog()
            elif key == dpg.mvKey_O:
                self.open_load_state_dialog()
            return
        if self.mode not in SIM_MODES:
            return
        digits = [dpg.mvKey_1, dpg.mvKey_2, dpg.mvKey_3, dpg.mvKey_4, dpg.mvKey_5, dpg.mvKey_6, dpg.mvKey_7]
        if key == dpg.mvKey_Spacebar:
            self.toggle_play()
        elif key == dpg.mvKey_Period:
            self.step_once()
        elif key in digits:
            self.set_speed(digits.index(key))
        elif key == dpg.mvKey_P:
            self.left.set_overlay("pheromone", not self.ov.pheromone)
        elif key == dpg.mvKey_T:
            self.left.set_overlay("territory", not self.ov.territory)
        elif key == dpg.mvKey_G:
            self.left.set_overlay("gene_color", not self.ov.gene_color)
        elif key == dpg.mvKey_F:
            self.toggle_follow()

    # ==================================================================
    # 저장·불러오기·스크린샷
    # ==================================================================
    def save_state(self, path) -> bool:
        sess = self.session or self.display_session()
        if sess is None:
            return False
        sim = sess.sim
        try:
            # 화면 세션 정보와 과제 러너 상태도 같이 (불러온 뒤 같은 기록 키로 이어 재고, 되돌림 여부도 남는다)
            sim.extra["ui_session"] = {"mode": sess.mode, "map_id": str(sess.map_id),
                                       "map_label": str(sess.map_label)}
            if sess.runner is not None and hasattr(sess.runner, "get_state"):
                sim.extra["challenge_runner"] = sess.runner.get_state()
            else:
                sim.extra.pop("challenge_runner", None)
            sim.save(path)
            base = Simulation._base_path(path)
            self.notify(f"전체 상태 저장: {base}.json / .npz")
            return True
        except Exception as e:
            self._error(f"저장 실패: {e}", tb=True)
            return False

    def load_state(self, path) -> bool:
        try:
            sim = Simulation.load(path)
        except Exception as e:
            self._error(f"불러오기 실패: {e}", tb=not isinstance(e, (ValueError, OSError, KeyError)))
            return False
        mode = sim.mode if sim.mode in SIM_MODES else "ecosystem"
        extra = sim.extra if isinstance(getattr(sim, "extra", None), dict) else {}
        ui = extra.get("ui_session") if isinstance(extra.get("ui_session"), dict) else {}
        label = f"불러옴: {Path(Simulation._base_path(path)).name}"
        sess = Session(mode, sim, str(ui.get("map_id") or "loaded"), str(ui.get("map_label") or label))
        if mode == "challenge" and ChallengeRunner is not None:
            st = extra.get("challenge_runner")
            try:
                if isinstance(st, dict):
                    sess.runner = ChallengeRunner.from_state(sim, st)     # 저장 때의 측정을 그대로 이어 간다
                else:
                    sess.runner = ChallengeRunner(sim)                    # 상태 없음: tick > 0 이면 기록 저장 안 함
                    if ui.get("map_id"):
                        sess.runner.map_id = str(ui["map_id"])
                sess.record_done = sess.runner.phase == "done"           # 이미 끝난 과제는 다시 저장하지 않는다
            except Exception as e:
                self._error(f"과제 러너를 붙이지 못했습니다: {e}")
        sess.result_shown = bool(sim.finished)
        if self._built:
            self.install_session(sess, switch=True)
        else:
            self.sessions[mode] = sess
            self.mode = mode
        if mode == "battle":
            self._sync_battle_combos(sim)
        self.notify(f"불러왔습니다: {path} (tick {sim.tick})")
        return True

    def _sync_battle_combos(self, sim) -> None:
        """불러온 대전의 설계도 이름과 같은 항목이 있으면 대전 탭 설정 줄에도 보여 준다."""
        try:
            labels = {b["name"]: b["label"] for b in common.list_blueprints()}
            for combo, col in zip((self.battle_bp_a, self.battle_bp_b), sim.colonies):
                name = getattr(col.blueprint, "name", col.name)
                if name in labels:
                    dpg.set_value(combo, labels[name])
            dpg.set_value(self.battle_limit, int(sim.cfg.battle_time_limit))
        except Exception:
            pass

    def save_map(self, path) -> bool:
        try:
            sess = self.display_session()
            kind = sess.sim.map_data.get("kind", "ecosystem") if sess else "ecosystem"
            md = self.current_map_dict(kind=kind)
            md["name"] = Path(path).stem
            mapio.save_map(path, md)
            self.notify(f"맵 저장: {path}")
            return True
        except Exception as e:
            self._error(f"맵 저장 실패: {e}", tb=True)
            return False

    def load_map(self, path) -> bool:
        """맵 파일을 불러와 지금 모드에서 새로 시작한다 (탭의 시드·개미 수 설정을 쓴다)."""
        try:
            md = mapio.load_map(path)
        except Exception as e:
            self._error(f"맵 불러오기 실패: {e}", tb=not isinstance(e, (ValueError, OSError, KeyError)))
            return False
        mode = self.mode if self.mode in SIM_MODES else self.last_sim_mode
        lab = f"파일: {Path(path).name}"
        if mode == "ecosystem":
            ids, combo = self.eco_map_ids, self.eco_map
        elif mode == "battle":
            ids, combo = self.battle_map_ids, self.battle_map
        else:
            ids, combo = self.challenge.map_ids, self.challenge.map_combo
        ids[lab] = str(Path(path))           # 경로를 넣는다 (기록 키는 _resolve_map_choice 가 file:<stem>#해시 로)
        items = dpg.get_item_configuration(combo)["items"]
        if lab not in items:
            dpg.configure_item(combo, items=list(items) + [lab])
        dpg.set_value(combo, lab)
        sess = self.start_mode(mode)
        return sess is not None

    def screenshot(self, path=None) -> str:
        if path is None:
            common.ensure_dir(common.screenshots_dir())
            path = common.screenshots_dir() / f"ant_kingdom_{common.timestamp()}.png"
        path = Path(path)
        common.ensure_dir(path.parent)
        try:
            dpg.output_frame_buffer(file=str(path))
            self.notify(f"스크린샷: {path}")
        except Exception as e:
            self._error(f"스크린샷 실패: {e}")
        return str(path)

    # -- 파일 대화상자 ---------------------------------------------------------
    def file_dialog(self, title: str, callback, exts=(".json",), default_path=None,
                    default_filename: str = "", directory: bool = False) -> None:
        """파일 대화상자를 연다. 고르면 callback(path: str)."""
        old = getattr(self, "_dialog", None)
        if old is not None and dpg.does_item_exist(old):
            dpg.delete_item(old)
        start = Path(default_path) if default_path else Path.cwd()
        common.ensure_dir(start)

        def _ok(sender, app_data):
            path = app_data.get("file_path_name", "") if isinstance(app_data, dict) else ""
            if directory:
                path = app_data.get("current_path", path)
            if path:
                try:
                    callback(path)
                except Exception as e:
                    self._error(f"{title} 실패: {e}", tb=True)

        with dpg.file_dialog(label=title, directory_selector=directory, show=True, callback=_ok,
                             width=760, height=460, default_path=str(start),
                             default_filename=default_filename or ".", modal=True) as dlg:
            dpg.bind_item_theme(dlg, self.theme_opaque)
            if not directory:
                for e in exts:
                    dpg.add_file_extension(e, color=(150, 255, 150, 255))
                dpg.add_file_extension(".*")
        self._dialog = dlg

    def open_save_state_dialog(self) -> None:
        self.file_dialog("전체 상태 저장 (.json + .npz)", self.save_state, exts=(".json",),
                         default_path=common.saves_dir(), default_filename=f"save_{common.timestamp()}")

    def open_load_state_dialog(self) -> None:
        self.file_dialog("전체 상태 불러오기", self.load_state, exts=(".json", ".npz"),
                         default_path=common.saves_dir())

    def open_save_map_dialog(self) -> None:
        self.file_dialog("맵만 저장", lambda p: self.save_map(p if p.lower().endswith(".json") else p + ".json"),
                         default_path=common.map_dir(), default_filename=f"map_{common.timestamp()}")

    def open_load_map_dialog(self) -> None:
        self.file_dialog("맵 불러오기", self.load_map, default_path=common.map_dir())

    # ==================================================================
    # 대전 결과
    # ==================================================================
    def show_battle_result(self, force: bool = False) -> None:
        sess = self.sessions.get("battle")
        if sess is None:
            return
        if sess.sim.finished or force:
            self.result_window.show(sess.sim)
            sess.result_shown = True

    # ==================================================================
    # 알림·오류
    # ==================================================================
    def notify(self, text: str, error: bool = False) -> None:
        self.status = text
        self.status_t = time.perf_counter()
        if self._built:
            color = (255, 120, 100) if error else (200, 220, 255)
            shown = self._fit_status(text)
            dpg.set_value(self.txt_status, shown)
            dpg.configure_item(self.txt_status, color=color)
            dpg.set_value(self.txt_status_full, text)
            dpg.configure_item(self.tip_status, show=shown != text)
            dpg.set_value(self.txt_status_alt, self._fit_status(text, self.txt_status_alt))
            dpg.configure_item(self.txt_status_alt, color=color)

    def _fit_status(self, text: str, item=None) -> str:
        """알림이 창 오른쪽 끝을 넘으면 "..." 로 줄인다 (전체 문구는 풍선 도움말)."""
        try:
            x0 = float(dpg.get_item_rect_min(self.txt_status if item is None else item)[0])
            avail = float(dpg.get_viewport_client_width()) - x0 - 14.0
            size = dpg.get_text_size(text)
            if not size or avail < 60 or size[0] <= avail:
                return text
            lo, hi = 0, len(text)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if dpg.get_text_size(text[:mid] + "...")[0] <= avail:
                    lo = mid
                else:
                    hi = mid - 1
            return text[:lo].rstrip() + "..."
        except Exception:
            return text

    def _error(self, text: str, tb: bool = False) -> None:
        detail = traceback.format_exc() if tb else ""
        self.errors.append(text + ("\n" + detail if detail and "NoneType: None" not in detail else ""))
        print(f"[개미 왕국] {text}")
        if detail and "NoneType: None" not in detail:
            print(detail)
        self.notify(text, error=True)

    # ==================================================================
    # 프레임
    # ==================================================================
    def _throttled(self, key: str, period: float, now: float) -> bool:
        last = self._throttle.get(key, -1e9)
        if now - last >= period:
            self._throttle[key] = now
            return True
        return False

    def _layout(self) -> None:
        if self.mode not in SIM_MODES:
            return
        cw = dpg.get_viewport_client_width()
        ch = dpg.get_viewport_client_height()
        top = self._item_top(self.center)
        try:
            shown = bool(dpg.get_item_state(self.center).get("visible", True))
        except Exception:
            shown = True
        if shown and 0 < top < ch * 0.4:
            self._layout_top = top
        else:
            # 숨겼다가 막 다시 보인 첫 프레임은 위치가 낡은 값이다 (뷰 높이가 한 프레임 200 으로 튀며
            # 텍스처를 두 번 새로 만들던 문제): 마지막으로 잰 값을 쓴다
            top = getattr(self, "_layout_top", 64.0)
        avail_h = int(ch - top - TIMEBAR_H - 8)
        avail_h = max(MIN_VIEW_H + 40, avail_h)
        score_h = 0
        vw = int(cw - LEFT_W - RIGHT_W - 2 * 6 - 2 * 6 - 4)
        vw = max(MIN_VIEW_W, vw)
        if self.mode == "battle":
            self.scoreboard.set_width(vw)
            score_h = max(SCORE_H, self.scoreboard.measured_height() + 6)
        vh = int(avail_h - score_h)
        vh = max(MIN_VIEW_H, vh)
        dpg.configure_item(self.left_win, height=avail_h)
        dpg.configure_item(self.right_win, height=avail_h)
        if (vw, vh) != (self.view_w, self.view_h):
            self.view_w, self.view_h = vw, vh
        sess = self.session
        if sess is not None and not sess.camera_fitted:
            sess.camera.fit(sess.sim.world.W, sess.sim.world.H, self.view_w, self.view_h)
            sess.camera_fitted = True

    @staticmethod
    def _item_top(item) -> float:
        """항목의 화면(뷰포트) 기준 위쪽 y (상태에 rect_min 이 없으면 pos)."""
        try:
            st = dpg.get_item_state(item)
            if "rect_min" in st:
                return float(st["rect_min"][1])
            if "pos" in st:
                return float(st["pos"][1])
            return float(dpg.get_item_pos(item)[1])
        except Exception:
            return -1.0

    def tex_dims(self) -> tuple[int, int]:
        """월드 뷰 텍스처 크기 = 화면 크기 × render_scale."""
        s = self.render_scale
        return max(1, int(round(self.view_w * s))), max(1, int(round(self.view_h * s)))

    def set_render_scale(self, scale: float | None) -> None:
        """뷰 해상도 배율을 정한다 (None = 자동). 직접 정하면 자동 조절을 끈다."""
        if scale is None:
            self.render_auto = True
            self._auto_costs.clear()
            self._auto_block.clear()
        else:
            self.render_auto = False
            self.render_scale = float(min(1.0, max(0.25, scale)))
        if self._built and dpg.does_item_exist(self.left.combo_scale):
            dpg.set_value(self.left.combo_scale, self.render_scale_label())

    def render_scale_label(self) -> str:
        return "자동" if self.render_auto else f"{int(round(self.render_scale * 100))}%"

    def _auto_scale(self, now: float, cost: float) -> None:
        """뷰 해상도 자동 조절 (AUTO_* 상수 설명 참고). 재생 중인 시뮬레이션 탭에서만 잰다."""
        sim = self.sim
        if (not self.render_auto or not self.playing or self.mode not in SIM_MODES or sim is None
                or sim.finished):
            self._auto_t0 = now
            self._auto_costs.clear()
            return
        if now < self._auto_t0 or (not self._auto_costs and now - self._auto_t0 > AUTO_WINDOW):
            self._auto_t0 = now                 # 막 재생을 시작했다(또는 시계가 거꾸로): 창을 새로 연다
            self._auto_costs.clear()
        self._auto_costs.append(max(0.0, cost))
        if now - self._auto_t0 < AUTO_WINDOW or len(self._auto_costs) < 8:
            return
        c = float(np.mean(self._auto_costs[1:]))     # 첫 프레임(텍스처 새로 만들기 등)은 뺀다
        self._auto_t0 = now
        self._auto_costs.clear()
        cur = min(AUTO_SCALES, key=lambda s: abs(s - self.render_scale))
        i = AUTO_SCALES.index(cur)
        new = cur
        if c > AUTO_DROP_COST and i < len(AUTO_SCALES) - 1:
            j = min(len(AUTO_SCALES) - 1, i + (2 if c > 1.4 * AUTO_DROP_COST else 1))
            new = AUTO_SCALES[j]
            for s in AUTO_SCALES[:j]:
                self._auto_block[s] = now + AUTO_RAISE_BLOCK
        elif c < AUTO_RAISE_COST and i > 0 and now >= self._auto_block.get(AUTO_SCALES[i - 1], 0.0):
            new = AUTO_SCALES[i - 1]
        if new != self.render_scale:
            self.render_scale = new
            self.notify(f"뷰 해상도 자동 조절: {int(round(new * 100))}% (프레임 비용 {c * 1000:.0f} ms)")

    def _ensure_texture(self) -> None:
        if (self.view_w, self.view_h) != self._img_size:
            dpg.configure_item(self.view_image, width=self.view_w, height=self.view_h)
            self._img_size = (self.view_w, self.view_h)
        tw, th = self.tex_dims()
        if (tw, th) != self._tex_size:
            self._swap_texture(tw, th)

    def _park_texture(self) -> None:
        """편집기·리그 탭: 월드 텍스처를 1×1 로 줄인다.

        DPG 는 원시 텍스처를 화면에 보이지 않아도 매 프레임 GPU 로 올린다(소프트웨어 GL 에서 프레임당 7~9 ms).
        시뮬레이션 탭으로 돌아오면 _update_view 가 제 크기로 다시 만든다.
        """
        if self._tex_size != (1, 1):
            self._swap_texture(1, 1)
            self._view_key = None

    def _swap_texture(self, tw: int, th: int) -> None:
        for it in self._pending_delete:
            if dpg.does_item_exist(it):
                dpg.delete_item(it)
        self._pending_delete = []
        old = self.tex
        self.tex = dpg.add_raw_texture(tw, th, np.zeros((th, tw, 3), dtype=np.float32),
                                       format=dpg.mvFormat_Float_rgb, parent=self.tex_registry)
        dpg.configure_item(self.view_image, texture_tag=self.tex, width=self.view_w, height=self.view_h)
        self._pending_delete.append(old)       # 지금 프레임이 아직 쓰고 있을 수 있어 다음 프레임에 지운다
        self._pending_frame = self.frame
        self._tex_size = (tw, th)

    def _flush_pending_delete(self) -> None:
        """바꾼 텍스처를 한 프레임 뒤 지운다 (남겨 두면 DPG 가 매 프레임 계속 올린다)."""
        if self._pending_delete and self.frame > self._pending_frame:
            for it in self._pending_delete:
                if dpg.does_item_exist(it):
                    dpg.delete_item(it)
            self._pending_delete = []

    def render_options(self, sess: Session) -> RenderOptions:
        o = self.ov
        trail = np.asarray(sess.trail, dtype=np.float32) if (sess.follow and len(sess.trail) >= 2) else None
        cursor = None
        hw = getattr(self, "_hover_world", None)
        if hw is not None and (self.tool in TERRAIN_TOOL_VALUE or self.tool in ("food", "phero_erase")):
            cursor = (hw[0], hw[1], self.brush_radius())
        sel = sess.sel_slot if sess.sel_dead is None else -1
        return RenderOptions(
            pheromone=o.pheromone, phero_colony=o.phero_colony, phero_kinds=o.phero_kinds,
            territory=o.territory, show_food=True, ant_mode=o.ant_mode if o.ant_mode in ANT_MODES else "dot",
            gene_color=o.gene_color, gene_index=o.gene_index, highlight_carry=o.highlight_carry,
            show_eggs=o.show_eggs, rain_fx=True, selected_slot=sel, trail=trail, cursor=cursor,
            time=time.perf_counter())

    def _update_view(self) -> None:
        sess = self.session
        if sess is None:
            return
        sim = sess.sim
        if sess.follow and sess.sel_slot >= 0 and sess.sel_dead is None:
            A = sim.ants
            s = sess.sel_slot
            sess.camera.center_on(float(A.pos[s, 0]), float(A.pos[s, 1]))
        t0 = time.perf_counter()
        tw, th = self.tex_dims()
        opts = self.render_options(sess)
        # 멈춰 있고 아무것도 바뀌지 않았으면 다시 합성하지 않는다 (0.25초마다는 새로 그림: 놓친 변화 대비)
        key = (id(sim), sim.tick, sess.camera.key(), tw, th, self._view_dirty, sim.world.terrain_version,
               opts.pheromone, opts.phero_colony, opts.phero_kinds, opts.territory, opts.ant_mode, opts.gene_color,
               opts.gene_index, opts.highlight_carry, opts.show_eggs, opts.selected_slot, opts.cursor,
               None if opts.trail is None else len(opts.trail))
        if key == self._view_key and t0 - self._view_time < 0.25:
            self.timing["compose"] = 0.0
            self.timing["upload"] = 0.0
            return
        self._view_key = key
        self._view_time = t0
        cam = sess.camera
        if (tw, th) != (self.view_w, self.view_h):
            cam = Camera(cam.cx, cam.cy)
            cam.zoom = sess.camera.zoom * tw / self.view_w     # 줌 한계를 거치지 않고 그대로 축소
        img = self.renderer.compose(sim, cam, tw, th, opts)
        t1 = time.perf_counter()
        self._ensure_texture()
        dpg.set_value(self.tex, img)
        t2 = time.perf_counter()
        self.timing["compose"] = t1 - t0
        self.timing["upload"] = t2 - t1

    def _update_time_bar(self, now: float) -> None:
        sim = self.sim
        if sim is None:
            return
        ev = sim.events
        season = SEASON_NAMES[ev.season] if sim.cfg.season_enabled else "계절 끔"
        year = f" · {ev.year + 1}년째" if sim.cfg.season_enabled else ""
        rain = " · 비" if ev.rain_active else ""
        fin = " · 종료" if sim.finished else ""
        dpg.set_value(self.txt_time, f"tick {sim.tick:,} · {season}{year}{rain}{fin}")
        spd = "최대" if self.speed is None else f"{self.speed}배속"
        view = ""
        if self.render_scale < 1.0:
            view = f" · 뷰 {int(round(self.render_scale * 100))}%{'(자동)' if self.render_auto else ''}"
        dpg.set_value(self.txt_perf, f"{self.tps:,.0f} tick/초 · {self.fps:.0f} fps · {spd} · 개미 {sim.ants.count:,}{view}")
        if self.status and now - self.status_t > 8.0:
            self._clear_status()

    def _clear_status(self) -> None:
        self.status = ""
        dpg.set_value(self.txt_status, "")
        dpg.set_value(self.txt_status_alt, "")
        dpg.configure_item(self.tip_status, show=False)

    def _measure(self, now: float, frame_dt: float) -> None:
        self._fps_acc.append(frame_dt)
        if self._fps_acc:
            avg = sum(self._fps_acc) / len(self._fps_acc)
            self.fps = 1.0 / avg if avg > 0 else 0.0
        while self._tick_hist and now - self._tick_hist[0][0] > 1.5:
            self._tick_hist.popleft()
        if self._tick_hist:
            span = max(0.25, now - self._tick_hist[0][0]) if len(self._tick_hist) > 1 else 1.0
            self.tps = sum(n for _, n in self._tick_hist) / span
        else:
            self.tps = 0.0

    def _update_panels(self, now: float) -> None:
        t0 = time.perf_counter()
        sess = self.session
        if self.mode in SIM_MODES and sess is not None:
            if self._throttled("timebar", 0.1, now):
                self._update_time_bar(now)
            if self.mode == "battle" and self._throttled("score", 0.25, now):
                self.scoreboard.update(sess.sim)
            if self._throttled("ant", 0.2, now):
                self.ant_panel.update(sess)
            if self._throttled("graphs", 0.4 if self.speed is not None else 0.0, now):
                self.graphs.update(sess.sim)
            if self._throttled("log", 0.5, now):
                self.event_log.update(sess.sim)
            if self._throttled("left", 1.0, now):
                self.left.update_slow(sess)
            if self.mode == "challenge" and self._throttled("challenge", 0.4, now):
                self.challenge.update(sess)
            if self.mode == "battle" and sess.sim.finished and not sess.result_shown:
                self.show_battle_result()
        elif self.mode == "league":
            if self._throttled("league", 0.2, now):
                self.league.update()
        if self.mode not in SIM_MODES and self.status and now - self.status_t > 12.0:
            self._clear_status()                    # 에디터·리그 탭의 알림 줄도 시간이 지나면 지운다
        if self.league.running and self.mode != "league" and self._throttled("league", 0.5, now):
            self.league.update()
        self.settings.update()
        self.timing["panels"] = time.perf_counter() - t0

    def frame_once(self) -> None:
        """UI 한 프레임: 스크립트 → 배치 → 마우스 → 시뮬레이션 → 합성 → 패널 → 그리기."""
        now = time.perf_counter()
        dt = min(0.25, now - self._last_time)
        self._last_time = now
        while self._script and self._script[0][0] <= self.frame:
            _, fn = self._script.pop(0)
            try:
                fn(self)
            except Exception as e:
                self._error(f"스크립트 오류: {e}", tb=True)
        try:
            self._flush_pending_delete()
            self._layout()
            self._poll_mouse()
            self._advance(now, dt)
            if self.mode in SIM_MODES:
                self._update_view()
            else:
                self._park_texture()
            self._update_panels(now)
        except Exception as e:
            self._error(f"프레임 처리 오류: {e}", tb=True)
            if len(self.errors) > 50:
                raise
        t0 = time.perf_counter()
        dpg.render_dearpygui_frame()
        t1 = time.perf_counter()
        self.timing["render"] = t1 - t0
        self._render_cost = 0.8 * self._render_cost + 0.2 * (t1 - now - self.timing["step"])
        self.frame += 1
        self._measure(t1, t1 - now if self.speed is not None else max(dt, t1 - now))
        self._auto_scale(t1, t1 - now - self.timing["step"])

    def run(self, max_frames: int | None = None, script=None, screenshot: str | None = None,
            screenshot_frame: int | None = None) -> int:
        """UI 루프. max_frames 프레임 뒤 끝낸다(None 이면 창을 닫을 때까지).

        script: [(frame, callable(app)), ...] — 자동 검증용.
        screenshot: 경로를 주면 max_frames(또는 screenshot_frame) 프레임에서 저장하고 끝낸다.
        """
        self._script = sorted(list(script or []), key=lambda e: e[0])
        shot_at = None
        if screenshot:
            shot_at = screenshot_frame if screenshot_frame is not None else (max_frames or 60)
            if max_frames is None or max_frames < shot_at + 3:
                max_frames = shot_at + 3
        self._last_time = time.perf_counter()
        while dpg.is_dearpygui_running() and not self._exit_requested:
            if shot_at is not None and self.frame == shot_at:
                self.screenshot(screenshot)
            self.frame_once()
            if max_frames is not None and self.frame >= max_frames:
                break
        return 0

    def request_exit(self) -> None:
        self._exit_requested = True

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.league.stop()
            self.league.join(2.0)
        except Exception:
            pass
        for s in list(self.sessions.values()):
            s.close()
        try:
            dpg.destroy_context()
        except Exception:
            pass
