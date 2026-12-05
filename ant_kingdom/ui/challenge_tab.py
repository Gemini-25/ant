"""도전 과제 탭 (명세 10장): 과제 종류·맵·진화 선택 → 시작, 진행 상태, 이론 최단 왕복,
평균 왕복 그래프, 이중 다리면 짧은 다리 비율 그래프, 결과 기록, 맵별 최고 기록 목록."""
from __future__ import annotations

import math

import dearpygui.dearpygui as dpg

from ..config import GENE_LABELS
from ..sim import Simulation
from . import common

try:
    from .. import challenges as ch_mod
except Exception:  # pragma: no cover
    ch_mod = None

FALLBACK_TYPES = ("path", "double_bridge", "double_bridge_late", "maze", "detour")
FALLBACK_LABELS = {"path": "경로 형성", "double_bridge": "이중 다리", "double_bridge_late": "이중 다리 (늦게 열림)",
                   "maze": "미로 타임어택", "detour": "우회"}
DEFAULT_MAP = {"path": "open_field", "double_bridge": "double_bridge", "double_bridge_late": "double_bridge_late",
               "maze": "maze_easy", "detour": "open_field"}
PHASE_LABELS = {"forming": "경로 형성 중", "stable": "경로 안정", "gate_open": "짧은 다리 열림",
                "blocked": "우회 중", "done": "끝"}


def _runner_cls():
    return getattr(ch_mod, "ChallengeRunner", None) if ch_mod is not None else None


def _types():
    t = getattr(ch_mod, "CHALLENGE_TYPES", None) if ch_mod is not None else None
    labels = getattr(ch_mod, "CHALLENGE_LABELS", None) if ch_mod is not None else None
    if not t or not labels:
        return FALLBACK_TYPES, FALLBACK_LABELS
    return tuple(t), dict(labels)


def sim_tick(sess) -> float:
    return float(sess.sim.tick) if sess is not None and sess.sim is not None else 0.0


def _fmt(v) -> str:
    if v is None:
        return "-"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if not math.isfinite(f):
        return "∞"
    return f"{int(round(f)):,}"


class ChallengeTab:
    def __init__(self, app):
        self.app = app
        self.types, self.labels = _types()
        self.ctype = "path"
        self._key = None
        self._rec_key = None

    # ------------------------------------------------------------------
    def build_tab(self) -> None:
        app = self.app
        from .app import CURRENT_MAP_ID
        items, self.map_ids = app._map_combo_items(("challenge", "ecosystem", "battle"),
                                                   extra_last=(("현재 그린 맵", CURRENT_MAP_ID),))
        self.map_items = items
        init_type = "path"
        if app.init_mode == "challenge" and app.init_map:
            for e in common.map_choices():
                if e["id"] == app.init_map and e.get("challenge"):
                    init_type = e["challenge"]
        self.ctype = init_type
        init_map = app.init_map if (app.init_mode == "challenge" and app.init_map) else DEFAULT_MAP.get(init_type)
        default_map = app._label_for(self.map_ids, init_map, items[0] if items else "")
        if app.init_mode == "challenge" and app.init_map and app._label_for(self.map_ids, app.init_map, "") == "":
            default_map = app._register_custom_map(self.map_ids, items, app.init_map) or default_map
        with dpg.group(horizontal=True):
            dpg.add_text("과제")
            self.type_combo = dpg.add_combo([self.labels[t] for t in self.types], default_value=self.labels[self.ctype],
                                            width=170, callback=self._type_cb)
            dpg.add_text("맵")
            self.map_combo = dpg.add_combo(items, default_value=default_map, width=170)
            dpg.add_text("시드")
            self.seed = app.track_input(dpg.add_input_int(default_value=app.init_seed, width=90))
            dpg.add_text("초기 개미")
            self.ants = app.track_input(dpg.add_input_int(default_value=app.init_ants if app.init_mode == "challenge"
                                                          else 300, width=90, min_value=10, max_value=5000,
                                                          min_clamped=True, max_clamped=True))
            self.evo = dpg.add_checkbox(label="진화 켜기", default_value=False)
            self.btn_start = dpg.add_button(label="시작", width=70, callback=lambda: app.start_mode("challenge"))
            dpg.bind_item_theme(self.btn_start, app.theme_go)
            self.txt_ready = dpg.add_text("", color=(255, 160, 100))
        self._check_ready()

    def _check_ready(self) -> bool:
        ok = _runner_cls() is not None
        dpg.set_value(self.txt_ready, "" if ok else "과제 러너 준비 중 (challenges.ChallengeRunner 없음)")
        return ok

    def _type_cb(self, sender, app_data) -> None:
        for t in self.types:
            if self.labels[t] == app_data:
                self.ctype = t
        mid = DEFAULT_MAP.get(self.ctype)
        for e in common.map_choices():
            if e.get("challenge") == self.ctype:
                mid = e["id"]
                break
        if self.ctype == "path":
            mid = "open_field"
        lab = self.app._label_for(self.map_ids, mid, "")
        if lab:
            dpg.set_value(self.map_combo, lab)

    def build_panel(self) -> None:
        with dpg.group(show=False) as self.panel:
            with dpg.collapsing_header(label="도전 과제", default_open=True):
                self.txt_title = dpg.add_text("", color=(255, 230, 140))
                self.txt_status = dpg.add_text("", wrap=RIGHT_WRAP)
                self.txt_detail = dpg.add_text("", color=(190, 190, 190), wrap=RIGHT_WRAP)
                dpg.add_text("평균 왕복 tick (최근 100번 운반)")
                with dpg.plot(height=140, width=-1, no_menus=True, no_box_select=True):
                    dpg.add_plot_legend(location=dpg.mvPlot_Location_North, horizontal=True, outside=True)
                    self.trip_x = dpg.add_plot_axis(dpg.mvXAxis, tick_format="%.0f")
                    self.trip_y = dpg.add_plot_axis(dpg.mvYAxis, tick_format="%.0f")
                    self.trip_line = dpg.add_line_series([], [], label="평균 왕복", parent=self.trip_y)
                    self.trip_thr = dpg.add_inf_line_series([], horizontal=True, label="안정 기준 1.3×",
                                                            parent=self.trip_y)
                    self.trip_best = dpg.add_inf_line_series([], horizontal=True, label="이론 최단",
                                                             parent=self.trip_y)
                dpg.bind_item_theme(self.trip_line, self.app.series_theme((120, 200, 255), 2.0))
                dpg.bind_item_theme(self.trip_thr, self.app.series_theme((255, 200, 80), 1.5))
                dpg.bind_item_theme(self.trip_best, self.app.series_theme((120, 230, 120), 1.5))
                with dpg.group() as self.bridge_group:
                    dpg.add_text("짧은 다리 통과 비율 (1,000 tick 이동평균)")
                    with dpg.plot(height=130, width=-1, no_menus=True, no_box_select=True):
                        dpg.add_plot_legend(location=dpg.mvPlot_Location_North, horizontal=True, outside=True)
                        self.br_x = dpg.add_plot_axis(dpg.mvXAxis, tick_format="%.0f")
                        self.br_y = dpg.add_plot_axis(dpg.mvYAxis, tick_format="%.1f")
                        self.br_line = dpg.add_line_series([], [], label="짧은 다리", parent=self.br_y)
                        self.br_goal = dpg.add_inf_line_series([0.8], horizontal=True, label="목표 80%",
                                                               parent=self.br_y)
                        dpg.set_axis_limits(self.br_y, 0.0, 1.02)
                    dpg.bind_item_theme(self.br_line, self.app.series_theme((120, 230, 160), 2.0))
                    dpg.bind_item_theme(self.br_goal, self.app.series_theme((255, 200, 80), 1.5))
                dpg.add_text("과제 사건")
                self.txt_events = dpg.add_text("", color=(190, 190, 190), wrap=RIGHT_WRAP)
            with dpg.collapsing_header(label="맵별 최고 기록", default_open=True):
                dpg.add_button(label="기록 새로고침", callback=lambda: self.refresh_records(force=True))
                self.rec_box = dpg.add_group()

    def set_panel_visible(self, on: bool) -> None:
        dpg.configure_item(self.panel, show=bool(on))
        if on:
            self.refresh_records(force=True)

    def reset(self) -> None:
        self._key = None

    # ------------------------------------------------------------------
    def start(self):
        from .app import Session
        app = self.app
        Runner = _runner_cls()
        if Runner is None:
            self._check_ready()
            raise RuntimeError("도전 과제 러너가 아직 준비되지 않았습니다")
        cfg = app.base_cfg.copy()
        cfg.initial_ants = int(min(5000, max(10, dpg.get_value(self.ants))))
        cfg.evolution = bool(dpg.get_value(self.evo))
        md, mid, lab = app._resolve_map_choice(self.map_ids, dpg.get_value(self.map_combo), "challenge")
        seed = int(dpg.get_value(self.seed))
        sim = Simulation(cfg, md, mode="challenge", seed=seed)
        app._apply_event_prefs(sim)
        runner = Runner(sim, self.ctype)
        runner.map_id = mid
        sess = Session("challenge", sim, mid, f"{self.labels.get(self.ctype, self.ctype)} · {lab}")
        sess.runner = runner
        return sess

    def update(self, sess) -> None:
        r = sess.runner
        if r is None:
            dpg.set_value(self.txt_title, "과제 러너 없음")
            dpg.set_value(self.txt_status, "도전 과제 탭에서 과제를 고르고 '시작'을 누르세요.")
            return
        st = r.status_text
        if callable(st):
            st = st()
        phase = getattr(r, "phase", "")
        name = self.labels.get(r.ctype, r.ctype)
        ml = str(sess.map_label)
        head = ml if ml.startswith(name) else f"{name} · {ml}"       # 맵 이름에 과제 이름이 들어 있으면 한 번만
        dpg.set_value(self.txt_title, f"{head} · {'진화 켬' if sess.sim.cfg.evolution else '진화 끔'}")
        dpg.set_value(self.txt_status, f"[{PHASE_LABELS.get(phase, phase)}] {st}")
        best = getattr(r, "best_round_trip", None)
        thr = getattr(r, "threshold", None)
        if callable(thr):
            thr = thr()
        succ = getattr(r, "success", None)
        res = "-" if succ is None else ("성공" if succ else "실패")
        dpg.set_value(self.txt_detail,
                      f"이론 최단 왕복 {_fmt(best)} tick · 안정 기준 {_fmt(thr)} tick\n"
                      f"첫 경로 안정 {_fmt(getattr(r, 'stable_tick', None))} tick · "
                      f"과제 기록 {_fmt(getattr(r, 'record', None))} tick · 결과 {res}")
        t, v = r.trip_series()
        x, y = common.decimate(t, v)
        dpg.set_value(self.trip_line, [x, y])
        common.fit_axis(dpg, self.trip_x, x, [sim_tick(sess)], min_span=500.0, floor=0.0, pad=0.0)
        ref = [float(v) for v in (best, thr) if v is not None and math.isfinite(float(v))]
        common.fit_axis(dpg, self.trip_y, y, ref, min_span=50.0, floor=0.0)
        if best is not None and math.isfinite(float(best)):
            dpg.set_value(self.trip_best, [[float(best)]])
        if thr is not None and math.isfinite(float(thr)):
            dpg.set_value(self.trip_thr, [[float(thr)]])
        bridge = r.ctype in ("double_bridge", "double_bridge_late")
        dpg.configure_item(self.bridge_group, show=bridge)
        if bridge:
            bt, bv = r.bridge_series()
            x, y = common.decimate(bt, bv)
            dpg.set_value(self.br_line, [x, y])
            common.fit_axis(dpg, self.br_x, x, [sim_tick(sess)], min_span=500.0, floor=0.0, pad=0.0)
        evs = list(getattr(r, "events", []))[-8:]
        dpg.set_value(self.txt_events, "\n".join(f"[{int(t):,}] {s}" for t, s in evs) or "-")
        if phase == "done" and not sess.record_done:
            sess.record_done = True
            if succ and getattr(r, "record_invalid", False):
                # 되돌리기·불러오기로 과제 도중부터 다시 잰 측정: 결과는 보여 주되 최고 기록 표에는 넣지 않는다
                sess.record_best = False
                self.app.notify(f"과제 성공 (기록 {_fmt(r.record)} tick) — 되돌리기/불러오기 뒤 이어 잰 측정이라 "
                                "기록은 저장하지 않습니다")
            elif succ:
                try:
                    best_rec = r.save_record() if hasattr(r, "save_record") else ch_mod.save_record(
                        sess.map_id, r.ctype, r.record, r.gene_mean(), bool(sess.sim.cfg.evolution))
                except Exception as e:
                    self.app._error(f"기록 저장 실패: {e}")
                    best_rec = False
                sess.record_best = bool(best_rec)
                self.app.notify(f"과제 성공! 기록 {_fmt(r.record)} tick" + (" — 최고 기록!" if best_rec else ""))
            else:
                self.app.notify(f"과제 실패: {st}")
            self.refresh_records(force=True)

    # ------------------------------------------------------------------
    def refresh_records(self, force: bool = False) -> None:
        if ch_mod is None or not hasattr(ch_mod, "load_records"):
            return
        try:
            recs = ch_mod.load_records()
        except Exception as e:
            recs = {}
            self.app._error(f"기록을 읽지 못했습니다: {e}")
        key = repr(recs)
        if key == self._rec_key and not force:
            return
        self._rec_key = key
        dpg.delete_item(self.rec_box, children_only=True)
        if not recs:
            dpg.add_text("(아직 기록이 없습니다)", parent=self.rec_box, color=(150, 150, 150))
            return
        names = {e["id"]: e["label"] for e in common.map_choices()}
        for mid in sorted(recs):
            by = recs[mid]
            if not isinstance(by, dict):
                continue
            for ct, ent in sorted(by.items()):
                if not isinstance(ent, dict):
                    continue
                evo = "진화 켬" if ent.get("evolution") else "진화 끔"
                head = f"{_map_name(names, mid)} · {self.labels.get(ct, ct)}: {_fmt(ent.get('record'))} tick ({evo})"
                dpg.add_text(head, parent=self.rec_box, color=(230, 230, 160), wrap=RIGHT_WRAP)
                gm = ent.get("gene_mean") or []
                if gm:
                    s = ", ".join(f"{GENE_LABELS[i]} {float(v):.2f}" for i, v in enumerate(gm[:len(GENE_LABELS)]))
                    dpg.add_text("  유전자 평균: " + s, parent=self.rec_box, color=(180, 180, 180), wrap=RIGHT_WRAP)
                modes = ent.get("modes") or {}
                if isinstance(modes, dict) and len(modes) > 1:
                    s = " · ".join(f"{'진화 켬' if k == 'evo' else '진화 끔'} {_fmt(m.get('record'))}"
                                   for k, m in sorted(modes.items()) if isinstance(m, dict))
                    dpg.add_text("  모드별: " + s, parent=self.rec_box, color=(160, 160, 160))


RIGHT_WRAP = 380


def _map_name(names: dict, mid: str) -> str:
    """기록 키 → 화면 이름. 프리셋은 맵 이름, 사용자 맵 키(app.map_record_id)는 종류 + 내용 해시."""
    mid = str(mid)
    if mid in names:
        return names[mid]
    base, _, h = mid.partition("#")
    tag = f" (#{h})" if h else ""
    if base.startswith("file:"):
        return f"파일 {base[5:]}{tag}"
    if base == "custom":
        return f"그린 맵{tag}"
    if base == "blank":
        return f"빈 맵{tag}"
    return mid
