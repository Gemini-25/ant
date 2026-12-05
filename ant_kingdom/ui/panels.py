"""왼쪽 도구 패널(그리기 도구·오버레이·환경 이벤트·저장/되돌리기)과
오른쪽 선택 개미 패널·이벤트 로그 (명세 8·9장)."""
from __future__ import annotations

import numpy as np

import dearpygui.dearpygui as dpg

from ..config import CASTE_NAMES, GENE_LABELS, GENE_MAX, GENE_MIN, N_GENES
from ..render import ANT_MODE_LABELS, ANT_MODES

TOOL_KEYS = ("wall", "water", "mud", "erase", "food", "nest", "phero_erase", "anteater", "select")
KIND_PREFIX = {"queen": "◎ ", "battle": "◆ ", "rain": "≈ ", "anteater": "▲ ", "season": "◇ ",
               "food": "● ", "result": "★ ", "extinct": "× "}


class LeftPanel:
    def __init__(self, app):
        self.app = app
        self._snap_key = None

    # ------------------------------------------------------------------
    def build(self) -> None:
        app = self.app
        from .app import TOOLS
        self.tool_labels = [lab for _, lab in TOOLS]
        self.tool_by_label = {lab: key for key, lab in TOOLS}
        self.tool_btns: dict[str, int] = {}
        with dpg.collapsing_header(label="그리기 도구", default_open=True):
            # 2열 버튼 격자 (라디오 목록보다 세로 공간을 덜 쓴다). 고른 도구는 파란 버튼.
            with dpg.table(header_row=False, policy=dpg.mvTable_SizingStretchSame, pad_outerX=False):
                dpg.add_table_column()
                dpg.add_table_column()
                for r in range(0, len(TOOLS), 2):
                    with dpg.table_row():
                        for key, lab in TOOLS[r:r + 2]:
                            self.tool_btns[key] = dpg.add_button(label=lab, width=-1, user_data=key,
                                                                 callback=lambda s, a, u: self.set_tool(u))
            self._refresh_tool_buttons()
            self.sl_brush = dpg.add_slider_int(label="브러시 크기", min_value=1, max_value=30,
                                               default_value=app.brush, width=140, callback=self._brush_cb)
            self.sl_food = dpg.add_slider_float(label="먹이 양", min_value=1.0, max_value=50.0,
                                                default_value=app.food_amount, width=140, format="%.0f",
                                                callback=self._food_cb)
            self.nest_combo = dpg.add_combo(["군집 1"], label="둥지 군집", default_value="군집 1", width=140,
                                            callback=self._nest_cb)
            with dpg.group(horizontal=True):
                dpg.add_button(label="좌우 대칭", callback=lambda: app.mirror_map())
                dpg.add_button(label="전체 보기", callback=lambda: app.fit_view())
            with dpg.group(horizontal=True):
                dpg.add_button(label="맵만 저장", callback=lambda: app.open_save_map_dialog())
                dpg.add_button(label="맵 불러오기", callback=lambda: app.open_load_map_dialog())
            dpg.add_text("휠: 줌 · 우클릭 끌기: 화면 이동\n실행 중에도 그릴 수 있습니다", color=(150, 150, 150))

        ov = app.ov
        with dpg.collapsing_header(label="오버레이", default_open=True):
            self.cb_phero = dpg.add_checkbox(label="페로몬 (P)", default_value=ov.pheromone,
                                             callback=lambda s, a: self.set_overlay("pheromone", a))
            self.phero_col = dpg.add_combo(["모든 군집"], label="군집", default_value="모든 군집", width=150,
                                           callback=self._phero_col_cb)
            with dpg.group(horizontal=True):
                self.cb_pk = []
                for k, (lab, col) in enumerate((("먹이길", (90, 240, 110)), ("집", (110, 150, 255)),
                                                ("경보", (255, 110, 100)))):
                    cb = dpg.add_checkbox(label=lab, default_value=bool(ov.phero_kinds[k]),
                                          callback=self._phero_kind_cb, user_data=k)
                    self.cb_pk.append(cb)
            self.cb_terr = dpg.add_checkbox(label="영역 지도 (T)", default_value=ov.territory,
                                            callback=lambda s, a: self.set_overlay("territory", a))
            dpg.add_text("개미 표시")
            self.ant_mode = dpg.add_radio_button(list(ANT_MODE_LABELS), horizontal=True,
                                                 default_value=ANT_MODE_LABELS[ANT_MODES.index(ov.ant_mode)],
                                                 callback=self._ant_mode_cb)
            with dpg.group(horizontal=True):
                self.cb_gene = dpg.add_checkbox(label="유전자 색칠 (G)", default_value=ov.gene_color,
                                                callback=lambda s, a: self.set_overlay("gene_color", a))
                self.gene_combo = dpg.add_combo(list(GENE_LABELS), default_value=GENE_LABELS[ov.gene_index],
                                                width=90, callback=self._gene_cb)
            self.txt_gene_scale = dpg.add_text("", color=(150, 150, 150))
            self.cb_carry = dpg.add_checkbox(label="먹이 든 개미 강조", default_value=ov.highlight_carry,
                                             callback=lambda s, a: self.set_overlay("highlight_carry", a))
            self.cb_eggs = dpg.add_checkbox(label="알 표시", default_value=ov.show_eggs,
                                            callback=lambda s, a: self.set_overlay("show_eggs", a))
            scales = ["자동", "100%", "75%", "50%"]
            cur = app.render_scale_label()
            self.combo_scale = dpg.add_combo(scales, label="뷰 해상도", default_value=cur if cur in scales else "자동",
                                             width=90, callback=self._scale_cb)
            with dpg.tooltip(self.combo_scale):
                dpg.add_text("월드 뷰를 낮은 해상도로 그려 늘려 보입니다.\n"
                             "자동: 프레임이 30 fps 아래로 떨어지면 75%·50% 로 낮추고, 여유가 생기면 다시 올립니다.\n"
                             "GPU 없는 PC(소프트웨어 그래픽)에서 빨라집니다. 지금 배율은 아래 시간 막대에 보입니다.")
            self._update_gene_scale()

        p = app.event_prefs
        with dpg.collapsing_header(label="환경 이벤트", default_open=True):
            with dpg.group(horizontal=True):
                self.cb_rain = dpg.add_checkbox(label="비 자동", default_value=p["rain_enabled"],
                                                callback=self._event_cb, user_data="rain_enabled")
                dpg.add_button(label="지금 비", callback=self._rain_now)
            self.sl_rain = dpg.add_slider_int(label="평균 간격##rain", min_value=1000, max_value=100000,
                                              default_value=int(p["rain_interval"]), width=150,
                                              callback=self._event_cb, user_data="rain_interval")
            self.cb_season = dpg.add_checkbox(label="계절 순환", default_value=p["season_enabled"],
                                              callback=self._event_cb, user_data="season_enabled")
            with dpg.group(horizontal=True):
                self.cb_ante = dpg.add_checkbox(label="개미핥기 자동", default_value=p["anteater_enabled"],
                                                callback=self._event_cb, user_data="anteater_enabled")
                dpg.add_button(label="지금 소환", callback=self._anteater_now)
            self.sl_ante = dpg.add_slider_int(label="평균 간격##ante", min_value=1000, max_value=100000,
                                              default_value=int(p["anteater_interval"]), width=150,
                                              callback=self._event_cb, user_data="anteater_interval")

        with dpg.collapsing_header(label="저장 · 되돌리기", default_open=True):
            dpg.add_button(label="전체 상태 저장 (Ctrl+S)", width=-1, callback=lambda: app.open_save_state_dialog())
            dpg.add_button(label="전체 상태 불러오기 (Ctrl+O)", width=-1,
                           callback=lambda: app.open_load_state_dialog())
            dpg.add_button(label="스크린샷 PNG (F12)", width=-1, callback=lambda: app.screenshot())
            dpg.add_text("자동 스냅샷 (5,000 tick마다)")
            with dpg.group(horizontal=True):
                self.snap_combo = dpg.add_combo([], width=150, default_value="")
                dpg.add_button(label="되돌리기", callback=self._rewind_cb)
            dpg.add_button(label="설정 (모든 파라미터)...", width=-1, callback=lambda: app.settings.open())

    # ------------------------------------------------------------------
    def set_tool(self, key: str) -> None:
        if key not in self.tool_btns:
            return
        self.app.tool = key
        self._refresh_tool_buttons()

    def _refresh_tool_buttons(self) -> None:
        for k, b in self.tool_btns.items():
            dpg.bind_item_theme(b, self.app.theme_active if k == self.app.tool else 0)

    def _brush_cb(self, sender, app_data) -> None:
        self.app.brush = int(app_data)

    def _food_cb(self, sender, app_data) -> None:
        self.app.food_amount = float(app_data)

    def _nest_cb(self, sender, app_data) -> None:
        items = dpg.get_item_configuration(self.nest_combo)["items"]
        self.app.nest_colony = items.index(app_data) if app_data in items else 0

    def _phero_col_cb(self, sender, app_data) -> None:
        items = dpg.get_item_configuration(self.phero_col)["items"]
        i = items.index(app_data) if app_data in items else 0
        self.app.ov.phero_colony = i - 1

    def _phero_kind_cb(self, sender, app_data, user_data) -> None:
        k = list(self.app.ov.phero_kinds)
        k[int(user_data)] = bool(app_data)
        self.app.ov.phero_kinds = tuple(k)

    def _scale_cb(self, sender, app_data) -> None:
        if app_data == "자동":
            self.app.set_render_scale(None)
        else:
            try:
                self.app.set_render_scale(int(str(app_data).rstrip("%")) / 100)
            except ValueError:
                pass

    def _ant_mode_cb(self, sender, app_data) -> None:
        if app_data in ANT_MODE_LABELS:
            self.app.ov.ant_mode = ANT_MODES[ANT_MODE_LABELS.index(app_data)]

    def _gene_cb(self, sender, app_data) -> None:
        if app_data in GENE_LABELS:
            self.app.ov.gene_index = GENE_LABELS.index(app_data)
        self._update_gene_scale()

    def _update_gene_scale(self) -> None:
        g = self.app.ov.gene_index
        dpg.set_value(self.txt_gene_scale, f"  파랑 {GENE_MIN[g]:g} → 노랑 {GENE_MAX[g]:g} (흰 테두리: 먹이 운반)")

    def set_overlay(self, name: str, value) -> None:
        setattr(self.app.ov, name, bool(value))
        cb = {"pheromone": self.cb_phero, "territory": self.cb_terr, "gene_color": self.cb_gene,
              "highlight_carry": self.cb_carry, "show_eggs": self.cb_eggs}.get(name)
        if cb is not None and dpg.get_value(cb) != bool(value):
            dpg.set_value(cb, bool(value))

    def set_ant_mode(self, mode: str) -> None:
        if mode in ANT_MODES:
            self.app.ov.ant_mode = mode
            dpg.set_value(self.ant_mode, ANT_MODE_LABELS[ANT_MODES.index(mode)])

    def set_gene(self, index: int) -> None:
        self.app.ov.gene_index = int(index) % N_GENES
        dpg.set_value(self.gene_combo, GENE_LABELS[self.app.ov.gene_index])
        self._update_gene_scale()

    # -- 환경 이벤트 --------------------------------------------------------
    def _event_cb(self, sender, app_data, user_data) -> None:
        key = str(user_data)
        val = bool(app_data) if key.endswith("enabled") else int(app_data)
        self.app.event_prefs[key] = val
        sim = self.app.sim
        if sim is not None:
            setattr(sim.cfg, key, val)

    def _rain_now(self) -> None:
        sim = self.app.sim
        if sim is not None:
            sim.events.trigger_rain()
            self.app.notify("비가 내리기 시작합니다")

    def _anteater_now(self) -> None:
        sim = self.app.sim
        if sim is not None:
            p = sim.events.spawn_anteater()
            self.app.notify("개미핥기가 나타났습니다" if p >= 0 else "개미핥기는 최대 4마리까지입니다")

    # -- 되돌리기 -------------------------------------------------------------
    def _rewind_cb(self) -> None:
        app = self.app
        sess = app.session
        if sess is None or not sess.sim.snapshots:
            app.notify("아직 자동 스냅샷이 없습니다 (5,000 tick마다 저장)")
            return
        val = dpg.get_value(self.snap_combo)
        try:
            k = int(str(val).split(":")[0])
        except ValueError:
            k = len(sess.sim.snapshots) - 1
        self.rewind(k)

    def rewind(self, k: int) -> None:
        app = self.app
        sess = app.session
        if sess is None or not sess.sim.snapshots:
            return
        k = min(max(0, int(k)), len(sess.sim.snapshots) - 1)
        t = sess.sim.snapshots[k][0]
        sess.sim.rewind(k)
        sess.after_restore()                    # 선택 개미·과제 러너도 그 tick 으로
        if sess.mode == "battle":
            app.result_window.sync(sess.sim)    # 끝나기 전으로 되돌렸으면 결과 창을 닫는다
        app.graphs.reset()
        app.event_log.reset()
        app.ant_panel.reset()
        self._snap_key = None
        self.update_slow(sess)
        app.notify(f"tick {t:,} 시점으로 되돌렸습니다")

    # ------------------------------------------------------------------
    def sync_from_sim(self) -> None:
        """새 시뮬레이션·모드 전환 뒤: 군집 목록과 환경 이벤트 체크박스를 맞춘다."""
        app = self.app
        sim = app.sim
        if sim is None:
            return
        names = [f"군집 {i + 1}: {c.name}" for i, c in enumerate(sim.colonies)]
        dpg.configure_item(self.nest_combo, items=names)
        app.nest_colony = min(app.nest_colony, len(names) - 1)
        dpg.set_value(self.nest_combo, names[app.nest_colony])
        pitems = ["모든 군집"] + names
        dpg.configure_item(self.phero_col, items=pitems)
        if app.ov.phero_colony >= len(names):
            app.ov.phero_colony = -1
        dpg.set_value(self.phero_col, pitems[app.ov.phero_colony + 1])
        cfg = sim.cfg
        dpg.set_value(self.cb_rain, bool(cfg.rain_enabled))
        dpg.set_value(self.cb_season, bool(cfg.season_enabled))
        dpg.set_value(self.cb_ante, bool(cfg.anteater_enabled))
        dpg.set_value(self.sl_rain, int(cfg.rain_interval))
        dpg.set_value(self.sl_ante, int(cfg.anteater_interval))
        self._snap_key = None

    def on_mode_change(self) -> None:
        self.sync_from_sim()
        sim = self.app.sim
        if sim is not None and len(sim.colonies) >= 2 and not self.app.ov.territory:
            pass

    def update_slow(self, sess) -> None:
        sim = sess.sim
        key = (id(sim), len(sim.snapshots), sim.snapshots[-1][0] if sim.snapshots else -1)
        if key != self._snap_key:
            self._snap_key = key
            items = [f"{i}: tick {t:,}" for i, (t, _) in enumerate(sim.snapshots)]
            dpg.configure_item(self.snap_combo, items=items)
            dpg.set_value(self.snap_combo, items[-1] if items else "")


# ======================================================================
class AntPanel:
    """선택 개미: 유전자 8개 막대(군집 평균과 비교), 계급·상태·에너지·체력·나이·기여도, 따라가기."""

    def __init__(self, app):
        self.app = app
        self._key = None

    def build(self) -> None:
        with dpg.collapsing_header(label="선택 개미", default_open=True):
            self.txt_head = dpg.add_text("개미 선택 도구로 개미를 클릭하세요")
            self.txt_stats = dpg.add_text("", color=(200, 200, 200))
            self.txt_dead = dpg.add_text("", color=(255, 110, 100))
            with dpg.group(horizontal=True):
                self.cb_follow = dpg.add_checkbox(label="따라가기 (F)", callback=self._follow_cb)
                dpg.add_button(label="선택 해제", callback=self._clear_cb)
                dpg.add_button(label="개미 선택 도구", callback=lambda: self.app.left.set_tool("select"))
            with dpg.plot(height=196, width=-1, no_menus=True, no_box_select=True, no_mouse_pos=True) as self.plot:
                dpg.add_plot_legend(location=dpg.mvPlot_Location_North, horizontal=True, outside=True)
                self.xa = dpg.add_plot_axis(dpg.mvXAxis, no_gridlines=True, tick_format="%.1f")
                with dpg.plot_axis(dpg.mvYAxis, no_gridlines=True) as self.ya:
                    pos = list(range(N_GENES))
                    self.bar_mean = dpg.add_bar_series([0.0] * N_GENES, [p - 0.18 for p in pos], horizontal=True,
                                                       weight=0.34, label="군집 평균")
                    self.bar_ant = dpg.add_bar_series([0.0] * N_GENES, [p + 0.18 for p in pos], horizontal=True,
                                                      weight=0.34, label="이 개미")
                dpg.set_axis_limits(self.xa, 0.0, 1.0)
                dpg.set_axis_limits(self.ya, -0.6, N_GENES - 0.4)
                # 위에서부터 유전자 순서대로 보이게 y 를 뒤집어 표시
                dpg.set_axis_ticks(self.ya, tuple((GENE_LABELS[g], float(N_GENES - 1 - g)) for g in range(N_GENES)))
            dpg.bind_item_theme(self.bar_ant, self.app.series_theme((250, 200, 80)))
            dpg.bind_item_theme(self.bar_mean, self.app.series_theme((120, 140, 170)))
            self.txt_genes = dpg.add_text("", color=(170, 170, 170), wrap=370)

    def _follow_cb(self, sender, app_data) -> None:
        sess = self.app.session
        if sess is None:
            return
        if app_data and (sess.sel_slot < 0 or sess.sel_dead is not None):
            dpg.set_value(self.cb_follow, False)
            self.app.notify("따라갈 개미를 먼저 선택하세요")
            return
        sess.follow = bool(app_data)

    def sync_follow(self) -> None:
        sess = self.app.session
        dpg.set_value(self.cb_follow, bool(sess.follow) if sess else False)

    def _clear_cb(self) -> None:
        sess = self.app.session
        if sess is not None:
            sess.select(-1)
        self.reset()

    def reset(self) -> None:
        self._key = None
        sess = self.app.session
        if sess is not None:
            self.update(sess)

    def update(self, sess) -> None:
        dpg.set_value(self.cb_follow, bool(sess.follow))
        sim = sess.sim
        s = sess.sel_slot
        if s < 0:
            if self._key != "none":
                self._key = "none"
                dpg.set_value(self.txt_head, "개미 선택 도구로 개미를 클릭하세요")
                dpg.set_value(self.txt_stats, "")
                dpg.set_value(self.txt_dead, "")
                dpg.set_value(self.txt_genes, "")
                dpg.set_value(self.bar_ant, [[0.0] * N_GENES, [p + 0.18 for p in range(N_GENES)]])
                dpg.set_value(self.bar_mean, [[0.0] * N_GENES, [p - 0.18 for p in range(N_GENES)]])
                dpg.configure_item(self.plot, show=False)       # 고른 개미가 없으면 빈 그래프를 숨긴다
            return
        if self._key != "sel":
            dpg.configure_item(self.plot, show=True)
        self._key = "sel"
        if sess.sel_dead is None:
            info = sim.ant_info(s)
            sess.sel_last = info
        else:
            info = sess.sel_last or sim.ant_info(s)
        if not info:
            return
        col = sim.colonies[info["colony"]] if 0 <= info["colony"] < len(sim.colonies) else sim.colonies[0]
        raider = " · 습격대" if info.get("raider") else ""
        dpg.set_value(self.txt_head, f"개미 #{info['uid']} · {col.name} · {CASTE_NAMES[info['caste']]}{raider}")
        carry = f" · 먹이 {info['carrying']:.1f} 운반 중" if info.get("carrying", 0) > 0 else ""
        dpg.set_value(self.txt_stats,
                      f"상태 {info['state_name']}{carry}\n"
                      f"에너지 {info['energy']:.1f} / {sim.cfg.energy_max:.0f}   "
                      f"체력 {info['hp']:.1f} / {info['max_hp']:.1f}\n"
                      f"나이 {info['age']:,} / {info['lifespan']:,} tick   기여도 {info['contribution']:.2f}\n"
                      f"tick당 소모 {info.get('cost', 0.0):.4f}")
        if sess.sel_dead is not None:
            d = sess.sel_dead
            dpg.set_value(self.txt_dead, f"사망 — 사인: {d['cause']} (tick {d['tick']:,})")
        else:
            dpg.set_value(self.txt_dead, "")
        genes = np.asarray(info["genes"], dtype=np.float64)
        mean, _std = sim.colony_gene_stats(info["colony"], info["caste"])
        lo = np.asarray(GENE_MIN, dtype=np.float64)
        hi = np.asarray(GENE_MAX, dtype=np.float64)
        gn = np.clip((genes - lo) / (hi - lo), 0, 1)
        mn = np.clip((np.asarray(mean) - lo) / (hi - lo), 0, 1)
        ys = [float(N_GENES - 1 - g) for g in range(N_GENES)]
        dpg.set_value(self.bar_ant, [gn.tolist(), [y + 0.18 for y in ys]])
        dpg.set_value(self.bar_mean, [mn.tolist(), [y - 0.18 for y in ys]])
        parts = [f"{GENE_LABELS[g]} {genes[g]:.2f}({mean[g]:.2f})" for g in range(N_GENES)]
        dpg.set_value(self.txt_genes, "값(군집 평균): " + ", ".join(parts[:4]) + "\n" + ", ".join(parts[4:]))


# ======================================================================
class EventLogPanel:
    """이벤트 로그: 사건을 시각과 함께 쌓고, 클릭하면 그 위치로 카메라를 옮긴다."""

    SHOW = 80

    def __init__(self, app):
        self.app = app
        self._key = None

    def build(self) -> None:
        with dpg.collapsing_header(label="이벤트 로그", default_open=True):
            dpg.add_text("항목을 클릭하면 그 위치로 이동합니다", color=(150, 150, 150))
            self.box = dpg.add_child_window(height=170, width=-1)

    def reset(self) -> None:
        self._key = None

    def _click(self, sender, app_data, user_data) -> None:
        dpg.set_value(sender, False)
        x, y = user_data
        if x is not None and y is not None:
            self.app.center_view(float(x), float(y))

    def update(self, sim) -> None:
        ents = sim.log.entries
        last = ents[-1] if ents else None
        key = (id(sim), len(ents), (last["tick"], last["text"]) if last else None)
        if key == self._key:
            return
        self._key = key
        dpg.delete_item(self.box, children_only=True)
        if not ents:
            dpg.add_text("(아직 사건이 없습니다)", parent=self.box, color=(140, 140, 140))
            return
        for e in reversed(ents[-self.SHOW:]):
            pre = KIND_PREFIX.get(e.get("kind", ""), "· ")
            lab = f"[{e['tick']:,}] {pre}{e['text']}"
            dpg.add_selectable(label=lab, parent=self.box, callback=self._click, user_data=(e.get("x"), e.get("y")))
