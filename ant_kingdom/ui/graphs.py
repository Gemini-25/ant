"""오른쪽 실시간 그래프 (ImPlot): 개체 수, 먹이 수입률·저장고, 유전자 평균 ± 표준편차, 유전자 히스토그램.

기록은 `sim.stats` 가 100 tick마다 하고 축소도 한다. 여기서는 초당 2~3회만 읽어 그린다
(소프트웨어 렌더러에서 선 그리기가 비싸서 점도 솎아 낸다). x 축은 시뮬 시간(tick)이고
비·개미핥기·계절 전환을 세로 표시선으로 그린다(`sim.stats.markers`).
"""
from __future__ import annotations

import numpy as np

import dearpygui.dearpygui as dpg

from ..config import CASTE_KEYS, CASTE_NAMES, GENE_LABELS, GENE_MAX, GENE_MIN, GENE_NAMES
from . import common
from .common import CASTE_COLORS, MARKER_COLORS, MARKER_LABELS

MAX_COLONIES = 4
CASTE_CHOICES = ("전체",) + CASTE_NAMES
HIST_BINS = 24


class GraphPanel:
    def __init__(self, app):
        self.app = app
        self.gene = 2               # 탐험
        self.caste = 0              # 0 = 전체, 1.. = 계급+1
        self.colony = 0             # 개체 수·먹이·히스토그램(생태계)용 군집
        self._key = None
        self._mk_named: dict = {}   # 표시선 시리즈 → 범례에 이름이 보이는가

    # ------------------------------------------------------------------
    def _markers(self, yaxis) -> dict:
        # 범례 이름은 그 사건이 한 번이라도 있을 때만 보인다 ("##" 로 시작하면 ImPlot 이 범례에서 숨김)
        out = {}
        for kind in ("rain", "anteater", "season"):
            s = dpg.add_inf_line_series([], label="##" + MARKER_LABELS[kind], parent=yaxis)
            dpg.bind_item_theme(s, self.app.series_theme(MARKER_COLORS[kind], 1.0))
            out[kind] = s
            self._mk_named[s] = False
        return out

    def _plot(self, height: int):
        p = dpg.add_plot(height=height, width=-1, no_menus=True, no_box_select=True, no_mouse_pos=True)
        # 범례는 그림 바깥 위쪽에 가로로: 선을 가리지 않는다
        dpg.add_plot_legend(parent=p, location=dpg.mvPlot_Location_North, horizontal=True, outside=True)
        x = dpg.add_plot_axis(dpg.mvXAxis, parent=p, tick_format="%.0f")
        return p, x

    def build(self) -> None:
        app = self.app
        with dpg.group(horizontal=True) as self.row_colony:
            dpg.add_text("그래프 군집")
            self.combo_colony = dpg.add_combo(["군집 1"], default_value="군집 1", width=200,
                                              callback=self._colony_cb)
        with dpg.collapsing_header(label="개체 수 (계급별)", default_open=True) as self.h_pop:
            p, self.pop_x = self._plot(150)
            self.pop_y = dpg.add_plot_axis(dpg.mvYAxis, parent=p, tick_format="%.0f")
            self.pop_lines = []
            for k in range(3):
                s = dpg.add_line_series([], [], label=CASTE_NAMES[k], parent=self.pop_y)
                dpg.bind_item_theme(s, app.series_theme(CASTE_COLORS[k]))
                self.pop_lines.append(s)
            self.pop_mk = self._markers(self.pop_y)
        with dpg.collapsing_header(label="먹이 수입률 · 저장고", default_open=True) as self.h_food:
            p, self.food_x = self._plot(140)
            self.food_y = dpg.add_plot_axis(dpg.mvYAxis, parent=p, label="수입/100tick", tick_format="%.0f")
            self.food_y2 = dpg.add_plot_axis(dpg.mvYAxis2, parent=p, label="저장고", opposite=True,
                                             tick_format="%.0f")
            self.income_line = dpg.add_line_series([], [], label="수입률", parent=self.food_y)
            dpg.bind_item_theme(self.income_line, app.series_theme((120, 220, 120)))
            self.storage_line = dpg.add_line_series([], [], label="저장고", parent=self.food_y2)
            dpg.bind_item_theme(self.storage_line, app.series_theme((240, 180, 80)))
            self.food_mk = self._markers(self.food_y)
        with dpg.collapsing_header(label="유전자 평균 ± 표준편차", default_open=True) as self.h_gene:
            with dpg.group(horizontal=True):
                self.combo_gene = dpg.add_combo(list(GENE_LABELS), default_value=GENE_LABELS[self.gene], width=110,
                                                callback=self._gene_cb)
                self.combo_caste = dpg.add_combo(list(CASTE_CHOICES), default_value=CASTE_CHOICES[self.caste],
                                                 width=90, callback=self._caste_cb)
            p, self.gene_x = self._plot(150)
            self.gene_y = dpg.add_plot_axis(dpg.mvYAxis, parent=p, tick_format="%.3g")
            self.gene_shades = []
            self.gene_lines = []
            for c in range(MAX_COLONIES):
                sh = dpg.add_shade_series([], [], y2=[], parent=self.gene_y, label=f"##sd{c}")
                ln = dpg.add_line_series([], [], parent=self.gene_y, label=f"군집 {c + 1}")
                self.gene_shades.append(sh)
                self.gene_lines.append(ln)
            self.gene_mk = self._markers(self.gene_y)
        with dpg.collapsing_header(label="현재 유전자 히스토그램", default_open=True) as self.h_hist:
            p, self.hist_x = self._plot(130)
            dpg.configure_item(self.hist_x, tick_format="%.2f")
            self.hist_y = dpg.add_plot_axis(dpg.mvYAxis, parent=p, tick_format="%.0f")
            self.hist_bars = []
            for c in range(MAX_COLONIES):
                b = dpg.add_bar_series([], [], parent=self.hist_y, label=f"군집 {c + 1}", weight=0.1)
                self.hist_bars.append(b)

    # ------------------------------------------------------------------
    def _colony_cb(self, sender, app_data) -> None:
        items = dpg.get_item_configuration(self.combo_colony)["items"]
        self.colony = items.index(app_data) if app_data in items else 0
        self.reset()
        sim = self.app.sim
        if sim is not None:
            self.update(sim)

    def _gene_cb(self, sender, app_data) -> None:
        if app_data in GENE_LABELS:
            self.gene = GENE_LABELS.index(app_data)
        self.reset()
        sim = self.app.sim
        if sim is not None:
            self.update(sim)

    def _caste_cb(self, sender, app_data) -> None:
        if app_data in CASTE_CHOICES:
            self.caste = CASTE_CHOICES.index(app_data)
        self.reset()
        sim = self.app.sim
        if sim is not None:
            self.update(sim)

    def set_gene(self, gene: int, caste: int = 0) -> None:
        self.gene = int(gene)
        self.caste = int(caste)
        dpg.set_value(self.combo_gene, GENE_LABELS[self.gene])
        dpg.set_value(self.combo_caste, CASTE_CHOICES[self.caste])
        self.reset()

    def reset(self) -> None:
        self._key = None

    def on_mode_change(self) -> None:
        sim = self.app.sim
        if sim is None:
            return
        C = len(sim.colonies)
        names = [f"군집 {i + 1}: {c.name}" for i, c in enumerate(sim.colonies)]
        dpg.configure_item(self.combo_colony, items=names)
        self.colony = min(self.colony, C - 1)
        dpg.set_value(self.combo_colony, names[self.colony])
        dpg.configure_item(self.row_colony, show=C > 1)
        for c in range(MAX_COLONIES):
            on = c < C
            dpg.configure_item(self.gene_shades[c], show=on)
            dpg.configure_item(self.gene_lines[c], show=on)
            dpg.configure_item(self.hist_bars[c], show=on)
            if on:
                col = tuple(int(v) for v in sim.colonies[c].color)
                if C == 1:
                    col = (120, 200, 255)
                dpg.bind_item_theme(self.gene_shades[c], self.app.series_theme(col, 1.6, 55))
                dpg.bind_item_theme(self.gene_lines[c], self.app.series_theme(col, 2.0))
                dpg.bind_item_theme(self.hist_bars[c], self.app.series_theme(col, 1.0, 150 if C == 1 else 110))
                dpg.configure_item(self.gene_lines[c], label=sim.colonies[c].name if C > 1 else "평균")
                dpg.configure_item(self.hist_bars[c], label=sim.colonies[c].name if C > 1 else "개체 수")
        self.reset()
        self.update(sim)

    # ------------------------------------------------------------------
    def _set_markers(self, sim, mk: dict) -> None:
        groups = {"rain": [], "anteater": [], "season": []}
        for t, kind in sim.stats.markers:
            if kind in groups:
                groups[kind].append(float(t))
        for kind, s in mk.items():
            dpg.set_value(s, [groups[kind]])
            named = bool(groups[kind])
            if self._mk_named.get(s) != named:
                self._mk_named[s] = named
                dpg.configure_item(s, label=("" if named else "##") + MARKER_LABELS[kind])

    def update(self, sim) -> None:
        st = sim.stats
        # 접힌 묶음은 그리지 않으므로 펼침 상태도 키에 넣는다 (펼친 순간 낡은 선이 남지 않게)
        opened = tuple(bool(dpg.get_value(h)) for h in (self.h_pop, self.h_food, self.h_gene))
        key = (id(sim), st.n, st.stride, len(st.markers), self.gene, self.caste, self.colony, opened)
        hist_due = True
        if key == self._key:
            # 기록이 늘지 않았으면 히스토그램만 (현재 분포는 매번 바뀐다)
            hist_due = True
            series_due = False
        else:
            series_due = True
        self._key = key
        C = len(sim.colonies)
        col = min(self.colony, C - 1)
        if series_due:
            if dpg.get_value(self.h_pop):
                ys = []
                for k, name in enumerate(("pop_worker", "pop_soldier", "pop_scout")):
                    t, v = st.series(name, col)
                    x, y = common.decimate(t, v)
                    dpg.set_value(self.pop_lines[k], [x, y])
                    ys.append(y)
                common.fit_axis(dpg, self.pop_x, x, [0.0, float(sim.tick)], min_span=200.0, floor=0.0, pad=0.0)
                common.fit_axis(dpg, self.pop_y, *ys, min_span=10.0, floor=0.0)
                self._set_markers(sim, self.pop_mk)
            if dpg.get_value(self.h_food):
                t, inc = st.series("income_rate", col)
                _, sto = st.series("storage", col)
                x, a, b = common.decimate(t, inc, sto)
                dpg.set_value(self.income_line, [x, a])
                dpg.set_value(self.storage_line, [x, b])
                common.fit_axis(dpg, self.food_x, x, [0.0, float(sim.tick)], min_span=200.0, floor=0.0, pad=0.0)
                common.fit_axis(dpg, self.food_y, a, min_span=5.0, floor=0.0)
                common.fit_axis(dpg, self.food_y2, b, min_span=5.0, floor=0.0)
                self._set_markers(sim, self.food_mk)
            if dpg.get_value(self.h_gene):
                g = GENE_NAMES[self.gene]
                ck = "all" if self.caste == 0 else CASTE_KEYS[self.caste - 1]
                xs, ys = [], []
                for c in range(min(C, MAX_COLONIES)):
                    t, m = st.series(f"gene_mean/{g}/{ck}", c)
                    _, s = st.series(f"gene_std/{g}/{ck}", c)
                    x, mm, lo, hi = common.decimate(t, m, m - s, m + s)
                    dpg.set_value(self.gene_lines[c], [x, mm])
                    dpg.set_value(self.gene_shades[c], [x, lo, hi])
                    xs.append(x)
                    ys.extend((lo, hi))
                span = 0.02 * float(GENE_MAX[self.gene] - GENE_MIN[self.gene])
                common.fit_axis(dpg, self.gene_x, *xs, [0.0, float(sim.tick)], min_span=200.0, floor=0.0, pad=0.0)
                common.fit_axis(dpg, self.gene_y, *ys, min_span=span)
                self._set_markers(sim, self.gene_mk)
        if hist_due and dpg.get_value(self.h_hist):
            lo, hi = GENE_MIN[self.gene], GENE_MAX[self.gene]
            edges = np.linspace(lo, hi, HIST_BINS + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
            width = (hi - lo) / HIST_BINS
            caste = None if self.caste == 0 else self.caste - 1
            cols = range(min(C, MAX_COLONIES))
            counts = []
            for c in cols:
                vals = sim.gene_values(c, self.gene, caste)
                cnt, _ = np.histogram(vals, bins=edges)
                counts.append(cnt)
                off = 0.0 if C == 1 else (c - (C - 1) / 2.0) * width * 0.42
                dpg.configure_item(self.hist_bars[c], weight=width * (0.9 if C == 1 else 0.42))
                dpg.set_value(self.hist_bars[c], [(centers + off).tolist(), cnt.astype(float).tolist()])
            dpg.set_axis_limits(self.hist_x, lo - width, hi + width)
            common.fit_axis(dpg, self.hist_y, [0.0], *counts, min_span=5.0, floor=0.0)
