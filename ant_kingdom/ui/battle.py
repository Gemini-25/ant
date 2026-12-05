"""대전 관전 (명세 7장): 상단 점수판과 끝난 뒤 결과 화면."""
from __future__ import annotations

import dearpygui.dearpygui as dpg

from ..config import GENE_LABELS, GENE_NAMES
from . import common

REASON_LABELS = {"queen": "여왕 처치", "score": "시간 종료 · 점수", "draw": "무승부"}
COLS = ("군집", "일개미", "병정", "정찰", "알", "저장고", "처치", "영역", "여왕 체력", "점수")


class Scoreboard:
    MAX_ROWS = 4

    def __init__(self, app):
        self.app = app

    def build(self) -> None:
        with dpg.group() as self.group:
            self.txt_title = dpg.add_text("대전", color=(220, 220, 160))
            with dpg.table(header_row=True, borders_innerV=True, borders_outerH=True, row_background=True,
                           policy=dpg.mvTable_SizingStretchProp, height=58, width=600) as self.table:
                for i, c in enumerate(COLS):
                    dpg.add_table_column(label=c, init_width_or_weight=(2.2 if i == 0 else 1.6 if i == 8 else 1.0))
                self.rows = []
                for r in range(self.MAX_ROWS):
                    with dpg.table_row(show=r < 2) as row:
                        cells = []
                        for i in range(len(COLS)):
                            if i == 8:
                                cells.append(dpg.add_progress_bar(default_value=1.0, overlay="200", width=-1))
                            else:
                                cells.append(dpg.add_text("-"))
                    self.rows.append((row, cells))
        self.set_visible(False)

    def set_visible(self, on: bool) -> None:
        dpg.configure_item(self.group, show=bool(on))

    def set_width(self, w: int) -> None:
        """표 너비를 월드 뷰 너비에 맞춘다 (width=-1 이면 오른쪽 패널을 밀어낸다)."""
        w = int(w)
        if getattr(self, "_w", None) != w:
            self._w = w
            dpg.configure_item(self.table, width=w)

    def measured_height(self) -> int:
        try:
            return int(dpg.get_item_rect_size(self.group)[1])
        except Exception:
            return 0

    def update(self, sim) -> None:
        try:
            board = sim.scoreboard()
        except Exception as e:  # 점수판 계산 오류는 화면을 멈추지 않는다
            dpg.set_value(self.txt_title, f"점수판 오류: {e}")
            return
        limit = int(sim.cfg.battle_time_limit)
        left = max(0, limit - sim.tick)
        if sim.finished and sim.result:
            r = sim.result
            w = r.get("winner", -1)
            who = board[w]["name"] if 0 <= w < len(board) else "무승부"
            title = f"대전 종료 — {who} ({REASON_LABELS.get(r.get('reason'), r.get('reason'))}), tick {r.get('tick', sim.tick):,}"
        else:
            title = f"대전 tick {sim.tick:,} / 제한 {limit:,} (남은 {left:,})"
        dpg.set_value(self.txt_title, title)
        full = float(sim.cfg.queen_hp)
        for r, (row, cells) in enumerate(self.rows):
            on = r < len(board)
            dpg.configure_item(row, show=on)
            if not on:
                continue
            b = board[r]
            col = tuple(int(c) for c in b["color"])
            vals = [b["name"], *(f"{v:,}" for v in b["counts"]), f"{b['eggs']}", f"{b['storage']:.0f}",
                    f"{b['kills']:,}", f"{100 * b['territory']:.1f}%", None, f"{b['score']:.0f}"]
            for i, v in enumerate(vals):
                if i == 8:
                    q = b["queen_hp"]
                    dpg.set_value(cells[i], max(0.0, min(1.0, q / full)))
                    dpg.configure_item(cells[i], overlay=f"{q:.0f}/{full:.0f}" if b["queen_alive"] else "사망")
                    dpg.bind_item_theme(cells[i], self.app.theme_bar_ok if q > full * 0.3 else self.app.theme_bar_bad)
                else:
                    dpg.set_value(cells[i], v)
            dpg.configure_item(cells[0], color=col + (255,))


class ResultWindow:
    """대전이 끝나면 띄우는 결과 화면: 승자, 사유, 시간에 따른 개미 수·유전자 평균 그래프."""

    def __init__(self, app):
        self.app = app
        self.gene = GENE_NAMES.index("aggression")
        self._sim = None

    def build(self) -> None:
        with dpg.window(label="대전 결과", show=False, modal=False, width=720, height=600,
                        no_collapse=True) as self.win:
            dpg.bind_item_theme(self.win, self.app.theme_opaque)
            self.txt_winner = dpg.add_text("", color=(255, 230, 120))
            self.txt_detail = dpg.add_text("")
            dpg.add_separator()
            dpg.add_text("시간에 따른 개미 수")
            with dpg.plot(height=200, width=-1, no_menus=True):
                dpg.add_plot_legend(location=dpg.mvPlot_Location_North, horizontal=True, outside=True)
                dpg.add_plot_axis(dpg.mvXAxis, label="tick", auto_fit=True, tick_format="%.0f")
                self.pop_y = dpg.add_plot_axis(dpg.mvYAxis, auto_fit=True, tick_format="%.0f")
                self.pop_lines = [dpg.add_line_series([], [], label=f"군집 {i + 1}", parent=self.pop_y)
                                  for i in range(4)]
            with dpg.group(horizontal=True):
                dpg.add_text("유전자 평균")
                self.combo_gene = dpg.add_combo(list(GENE_LABELS), default_value=GENE_LABELS[self.gene], width=120,
                                                callback=self._gene_cb)
            with dpg.plot(height=190, width=-1, no_menus=True):
                dpg.add_plot_legend(location=dpg.mvPlot_Location_North, horizontal=True, outside=True)
                dpg.add_plot_axis(dpg.mvXAxis, label="tick", auto_fit=True, tick_format="%.0f")
                self.gene_y = dpg.add_plot_axis(dpg.mvYAxis, auto_fit=True, tick_format="%.3g")
                self.gene_lines = [dpg.add_line_series([], [], label=f"군집 {i + 1}", parent=self.gene_y)
                                   for i in range(4)]
            with dpg.group(horizontal=True):
                dpg.add_button(label="닫기", width=100, callback=lambda: dpg.configure_item(self.win, show=False))
                dpg.add_button(label="스크린샷", callback=lambda: self.app.screenshot())

    def _gene_cb(self, sender, app_data) -> None:
        if app_data in GENE_LABELS:
            self.gene = GENE_LABELS.index(app_data)
        if self._sim is not None:
            self._fill(self._sim)

    def is_shown(self) -> bool:
        return bool(dpg.is_item_shown(self.win))

    def sync(self, sim) -> None:
        """대전이 새로 시작되거나 되돌리기·불러오기 뒤: 열려 있으면 그 시뮬레이션의 결과로 다시 채우고,
        아직 끝나지 않은 대전이면 닫는다 (옛 결과가 남아 보이지 않게)."""
        if not self.is_shown():
            return
        if sim is not None and sim.finished:
            self._sim = sim
            self._fill(sim)
        else:
            self._sim = sim
            dpg.configure_item(self.win, show=False)

    def show(self, sim) -> None:
        self._sim = sim
        self._fill(sim)
        cw = dpg.get_viewport_client_width()
        ch = dpg.get_viewport_client_height()
        dpg.configure_item(self.win, show=True, pos=(max(0, (cw - 720) // 2), max(0, (ch - 600) // 2)))
        dpg.focus_item(self.win)

    def _fill(self, sim) -> None:
        r = sim.result
        names = [c.name for c in sim.colonies]
        if r:
            w = r.get("winner", -1)
            reason = REASON_LABELS.get(r.get("reason"), str(r.get("reason")))
            if 0 <= w < len(names):
                dpg.set_value(self.txt_winner, f"승자: {names[w]}  ({reason})")
                dpg.configure_item(self.txt_winner, color=tuple(int(c) for c in sim.colonies[w].color) + (255,))
            else:
                dpg.set_value(self.txt_winner, f"무승부  ({reason})")
                dpg.configure_item(self.txt_winner, color=(230, 230, 230, 255))
            scores = r.get("scores") or []
            sc = ", ".join(f"{names[i]} {s:.1f}" for i, s in enumerate(scores) if i < len(names))
            dpg.set_value(self.txt_detail, f"종료 tick {r.get('tick', sim.tick):,} · 점수(저장고 + 살아 있는 개미 생산비): {sc}")
        else:
            dpg.set_value(self.txt_winner, "대전이 아직 진행 중입니다")
            dpg.configure_item(self.txt_winner, color=(230, 230, 230, 255))
            dpg.set_value(self.txt_detail, f"tick {sim.tick:,} / 제한 {int(sim.cfg.battle_time_limit):,}")
        g = GENE_NAMES[self.gene]
        for i in range(4):
            on = i < len(sim.colonies)
            dpg.configure_item(self.pop_lines[i], show=on)
            dpg.configure_item(self.gene_lines[i], show=on)
            if not on:
                continue
            col = tuple(int(c) for c in sim.colonies[i].color)
            dpg.bind_item_theme(self.pop_lines[i], self.app.series_theme(col, 2.0))
            dpg.bind_item_theme(self.gene_lines[i], self.app.series_theme(col, 2.0))
            dpg.configure_item(self.pop_lines[i], label=names[i])
            dpg.configure_item(self.gene_lines[i], label=names[i])
            t, v = sim.stats.series("pop_total", i)
            x, y = common.decimate(t, v, max_points=500)
            dpg.set_value(self.pop_lines[i], [x, y])
            t, v = sim.stats.series(f"gene_mean/{g}/all", i)
            x, y = common.decimate(t, v, max_points=500)
            dpg.set_value(self.gene_lines[i], [x, y])
