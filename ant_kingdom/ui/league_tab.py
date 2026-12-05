"""리그 탭 (명세 7장): 설계도 여러 개를 골라 모든 쌍이 N판씩 헤드리스로 대전.

`league.run_league` 를 백그라운드 스레드에서 돌리고(UI 는 계속 반응), 진행률 막대·중지 버튼,
결과 순위표·쌍별 전적표, CSV 저장을 제공한다. 스레드는 Dear PyGui 를 건드리지 않고
진행 상황만 속성에 적는다(화면 갱신은 UI 스레드가 한다).
"""
from __future__ import annotations

import threading
import time
import traceback

import dearpygui.dearpygui as dpg

from ..colony import Blueprint
from . import common


def _league_mod():
    try:
        from .. import league
    except Exception:
        return None
    return league if hasattr(league, "run_league") else None


class LeagueTab:
    def __init__(self, app):
        self.app = app
        self.running = False
        self._thread = None
        self._stop = False
        self.done = 0
        self.total = 0
        self.result = None
        self.error = None
        self._shown_result = None
        self._t0 = 0.0
        self._names: list[str] = []
        self.checks: list = []
        self._entries: list[dict] = []

    # ------------------------------------------------------------------
    def build(self) -> None:
        app = self.app
        with dpg.group(horizontal=True):
            with dpg.child_window(width=380, height=700) as self.left_win:
                dpg.add_text("리그 설정", color=(255, 230, 140))
                dpg.add_text("대전할 설계도 (2개 이상)")
                self.bp_box = dpg.add_child_window(height=220, width=-1)
                with dpg.group(horizontal=True):
                    dpg.add_button(label="목록 새로고침", callback=lambda: self.refresh_blueprints())
                    dpg.add_button(label="모두 선택", callback=lambda: self._select_all(True))
                    dpg.add_button(label="모두 해제", callback=lambda: self._select_all(False))
                self.in_games = app.track_input(dpg.add_input_int(label="쌍마다 판 수 N", default_value=10, width=100,
                                                                  min_value=1, max_value=200,
                                                                  min_clamped=True, max_clamped=True))
                choices = [c for c in common.map_choices() if c["kind"] == "battle"] or common.map_choices()
                self.map_ids = {c["label"]: c["id"] for c in choices}
                items = [c["label"] for c in choices]
                self.combo_map = dpg.add_combo(items, label="맵", default_value=items[0] if items else "", width=180)
                self.cb_events = dpg.add_checkbox(label="환경 이벤트 켜기 (기본 끔: 공정성)", default_value=False)
                self.in_seed = app.track_input(dpg.add_input_int(label="기준 시드", default_value=0, width=100))
                self.in_workers = app.track_input(dpg.add_input_int(label="작업 프로세스 수", default_value=1, width=100,
                                                                    min_value=1, max_value=8,
                                                                    min_clamped=True, max_clamped=True))
                self.in_limit = app.track_input(dpg.add_input_int(label="판당 제한 시간", width=100, step=0,
                                                                  default_value=int(app.base_cfg.battle_time_limit),
                                                                  min_value=1000, min_clamped=True))
                dpg.add_text("판마다 시드를 바꾸고 좌우 위치를 번갈아 바꿉니다.", color=(150, 150, 150), wrap=360)
                with dpg.group(horizontal=True):
                    self.btn_start = dpg.add_button(label="리그 시작", width=110, callback=lambda: self.start())
                    dpg.bind_item_theme(self.btn_start, app.theme_go)
                    self.btn_stop = dpg.add_button(label="중지", width=80, callback=lambda: self.stop())
                    dpg.bind_item_theme(self.btn_stop, app.theme_warn)
                self.bar = dpg.add_progress_bar(default_value=0.0, width=-1, overlay="대기 중")
                self.txt_status = dpg.add_text("", wrap=360)
                self.txt_ready = dpg.add_text("", color=(255, 160, 100), wrap=360)
                dpg.add_separator()
                self.btn_csv = dpg.add_button(label="결과 CSV 저장", callback=lambda: self.save_csv())
                self.txt_csv = dpg.add_text("", color=(150, 200, 150), wrap=360)
            with dpg.child_window(width=-1, height=700) as self.right_win:
                dpg.add_text("순위표", color=(255, 230, 140))
                self.tbl_box = dpg.add_group()
                dpg.add_spacer(height=8)
                dpg.add_text("쌍별 전적 (행 기준 승-패-무)", color=(255, 230, 140))
                self.pair_box = dpg.add_group()
        self.refresh_blueprints()
        self._check_ready()

    def _check_ready(self) -> bool:
        ok = _league_mod() is not None
        dpg.set_value(self.txt_ready, "" if ok else "리그 모듈 준비 중 (league.run_league 없음)")
        return ok

    def on_show(self) -> None:
        ch = dpg.get_viewport_client_height()
        h = max(400, ch - 98)                   # 아래 알림 줄(app.status_bar) 자리를 남긴다
        dpg.configure_item(self.left_win, height=h)
        dpg.configure_item(self.right_win, height=h)
        if not self.running:
            self.refresh_blueprints()
        self._check_ready()
        self.update()

    def refresh_blueprints(self) -> None:
        if self.running:
            return
        prev = {dpg.get_item_label(c): dpg.get_value(c) for c in self.checks if dpg.does_item_exist(c)}
        dpg.delete_item(self.bp_box, children_only=True)
        self._entries = common.list_blueprints()
        self.checks = []
        for i, e in enumerate(self._entries):
            default = prev.get(e["label"], e["preset"])
            self.checks.append(dpg.add_checkbox(label=e["label"], default_value=bool(default), parent=self.bp_box))

    def _select_all(self, on: bool) -> None:
        for c in self.checks:
            dpg.set_value(c, bool(on))

    def selected(self) -> list[dict]:
        return [e for e, c in zip(self._entries, self.checks) if dpg.get_value(c)]

    def set_selection(self, labels_or_ids) -> None:
        want = set(labels_or_ids)
        for e, c in zip(self._entries, self.checks):
            dpg.set_value(c, e["label"] in want or e["id"] in want)

    # ------------------------------------------------------------------
    def start(self) -> bool:
        if self.running:
            return False
        mod = _league_mod()
        if mod is None:
            self._check_ready()
            self.app.notify("리그 모듈이 아직 준비되지 않았습니다", error=True)
            return False
        sel = self.selected()
        if len(sel) < 2:
            dpg.set_value(self.txt_status, "설계도를 2개 이상 고르세요")
            return False
        try:
            bps = [Blueprint.load(e["path"]) for e in sel]
        except Exception as e:
            self.app._error(f"설계도를 읽지 못했습니다: {e}")
            return False
        n = int(dpg.get_value(self.in_games))
        map_id = self.map_ids.get(dpg.get_value(self.combo_map), "sym_plain")
        events = bool(dpg.get_value(self.cb_events))
        workers = int(dpg.get_value(self.in_workers))
        seed = int(dpg.get_value(self.in_seed))
        cfg = self.app.base_cfg.copy()
        cfg.battle_time_limit = int(dpg.get_value(self.in_limit))
        self._names = [b.name for b in bps]
        pairs = len(bps) * (len(bps) - 1) // 2
        self.total = pairs * n
        self.done = 0
        self.result = None
        self.error = None
        self._stop = False
        self.running = True
        self._t0 = time.perf_counter()

        def progress(done, total):
            self.done = int(done)
            self.total = int(total)

        def worker():
            try:
                res = mod.run_league(bps, n_games=n, map_data=map_id, base_seed=seed, cfg=cfg, events=events,
                                     progress=progress, should_stop=lambda: self._stop, workers=workers)
                self.result = res
            except Exception as e:  # 스레드 오류는 UI 에서 보여 준다
                self.error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
            finally:
                self.running = False

        self._thread = threading.Thread(target=worker, name="league", daemon=True)
        self._thread.start()
        dpg.set_value(self.txt_status, f"리그 시작: 설계도 {len(bps)}개, {pairs}쌍 × {n}판 = {self.total}판")
        dpg.disable_item(self.btn_start)
        return True

    def stop(self) -> None:
        if self.running:
            self._stop = True
            try:
                dpg.set_value(self.txt_status, "중지 요청됨 — 진행 중인 판을 버리고 멈춥니다")
                dpg.configure_item(self.btn_stop, label="중지 중…")
                dpg.disable_item(self.btn_stop)
            except Exception:
                pass
            self.app.notify("리그 중지 요청됨 — 진행 중인 판을 버리고 멈춥니다")

    def join(self, timeout: float = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    # ------------------------------------------------------------------
    def update(self) -> None:
        total = max(1, self.total)
        if self.running:
            el = time.perf_counter() - self._t0
            frac = self.done / total
            eta = (el / frac - el) if frac > 0 else 0.0
            dpg.set_value(self.bar, frac)
            if self._stop:          # 중지 요청을 받은 뒤에는 그 사실을 계속 보여 준다
                dpg.configure_item(self.bar, overlay=f"중지 요청됨 — {self.done} / {self.total}판")
                dpg.set_value(self.txt_status, f"중지 요청됨 — 진행 중인 판을 버리고 멈춥니다 (경과 {el:.0f}초)")
                return
            dpg.configure_item(self.bar, overlay=f"{self.done} / {self.total}판 ({100 * frac:.0f}%)")
            dpg.set_value(self.txt_status, f"진행 중… 경과 {el:.0f}초" + (f", 남은 시간 약 {eta:.0f}초" if frac > 0 else ""))
            return
        if dpg.is_item_enabled(self.btn_start) is False:
            dpg.enable_item(self.btn_start)
        if dpg.is_item_enabled(self.btn_stop) is False:
            dpg.configure_item(self.btn_stop, label="중지")
            dpg.enable_item(self.btn_stop)
        if self.error:
            dpg.set_value(self.txt_status, "리그 오류: " + self.error.splitlines()[0])
            print(self.error)
            self.app.errors.append("리그 오류: " + self.error)
            self.error = None
        if self.result is not None and self.result is not self._shown_result:
            self._shown_result = self.result
            el = time.perf_counter() - self._t0
            n_games = len(getattr(self.result, "games", []) or [])
            stopped = " (중지됨)" if self._stop else ""
            dpg.set_value(self.bar, min(1.0, n_games / total))
            dpg.configure_item(self.bar, overlay=f"{n_games} / {self.total}판 완료{stopped}")
            dpg.set_value(self.txt_status, f"리그 끝{stopped}: {n_games}판, {el:.1f}초")
            self._show_result(self.result)

    def _show_result(self, res) -> None:
        """순위표와 쌍별 전적표를 다시 만든다 (`league.LeagueResult`)."""
        dpg.delete_item(self.tbl_box, children_only=True)
        bad = set(res.balance_issues()) if hasattr(res, "balance_issues") else set()
        with dpg.table(parent=self.tbl_box, header_row=True, borders_innerV=True, borders_outerH=True,
                       row_background=True, policy=dpg.mvTable_SizingStretchProp, width=-1):
            for c in ("순위", "설계도", "판", "승", "패", "무", "승률", "평균 경기 시간(tick)", "여왕 처치 승", "점수 승"):
                dpg.add_table_column(label=c)
            for i, s in enumerate(res.standings):
                name = str(s.get("name", ""))
                with dpg.table_row():
                    dpg.add_text(str(s.get("rank", i + 1)))
                    dpg.add_text(name, color=(255, 120, 100) if name in bad else (230, 230, 230))
                    dpg.add_text(str(s.get("games", 0)))
                    dpg.add_text(str(s.get("wins", 0)))
                    dpg.add_text(str(s.get("losses", 0)))
                    dpg.add_text(str(s.get("draws", 0)))
                    wr = float(s.get("win_rate", 0.0))
                    dpg.add_text(f"{100 * wr:.1f}%")
                    dpg.add_text(f"{float(s.get('avg_ticks', 0.0)):,.0f}")
                    dpg.add_text(str(s.get("queen_wins", 0)))
                    dpg.add_text(str(s.get("score_wins", 0)))
        if hasattr(res, "win_reasons"):
            wr = res.win_reasons()
            dpg.add_text(f"승리 사유: 여왕 처치 {wr.get('queen', 0)}판 · 점수 {wr.get('score', 0)}판 · "
                         f"무승부 {wr.get('draw', 0)}판", parent=self.tbl_box)
        if bad:
            dpg.add_text("밸런스 경고: " + ", ".join(sorted(bad)) + " 이(가) 모든 상대를 90% 이상 이겼습니다",
                         parent=self.tbl_box, color=(255, 120, 100))
        else:
            dpg.add_text("밸런스: 모든 상대를 90% 이상 이긴 설계도 없음", parent=self.tbl_box, color=(150, 200, 150))
        names = list(getattr(res, "names", self._names))
        table = getattr(res, "pair_table", None) or []
        dpg.delete_item(self.pair_box, children_only=True)
        with dpg.table(parent=self.pair_box, header_row=True, borders_innerV=True, borders_outerH=True,
                       borders_innerH=True, policy=dpg.mvTable_SizingStretchProp, width=-1):
            dpg.add_table_column(label="")
            for nm in names:
                dpg.add_table_column(label=nm)
            for i, a in enumerate(names):
                with dpg.table_row():
                    dpg.add_text(a)
                    for j in range(len(names)):
                        rec = table[i][j] if i < len(table) and j < len(table[i]) else None
                        if i == j or not rec:
                            dpg.add_text("—" if i == j else "-", color=(120, 120, 120))
                            continue
                        w, l, d = int(rec.get("wins", 0)), int(rec.get("losses", 0)), int(rec.get("draws", 0))
                        games = max(1, int(rec.get("games", w + l + d)))
                        col = (255, 120, 100) if w / games >= 0.9 else (230, 230, 230)
                        dpg.add_text(f"{w}-{l}-{d}", color=col)

    def save_csv(self, prefix=None) -> list[str]:
        if self.result is None:
            dpg.set_value(self.txt_csv, "저장할 결과가 없습니다")
            return []
        if prefix is None:
            common.ensure_dir(common.results_dir())
            prefix = common.results_dir() / f"league_{common.timestamp()}"
        try:
            paths = self.result.to_csv(str(prefix))
        except Exception as e:
            self.app._error(f"CSV 저장 실패: {e}")
            return []
        dpg.set_value(self.txt_csv, "저장: " + ", ".join(str(p) for p in paths))
        self.app.notify(f"리그 결과 CSV 저장 ({len(paths)}개 파일)")
        return [str(p) for p in paths]
