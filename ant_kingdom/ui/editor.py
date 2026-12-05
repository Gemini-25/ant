"""군집 설계도 에디터 (명세 7장).

계급별 유전자 슬라이더(평균·표준편차), 계급별 개미 수, 실시간 예산 막대(초기 생산비 합 + 초기
저장고 ≤ 500; 넘으면 저장 버튼을 막고 빨간 경고), 계급별 tick당 에너지 소모·알 비용 즉시 표시,
계급 규칙(가중치 w1~w5 또는 고정 비율), 경비 반경, 습격 성향, 대전 중 진화 허용, 이름·색,
저장/불러오기/복제, 프리셋 3종. 저장한 설계도는 사용자 폴더(~/.ant_kingdom/blueprints/ 또는
$ANT_KINGDOM_HOME/blueprints/)에 들어가 대전·리그 탭 목록에 나타난다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import dearpygui.dearpygui as dpg

from ..colony import Blueprint, ant_cost_per_tick, egg_cost
from ..config import CASTE_NAMES, GENE_LABELS, GENE_MAX, GENE_MIN, GENE_NAMES, N_GENES
from ..genetics import derive_stats
from . import common

PRESET_BUTTONS = (("basic", "기본형"), ("swarm", "물량형"), ("elite", "정예형"))
GENE_FMT = ("%.2f", "%.2f", "%.2f", "%.2f", "%.1f", "%.0f", "%.2f", "%.2f")
RULE_LABELS = ("가중치 (w1~w5, softmax)", "고정 비율")


class BlueprintEditor:
    def __init__(self, app):
        self.app = app
        try:
            self.bp = Blueprint.load("basic")
        except Exception:
            self.bp = Blueprint.basic()
        self._loading = False
        self.last_saved: str | None = None

    # ------------------------------------------------------------------
    def build(self) -> None:
        app = self.app
        with dpg.group(horizontal=True):
            with dpg.child_window(width=380, height=700) as self.left_win:
                dpg.add_text("설계도", color=(255, 230, 140))
                self.in_name = app.track_input(dpg.add_input_text(label="이름", width=220, callback=self._changed))
                self.in_color = dpg.add_color_edit(label="색", no_alpha=True, width=220, callback=self._changed)
                dpg.add_text("프리셋 불러오기")
                with dpg.group(horizontal=True):
                    for key, lab in PRESET_BUTTONS:
                        dpg.add_button(label=lab, width=80, callback=self._preset_cb, user_data=key)
                dpg.add_separator()
                dpg.add_text("저장된 설계도")
                with dpg.group(horizontal=True):
                    self.combo_list = dpg.add_combo([], width=240)
                    dpg.add_button(label="불러오기", callback=self._load_selected)
                with dpg.group(horizontal=True):
                    dpg.add_button(label="파일에서 불러오기", callback=self._load_file_dialog)
                    self.btn_dup = dpg.add_button(label="복제", callback=self.duplicate)
                with dpg.group(horizontal=True):
                    self.btn_save = dpg.add_button(label="저장 (내 설계도)", callback=lambda: self.save())
                    dpg.bind_item_theme(self.btn_save, app.theme_go)
                    self.btn_save_as = dpg.add_button(label="다른 이름으로 저장", callback=self._save_as_dialog)
                self.txt_saved = dpg.add_text("", color=(150, 200, 150), wrap=360)
                dpg.add_separator()
                dpg.add_text("예산 (초기 생산비 합 + 초기 저장고 ≤ 예산)")
                self.bar_budget = dpg.add_progress_bar(default_value=0.0, width=-1, overlay="")
                self.txt_budget = dpg.add_text("")
                self.txt_warn = dpg.add_text("", color=(255, 90, 80), wrap=360)
                self.sl_food = dpg.add_slider_float(label="초기 저장고 먹이", min_value=0.0, max_value=500.0,
                                                    format="%.0f", width=200, callback=self._changed)
                dpg.add_separator()
                dpg.add_text("계급 규칙 (다음 알의 계급)")
                self.rb_rule = dpg.add_radio_button(list(RULE_LABELS), callback=self._changed)
                with dpg.group() as self.g_weights:
                    dpg.add_text("일개미 = w1, 병정 = w2 + w3·위협, 정찰 = w4 + w5·먹이 부족", color=(160, 160, 160))
                    self.in_w = []
                    with dpg.group(horizontal=True):
                        for i in range(5):
                            self.in_w.append(app.track_input(dpg.add_input_float(
                                label=f"w{i + 1}", width=42, step=0, format="%.1f", callback=self._changed)))
                with dpg.group() as self.g_fixed:
                    self.in_fixed = []
                    with dpg.group(horizontal=True):
                        for i, lab in enumerate(CASTE_NAMES):
                            self.in_fixed.append(app.track_input(dpg.add_input_float(
                                label=lab, width=50, step=0, format="%.0f", callback=self._changed)))
                self.txt_probs = dpg.add_text("", color=(170, 200, 230))
                dpg.add_separator()
                self.sl_guard = dpg.add_slider_float(label="경비 반경", min_value=10.0, max_value=200.0, format="%.0f셀",
                                                     width=200, callback=self._changed)
                self.sl_raid = dpg.add_slider_float(label="습격 성향", min_value=0.0, max_value=1.0, format="%.2f",
                                                    width=200, callback=self._changed)
                dpg.add_text("  0 = 수비형, 1 = 적 먹이 길을 따라 적 둥지로", color=(150, 150, 150))
                self.cb_evolve = dpg.add_checkbox(label="대전 중 진화 허용", callback=self._changed)
            with dpg.child_window(width=-1, height=700, horizontal_scrollbar=True) as self.right_win:
                with dpg.group(horizontal=True):
                    self.counts = []
                    self.sl_mean = []
                    self.sl_std = []
                    self.txt_caste = []
                    for c in range(3):
                        with dpg.child_window(width=392, height=-1, border=True):
                            dpg.add_text(CASTE_NAMES[c], color=(255, 230, 140))
                            self.counts.append(dpg.add_slider_int(label="개미 수", min_value=0, max_value=400,
                                                                  width=230, callback=self._changed))
                            dpg.add_text("유전자: 평균 / 표준편차", color=(160, 160, 160))
                            means, stds = [], []
                            for g in range(N_GENES):
                                rng = GENE_MAX[g] - GENE_MIN[g]
                                dpg.add_text(f"{GENE_LABELS[g]}  ({GENE_MIN[g]:g}~{GENE_MAX[g]:g})")
                                with dpg.group(horizontal=True):
                                    means.append(dpg.add_slider_float(min_value=GENE_MIN[g], max_value=GENE_MAX[g],
                                                                      format=GENE_FMT[g], width=210,
                                                                      callback=self._changed,
                                                                      label=f"##m{c}{g}"))
                                    stds.append(dpg.add_slider_float(min_value=0.0, max_value=rng * 0.25,
                                                                     format="±" + GENE_FMT[g], width=120,
                                                                     callback=self._changed, label=f"##s{c}{g}"))
                            self.sl_mean.append(means)
                            self.sl_std.append(stds)
                            dpg.add_separator()
                            self.txt_caste.append(dpg.add_text("", color=(200, 220, 255)))
        self.set_blueprint(self.bp)
        self.refresh_list()

    # ------------------------------------------------------------------
    def on_show(self) -> None:
        ch = dpg.get_viewport_client_height()
        h = max(400, ch - 98)                   # 아래 알림 줄(app.status_bar) 자리를 남긴다
        dpg.configure_item(self.left_win, height=h)
        dpg.configure_item(self.right_win, height=h)
        self.refresh_list()

    def refresh_list(self) -> None:
        self._entries = common.list_blueprints()
        labels = [e["label"] for e in self._entries]
        cur = dpg.get_value(self.combo_list)
        dpg.configure_item(self.combo_list, items=labels)
        if cur not in labels:
            dpg.set_value(self.combo_list, labels[0] if labels else "")

    def set_blueprint(self, bp: Blueprint) -> None:
        self._loading = True
        try:
            self.bp = bp.copy()
            dpg.set_value(self.in_name, bp.name)
            dpg.set_value(self.in_color, list(bp.color) + [255])
            dpg.set_value(self.sl_food, float(bp.initial_food))
            dpg.set_value(self.rb_rule, RULE_LABELS[0 if bp.rule_mode == "weights" else 1])
            for i in range(5):
                dpg.set_value(self.in_w[i], float(bp.weights[i]) if i < len(bp.weights) else 0.0)
            for i in range(3):
                dpg.set_value(self.in_fixed[i], float(bp.fixed[i]) if i < len(bp.fixed) else 0.0)
            dpg.set_value(self.sl_guard, float(bp.guard_radius))
            dpg.set_value(self.sl_raid, float(bp.raid))
            dpg.set_value(self.cb_evolve, bool(bp.evolve))
            for c in range(3):
                dpg.set_value(self.counts[c], int(bp.counts[c]))
                for g in range(N_GENES):
                    dpg.set_value(self.sl_mean[c][g], float(bp.gene_mean[c, g]))
                    dpg.set_value(self.sl_std[c][g], float(bp.gene_std[c, g]))
        finally:
            self._loading = False
        self._changed()

    def read_blueprint(self) -> Blueprint:
        col = dpg.get_value(self.in_color) or [220, 70, 60, 255]
        col = [float(v) for v in col[:3]]
        if max(col) <= 1.0:
            col = [v * 255.0 for v in col]
        mean = np.zeros((3, N_GENES), dtype=np.float32)
        std = np.zeros((3, N_GENES), dtype=np.float32)
        for c in range(3):
            for g in range(N_GENES):
                mean[c, g] = dpg.get_value(self.sl_mean[c][g])
                std[c, g] = dpg.get_value(self.sl_std[c][g])
        rule = "weights" if dpg.get_value(self.rb_rule) == RULE_LABELS[0] else "fixed"
        return Blueprint(
            name=(dpg.get_value(self.in_name) or "이름 없는 설계도").strip() or "이름 없는 설계도",
            color=tuple(int(round(v)) for v in col),
            counts=[int(dpg.get_value(s)) for s in self.counts],
            gene_mean=mean, gene_std=std,
            initial_food=float(dpg.get_value(self.sl_food)),
            rule_mode=rule,
            weights=tuple(float(dpg.get_value(w)) for w in self.in_w),
            fixed=tuple(max(0.0, float(dpg.get_value(w))) for w in self.in_fixed),
            guard_radius=float(dpg.get_value(self.sl_guard)),
            raid=float(dpg.get_value(self.sl_raid)),
            evolve=bool(dpg.get_value(self.cb_evolve)),
        )

    def _changed(self, *args) -> None:
        if self._loading:
            return
        app = self.app
        bp = self.read_blueprint()
        self.bp = bp
        cfg = app.base_cfg
        budget = float(cfg.battle_budget)
        prod = bp.production_cost()
        total = bp.total_cost()
        ok = bp.is_within_budget(cfg)
        dpg.set_value(self.bar_budget, min(1.0, total / max(1e-9, budget)))
        dpg.configure_item(self.bar_budget, overlay=f"{total:.1f} / {budget:.0f}")
        dpg.bind_item_theme(self.bar_budget, app.theme_bar_ok if ok else app.theme_bar_bad)
        dpg.set_value(self.txt_budget, f"생산비 {prod:.1f} + 저장고 {bp.initial_food:.0f} = {total:.1f} "
                                       f"(남은 예산 {budget - total:+.1f})")
        if ok:
            dpg.set_value(self.txt_warn, "")
            dpg.enable_item(self.btn_save)
            dpg.enable_item(self.btn_save_as)
            dpg.enable_item(self.btn_dup)
        else:
            dpg.set_value(self.txt_warn, f"예산 초과 {total - budget:.1f} — 개미 수·체격이나 초기 저장고를 줄이세요. "
                                         "저장할 수 없습니다.")
            dpg.disable_item(self.btn_save)
            dpg.disable_item(self.btn_save_as)
            dpg.disable_item(self.btn_dup)              # 복제도 저장이므로 예산을 넘으면 막는다
        weights = bp.rule_mode == "weights"
        dpg.configure_item(self.g_weights, show=weights)
        dpg.configure_item(self.g_fixed, show=not weights)
        if weights:
            w1, w2, w3, w4, w5 = bp.weights
            z0 = np.asarray([w1, w2, w4], dtype=np.float64)
            p0 = np.exp(z0 - z0.max())
            p0 /= p0.sum()
            dpg.set_value(self.txt_probs, "평상시 (위협 0, 부족 0) 비율 " + " : ".join(f"{100 * v:.0f}" for v in p0))
        else:
            f = np.maximum(np.asarray(bp.fixed, dtype=np.float64), 0)
            p = f / f.sum() if f.sum() > 0 else np.asarray([1.0, 0, 0])
            dpg.set_value(self.txt_probs, "비율 " + " : ".join(f"{100 * v:.0f}" for v in p))
        for c in range(3):
            g = bp.gene_mean[c]
            cost = ant_cost_per_tick(g, c, cfg)
            egg = float(egg_cost(float(g[GENE_NAMES.index("body")]), c))
            st = derive_stats(g, c, cfg)
            sub = bp.counts[c] * egg
            life = cfg.energy_max / max(1e-9, cost)
            dpg.set_value(self.txt_caste[c],
                          f"tick당 에너지 소모 {cost:.4f}  (만충 {life:,.0f} tick 버팀)\n"
                          f"알 비용 {egg:.2f}  × {bp.counts[c]}마리 = 생산비 {sub:.1f}\n"
                          f"속도 {float(st['speed']):.2f} · 체력 {float(st['max_hp']):.1f} · "
                          f"공격 {float(st['attack']):.2f} · 감지 {float(st['sens_range']):.1f}셀")
        dpg.configure_item(self.in_name, label="이름")

    # ------------------------------------------------------------------
    def _preset_cb(self, sender, app_data, user_data) -> None:
        try:
            self.set_blueprint(Blueprint.load(str(user_data)))
            self.app.notify(f"프리셋 '{self.bp.name}' 를 불러왔습니다")
        except Exception as e:
            self.app._error(f"프리셋을 불러오지 못했습니다: {e}")

    def _load_selected(self) -> None:
        lab = dpg.get_value(self.combo_list)
        for e in getattr(self, "_entries", []):
            if e["label"] == lab:
                self.load(e["path"])
                return

    @staticmethod
    def _check_file(path) -> None:
        """설계도 파일인지 먼저 본다 (Blueprint.load 는 빠진 값을 기본값으로 채워 맵 파일도 받아 버린다)."""
        p = Path(str(path))
        if not p.is_file():
            return                                  # 프리셋 이름 등은 Blueprint.load 가 판단
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("설계도 파일이 아닙니다 (JSON 객체가 아님)")
        fmt = data.get("format", "ant_kingdom.blueprint")
        if fmt != "ant_kingdom.blueprint":
            raise ValueError(f"설계도 파일이 아닙니다 (format: {fmt})")

    def load(self, path) -> bool:
        try:
            self._check_file(path)
            self.set_blueprint(Blueprint.load(path))
            self.app.notify(f"설계도를 불러왔습니다: {self.bp.name}")
            return True
        except Exception as e:
            self.app._error(f"설계도를 불러오지 못했습니다: {e}")
            return False

    def _load_file_dialog(self) -> None:
        self.app.file_dialog("설계도 불러오기", self.load, default_path=common.blueprint_dir())

    def save(self, path=None) -> str | None:
        """예산 안이면 저장하고 경로를 돌려준다 (기본: 사용자 설계도 폴더/<이름>.json)."""
        bp = self.read_blueprint()
        if not bp.is_within_budget(self.app.base_cfg):
            self.app.notify("예산을 넘어서 저장할 수 없습니다", error=True)
            return None
        if path is None:
            d = common.ensure_dir(common.blueprint_dir())
            path = d / f"{common.safe_filename(bp.name)}.json"
        path = Path(path)
        if path.suffix.lower() != ".json":
            path = path.with_suffix(".json")
        try:
            bp.save(path)
        except Exception as e:
            self.app._error(f"설계도 저장 실패: {e}")
            return None
        self.last_saved = str(path)
        dpg.set_value(self.txt_saved, f"저장됨: {path}")
        self.app.refresh_blueprint_lists()
        self.app.notify(f"설계도 저장: {path.name} (대전·리그 탭에서 고를 수 있습니다)")
        return str(path)

    def _save_as_dialog(self) -> None:
        self.app.file_dialog("설계도 다른 이름으로 저장", lambda p: self.save(p), default_path=common.blueprint_dir(),
                             default_filename=common.safe_filename(self.read_blueprint().name))

    def duplicate(self) -> str | None:
        bp = self.read_blueprint()
        if not bp.is_within_budget(self.app.base_cfg):          # 이름을 바꾸기 전에 막는다
            self.app.notify("예산을 넘어서 복제(저장)할 수 없습니다", error=True)
            return None
        bp.name = f"{bp.name} 복사본"
        self.set_blueprint(bp)
        return self.save()
