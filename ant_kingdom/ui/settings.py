"""설정 패널 (명세 11장): config.py 의 모든 필드를 묶음별로 편집한다.

`Config` 데이터클래스 필드와 config.py 원본의 구역 주석("# ---- 페로몬 ----")·줄 주석을 읽어
위젯을 자동으로 만든다(필드가 늘어도 그대로 따라온다). "적용"은 지금 시뮬레이션의 cfg 를 바꾸고
`sim.refresh_config()` 를 부르며, 새로 시작할 때 쓸 기본 설정에도 반영한다. 격자 크기·용량처럼
실행 중에 바꿀 수 없는 값은 "새로 시작 시 적용" 으로 표시하고 기본 설정에만 넣는다.
"""
from __future__ import annotations

import inspect
import re
from dataclasses import fields

import dearpygui.dearpygui as dpg

from .. import config as config_mod
from ..config import Config

# 실행 중에 바꾸면 배열 크기·초기 상태와 어긋나는 값 → 새로 시작할 때만 적용
RESTART_FIELDS = {
    "width", "height", "max_ants", "seed", "initial_ants", "initial_food", "gene_bank_size",
    "density_cell", "detect_radius", "caste_w", "stagger_start",
}


# 새로 시작할 때 어디에 쓰이는지 (풍선 도움말)
RESTART_NOTES = {
    "width": "빈 맵(직접 그리기)을 새로 시작할 때의 격자 크기. 프리셋·파일 맵은 그 맵의 크기를 쓴다.",
    "height": "빈 맵(직접 그리기)을 새로 시작할 때의 격자 크기. 프리셋·파일 맵은 그 맵의 크기를 쓴다.",
    "seed": "적용하면 생태계·대전·도전 과제 탭의 시드 입력칸에도 들어간다.",
    "initial_ants": "적용하면 생태계·도전 과제 탭의 초기 개미 입력칸에도 들어간다.",
}


def parse_config_groups() -> tuple[list[tuple[str, list[str]]], dict[str, str]]:
    """config.py 원본에서 (구역 이름, 필드 목록) 순서와 필드별 주석을 읽는다."""
    names = [f.name for f in fields(Config)]
    comments: dict[str, str] = {}
    groups: list[tuple[str, list[str]]] = []
    try:
        src = inspect.getsource(config_mod.Config)
    except (OSError, TypeError):
        src = ""
    cur = None
    head = re.compile(r"^\s*#\s*-+\s*(.+?)\s*-+\s*$")
    fld = re.compile(r"^\s{4}(\w+)\s*:\s*[^=]+=\s*[^#]*?(?:#\s*(.*))?$")
    for line in src.splitlines():
        m = head.match(line)
        if m:
            cur = (m.group(1).strip(), [])
            groups.append(cur)
            continue
        m = fld.match(line)
        if m and m.group(1) in names:
            if cur is None:
                cur = ("기본", [])
                groups.append(cur)
            cur[1].append(m.group(1))
            if m.group(2):
                comments[m.group(1)] = m.group(2).strip()
    seen = {n for _, lst in groups for n in lst}
    rest = [n for n in names if n not in seen]
    if rest:
        groups.append(("기타", rest))
    groups = [(g, lst) for g, lst in groups if lst]
    return groups, comments


def _same(old, new) -> bool:
    """위젯에서 읽은 값이 지금 값과 같은가 (실수는 표시 정밀도 수준의 차이를 같다고 본다)."""
    if isinstance(old, tuple):
        new = tuple(new)
        return len(old) == len(new) and all(_same(a, b) for a, b in zip(old, new))
    if isinstance(old, bool) or not isinstance(old, (int, float)) or isinstance(new, bool):
        return old == new
    if isinstance(old, int) and not isinstance(new, float):
        return old == new
    try:
        a, b = float(old), float(new)
    except (TypeError, ValueError):
        return False
    return abs(a - b) <= 1e-7 * max(1.0, abs(a), abs(b))


# 줄 주석의 앞부분이 이름으로 어색한 필드 (주석이 공식·튜닝 설명으로 시작하는 것). 전체 주석은 풍선 도움말에.
FIELD_LABELS = {
    "lifespan_jitter": "수명 흔들림 비율",
    "deposit_tau": "페로몬 분비 감쇠 시간 τ",
    "rand_turn_base": "무작위 회전 확률 base",
    "food_cell_max": "셀당 먹이 최대",
    "evolution": "진화 켜기",
    "mutation_sigma": "돌연변이 폭 σ (범위 대비)",
    "contrib_deliver": "기여도: 먹이 1 단위 전달",
    "contrib_kill": "기여도: 적 개미 처치",
    "contrib_predator_dmg": "기여도: 포식자 피해 1당",
    "contrib_discovery": "기여도: 새 먹이원 첫 발견",
    "discovery_threshold": "첫 발견 FOOD 페로몬 기준",
    "caste_w": "계급 비율 가중치 w1~w5",
    "caste_window": "계급 T·S 계산 구간",
    "flee_hp_frac": "도주 체력 비율",
    "territory_min": "영역 지도 중립 기준",
    "turn_gain": "페로몬 조향 회전 이득",
    "regen_dist_max": "새 먹이원 둥지 거리 최대",
    "pickup_min": "먹이 집기 최소량",
    "alarm_norm": "위협 수준: ALARM 정규화",
    "threat_norm": "위협 수준: 위협 개체 정규화",
    "tie_steer": "센서 동점이면 사이 방향",
    "stagger_start": "초기 개미 탐색 시간 분산",
    "nest_turnaround": "둥지 도착 시 180° 회전",
    "alarm_follow_min": "병정 ALARM 추적 기준",
    "raid_follow_min": "습격 병정 적 페로몬 추적 기준",
    "cast_ticks": "귀환 맴돌기 시작 시간",
    "cast_min": "맴돌기: HOME 감지 기준",
    "rand_turn_add": "무작위 회전을 조향에 더함",
    "sensor_blur": "센서 읽기 범위",
    "raid_out_bias": "습격 병정 바깥쪽 치우침",
    "egg_reserve": "산란 비축분 (개미 1마리당)",
    "corpse_trail": "시체 먹이 FOOD 분비 배수",
}


def short_label(comment: str, limit: int = 30) -> str:
    """줄 주석에서 화면 이름으로 쓸 앞부분 (괄호·대시 뒤 설명은 풍선 도움말로)."""
    c = (comment or "").strip()
    for sep in (" — ", " (", "  ", "; "):
        if sep in c:
            c = c.split(sep, 1)[0]
    c = c.strip(" ,.")
    if len(c) > limit:
        c = c[:limit - 1].rstrip() + "…"
    return c


def _fmt_tuple(v) -> str:
    return ", ".join(f"{x:g}" if isinstance(x, float) else str(x) for x in v)


class SettingsWindow:
    def __init__(self, app):
        self.app = app
        self.win = None
        self.widgets: dict[str, int] = {}
        self._types: dict[str, type] = {}
        self._dirty = False

    def build(self) -> None:
        groups, comments = parse_config_groups()
        defaults = Config()
        cw = dpg.get_viewport_client_width()
        with dpg.window(label="설정 (config.py 모든 값)", width=600, height=720, show=False,
                        pos=(max(0, cw - 640), 40), no_collapse=True) as self.win:
            dpg.bind_item_theme(self.win, self.app.theme_opaque)
            with dpg.group(horizontal=True):
                b = dpg.add_button(label="적용", width=80, callback=lambda: self.apply())
                dpg.bind_item_theme(b, self.app.theme_go)
                dpg.add_button(label="현재 값 다시 읽기", callback=lambda: self.sync_from_sim(force=True))
                dpg.add_button(label="기본값으로", callback=lambda: self.load_values(Config()))
                dpg.add_button(label="닫기", callback=lambda: dpg.configure_item(self.win, show=False))
            dpg.add_text("* 표시 = 새로 시작할 때 적용 (격자 크기·용량·초기 구성). 시드·초기 개미 수는 탭의 "
                         "입력칸에도 옮겨지고, 격자 크기는 빈 맵에 쓰인다(프리셋·파일 맵은 맵 크기를 따름).",
                         color=(255, 200, 120), wrap=560)
            self.txt_msg = dpg.add_text("", color=(150, 220, 150), wrap=560)
            with dpg.child_window(width=-1, height=-1, border=False):
                for gname, names in groups:
                    with dpg.collapsing_header(label=f"{gname} ({len(names)})", default_open=False):
                        with dpg.table(header_row=False, policy=dpg.mvTable_SizingStretchProp,
                                       borders_innerH=False):
                            dpg.add_table_column(init_width_or_weight=1.25)
                            dpg.add_table_column(init_width_or_weight=1.0)
                            for name in names:
                                val = getattr(defaults, name)
                                self._types[name] = type(val)
                                star = " *" if name in RESTART_FIELDS else ""
                                com = comments.get(name, "")
                                lab = FIELD_LABELS.get(name) or short_label(com) or name
                                with dpg.table_row():
                                    # 한국어 설명이 이름, 식별자는 옆에 흐리게 (config.py·저장 파일과 맞춰 볼 수 있게)
                                    with dpg.group(horizontal=True, horizontal_spacing=6) as t:
                                        dpg.add_text(f"{lab}{star}")
                                        if lab != name:
                                            dpg.add_text(name, color=(140, 140, 140))
                                    with dpg.tooltip(t):
                                        dpg.add_text(f"{name}: {com}" if com else name, wrap=420)
                                        if name in RESTART_NOTES:
                                            dpg.add_text(RESTART_NOTES[name], color=(255, 200, 120), wrap=420)
                                    w = self._make_widget(name, val, "")
                                    self.widgets[name] = w
        self.sync_from_sim(force=True)

    def _make_widget(self, name: str, val, hint: str):
        if isinstance(val, bool):
            return dpg.add_checkbox(label=hint[:28] if hint else "", callback=self._mark)
        if isinstance(val, int):
            w = dpg.add_input_int(width=-1, step=0, callback=self._mark)
        elif isinstance(val, float):
            # double: input_float 는 float32 라 0.015 → 0.0149999996 으로 읽혀 "적용"만 눌러도 값이 바뀐다
            w = dpg.add_input_double(width=-1, step=0, format="%.6g", callback=self._mark)
        elif isinstance(val, tuple):
            w = dpg.add_input_text(width=-1, callback=self._mark, hint="쉼표로 구분")
        else:
            w = dpg.add_input_text(width=-1, callback=self._mark)
        self.app.track_input(w)
        return w

    def _mark(self, *a) -> None:
        self._dirty = True
        if self.win is not None:
            dpg.set_value(self.txt_msg, "바뀐 값이 있습니다 — '적용'을 누르세요")

    # ------------------------------------------------------------------
    def open(self) -> None:
        if self.win is None:
            self.build()
        self.sync_from_sim(force=True)
        dpg.configure_item(self.win, show=True)
        dpg.focus_item(self.win)

    def is_open(self) -> bool:
        return self.win is not None and bool(dpg.is_item_shown(self.win))

    def load_values(self, cfg: Config) -> None:
        if self.win is None:
            return
        for name, w in self.widgets.items():
            v = getattr(cfg, name)
            if isinstance(v, tuple):
                dpg.set_value(w, _fmt_tuple(v))
            elif isinstance(v, bool):
                dpg.set_value(w, bool(v))
            elif isinstance(v, int):
                dpg.set_value(w, int(v))
            elif isinstance(v, float):
                dpg.set_value(w, float(v))
            else:
                dpg.set_value(w, str(v))
        self._dirty = False

    def sync_from_sim(self, force: bool = False) -> None:
        """지금 시뮬레이션의 cfg(맵 설정이 덮어쓴 값 포함)로 위젯을 채운다."""
        if self.win is None or (self._dirty and not force):
            return
        sim = self.app.sim
        cfg = sim.cfg if sim is not None else self.app.base_cfg
        self.load_values(cfg)
        if force:
            dpg.set_value(self.txt_msg, "")

    def read_values(self) -> dict:
        out = {}
        for name, w in self.widgets.items():
            t = self._types[name]
            v = dpg.get_value(w)
            if t is tuple:
                parts = [p.strip() for p in str(v).replace(";", ",").split(",") if p.strip()]
                vals = []
                for p in parts:
                    try:
                        vals.append(float(p))
                    except ValueError:
                        pass
                out[name] = tuple(vals)
            else:
                out[name] = v
        return out

    def apply(self, values: dict | None = None) -> list[str]:
        """값을 적용한다. 바뀐 필드 이름 목록을 돌려준다."""
        app = self.app
        vals = values if values is not None else self.read_values()
        sim = app.sim
        cur = sim.cfg if sim is not None else app.base_cfg
        changed = []
        for name, v in vals.items():
            old = getattr(cur, name, None)
            if isinstance(old, tuple) and len(v) != len(old):
                continue                                    # 길이가 다른 튜플은 무시 (잘못된 입력)
            if not _same(old, v):
                changed.append(name)
        live = {k: vals[k] for k in changed if k not in RESTART_FIELDS}
        app.base_cfg.update({k: vals[k] for k in changed})
        if sim is not None and live:
            sim.cfg.update(live)
            sim.refresh_config()
            for k in ("rain_enabled", "season_enabled", "anteater_enabled", "rain_interval", "anteater_interval"):
                if k in live:
                    app.event_prefs[k] = getattr(sim.cfg, k)
            app.left.sync_from_sim()
        restart = [k for k in changed if k in RESTART_FIELDS]
        self._sync_tab_inputs(vals, restart)
        msg = f"적용: {len(live)}개" + (f" (새로 시작 시 적용: {', '.join(restart)})" if restart else "")
        if not changed:
            msg = "바뀐 값이 없습니다"
        if self.win is not None:
            dpg.set_value(self.txt_msg, msg)
        app.notify(msg)
        self._dirty = False
        return changed

    def _sync_tab_inputs(self, vals: dict, restart: list) -> None:
        """새로 시작할 때 쓰는 값 중 탭에 입력칸이 있는 것(시드·초기 개미 수)을 그 칸에도 넣는다.

        새로 시작은 탭 입력칸을 읽으므로, 여기서 옮기지 않으면 설정 창에서 바꾼 값이 무시된다.
        """
        app = self.app
        targets = {
            "seed": ("eco_seed", "battle_seed", ("challenge", "seed")),
            "initial_ants": ("eco_ants", ("challenge", "ants")),
        }
        for name in restart:
            for t in targets.get(name, ()):
                obj, attr = (getattr(app, t[0], None), t[1]) if isinstance(t, tuple) else (app, t)
                item = getattr(obj, attr, None) if obj is not None else None
                if item is None or not dpg.does_item_exist(item):
                    continue
                try:
                    dpg.set_value(item, int(vals[name]))
                except (TypeError, ValueError):
                    pass

    def update(self) -> None:
        pass
