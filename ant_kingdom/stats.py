"""통계 시계열(메모리 일정)과 이벤트 로그 (명세 9장 그래프, 계약서 4.6).

- `Stats.record(sim)` 은 `cfg.stats_interval`(100 tick)마다 호출된다.
- 점이 `max_points` 를 넘으면 이웃한 두 점씩 평균해 절반으로 줄이고 기록 간격을 2배로 한다.
- 순수 호스트 NumPy.
"""
from __future__ import annotations

import numpy as np

from .backend import to_numpy, xp
from .config import CASTE_KEYS, GENE_NAMES, N_GENES

_BASE_SERIES = ("pop_worker", "pop_soldier", "pop_scout", "pop_total", "storage", "income_rate")
_GROUPS = CASTE_KEYS + ("all",)


def _series_names() -> list[str]:
    names = list(_BASE_SERIES)
    for kind in ("gene_mean", "gene_std"):
        for g in GENE_NAMES:
            for c in _GROUPS:
                names.append(f"{kind}/{g}/{c}")
    return names


SERIES_NAMES = tuple(_series_names())
_INDEX = {n: i for i, n in enumerate(SERIES_NAMES)}


class Stats:
    def __init__(self, n_colonies: int = 1, max_points: int = 2048):
        self.n_colonies = int(n_colonies)
        self.max_points = int(max(16, max_points)) // 2 * 2
        S = len(SERIES_NAMES)
        self.ticks = np.zeros(self.max_points, dtype=np.float64)
        self.data = np.zeros((self.n_colonies, self.max_points, S), dtype=np.float32)
        self.n = 0                  # 기록된 점 수
        self.stride = 1             # 몇 번의 record 를 한 점으로 평균하는가
        self._acc = np.zeros((self.n_colonies, S), dtype=np.float64)
        self._acc_tick = 0.0
        self._acc_n = 0
        self._last_delivered = [0.0] * self.n_colonies
        self._last_tick = 0
        self._last_gene = np.zeros((self.n_colonies, 2, N_GENES, len(_GROUPS)), dtype=np.float32)
        self._gene_init = False
        self.markers: list[tuple[int, str]] = []
        self.max_markers = 512

    # ------------------------------------------------------------------
    def add_marker(self, tick: int, kind: str) -> None:
        self.markers.append((int(tick), str(kind)))
        if len(self.markers) > self.max_markers:
            del self.markers[: len(self.markers) - self.max_markers]

    def _row(self, sim, ci: int) -> np.ndarray:
        S = len(SERIES_NAMES)
        row = np.zeros(S, dtype=np.float64)
        col = sim.colonies[ci]
        row[0:3] = col.counts
        row[3] = float(col.counts.sum())
        row[4] = col.storage
        dt = max(1, sim.tick - self._last_tick)
        row[5] = (col.delivered_total - self._last_delivered[ci]) * (100.0 / dt)
        self._last_delivered[ci] = col.delivered_total
        # 유전자 평균·표준편차 (계급별 + 전체). 개체가 없는 그룹은 직전 값을 유지한다.
        A = sim.ants
        n = A.n_hi
        if not self._gene_init:
            for c in range(self.n_colonies):
                gm = sim.colonies[c].blueprint.gene_mean
                self._last_gene[c, 0, :, :3] = gm.T
                self._last_gene[c, 0, :, 3] = gm[0]
            self._gene_init = True
        last = self._last_gene[ci]
        if n > 0:
            m = A.alive[:n]
            if self.n_colonies > 1:
                m = m & (A.colony[:n] == ci)
            idx = xp.flatnonzero(m)
            if int(idx.size):
                g = to_numpy(A.genes[idx]).astype(np.float64)
                cs = to_numpy(A.caste[idx])
                for gi, key in enumerate(_GROUPS):
                    sub = g if key == "all" else g[cs == gi]
                    if sub.shape[0]:
                        last[0, :, gi] = sub.mean(axis=0)
                        last[1, :, gi] = sub.std(axis=0)
        k = len(_BASE_SERIES)
        row[k:k + N_GENES * len(_GROUPS)] = last[0].reshape(-1)
        row[k + N_GENES * len(_GROUPS):] = last[1].reshape(-1)
        return row

    def record(self, sim) -> None:
        for ci in range(self.n_colonies):
            self._acc[ci] += self._row(sim, ci)
        self._last_tick = sim.tick
        self._acc_tick += sim.tick
        self._acc_n += 1
        if self._acc_n < self.stride:
            return
        if self.n >= self.max_points:
            self._compact()
        i = self.n
        self.ticks[i] = self._acc_tick / self._acc_n
        self.data[:, i, :] = (self._acc / self._acc_n).astype(np.float32)
        self.n += 1
        self._acc[...] = 0
        self._acc_tick = 0.0
        self._acc_n = 0

    def _compact(self) -> None:
        """이웃한 두 점씩 평균해 절반으로. 기록 간격은 2배."""
        h = self.n // 2
        self.ticks[:h] = 0.5 * (self.ticks[0:2 * h:2] + self.ticks[1:2 * h:2])
        self.data[:, :h] = 0.5 * (self.data[:, 0:2 * h:2] + self.data[:, 1:2 * h:2])
        self.n = h
        self.stride *= 2

    def series(self, name: str, colony: int = 0) -> tuple[np.ndarray, np.ndarray]:
        """(ticks, values) 복사본. 모르는 이름이면 KeyError."""
        j = _INDEX[name]
        n = self.n
        return self.ticks[:n].copy(), self.data[int(colony), :n, j].astype(np.float64)

    # ------------------------------------------------------------------
    def get_state(self) -> dict:
        n = self.n
        return {
            "n": int(n), "stride": int(self.stride), "max_points": int(self.max_points),
            "acc_tick": float(self._acc_tick), "acc_n": int(self._acc_n),
            "last_delivered": [float(v) for v in self._last_delivered],
            "last_tick": int(self._last_tick), "gene_init": bool(self._gene_init),
            "markers": [[int(t), str(k)] for t, k in self.markers],
            "ticks": self.ticks[:n].copy(), "data": self.data[:, :n].copy(),
            "acc": self._acc.copy(), "last_gene": self._last_gene.copy(),
        }

    def set_state(self, d: dict) -> None:
        n = int(d["n"])
        self.n = n
        self.stride = int(d["stride"])
        self.ticks[:n] = np.asarray(d["ticks"])
        self.data[:, :n] = np.asarray(d["data"])
        self._acc[...] = np.asarray(d["acc"])
        self._last_gene[...] = np.asarray(d["last_gene"])
        self._acc_tick = float(d["acc_tick"])
        self._acc_n = int(d["acc_n"])
        self._last_delivered = [float(v) for v in d["last_delivered"]]
        self._last_tick = int(d["last_tick"])
        self._gene_init = bool(d["gene_init"])
        self.markers = [(int(t), str(k)) for t, k in d["markers"]]


class EventLog:
    """최근 사건 목록 (최대 max_entries 개). 항목: {"tick", "text", "x", "y", "kind", "colony"}."""

    def __init__(self, max_entries: int = 500):
        self.max_entries = int(max_entries)
        self.entries: list[dict] = []

    def add(self, tick: int, text: str, x=None, y=None, kind: str = "info", colony: int = -1) -> None:
        self.entries.append({
            "tick": int(tick), "text": str(text),
            "x": None if x is None else float(x), "y": None if y is None else float(y),
            "kind": str(kind), "colony": int(colony),
        })
        if len(self.entries) > self.max_entries:
            del self.entries[: len(self.entries) - self.max_entries]

    def get_state(self) -> list:
        return [dict(e) for e in self.entries]

    def set_state(self, entries: list) -> None:
        self.entries = [dict(e) for e in entries]
