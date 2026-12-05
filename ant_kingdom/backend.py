"""배열 백엔드 스위치: xp = cupy | numpy.

- 기본은 CuPy 우선(NVIDIA GPU가 실제로 잡힐 때만), 실패하면 NumPy로 자동 전환한다.
- 환경변수 ``ANT_KINGDOM_BACKEND`` = ``auto`` | ``numpy`` | ``cupy`` 로 강제할 수 있다.
  (import 시점에 한 번 결정된다. ``__main__`` 은 다른 모듈을 import 하기 전에 이 값을 정한다.)
- 시뮬레이션 코드는 ``from .backend import xp`` 로 받아 NumPy 문법만 쓴다.
  백엔드마다 다른 부분(산포 덧셈, 난수 상태, 호스트 복사)은 여기 헬퍼로만 접근한다.
"""
from __future__ import annotations

import os

import numpy as np

_requested = os.environ.get("ANT_KINGDOM_BACKEND", "auto").strip().lower()

xp = np
BACKEND_NAME = "NumPy"
IS_GPU = False
BACKEND_NOTE = ""  # 자동 전환 사유 (UI 표시용)


def _try_cupy():
    try:
        import cupy as cp  # type: ignore

        if cp.cuda.runtime.getDeviceCount() < 1:
            return None, "GPU 없음"
        # 실제로 한 번 계산해 본다 (드라이버/런타임 문제를 여기서 잡는다)
        a = cp.arange(8, dtype=cp.float32)
        float((a * 2).sum())
        return cp, ""
    except Exception as e:  # ImportError, CUDA 런타임 오류 등
        return None, f"CuPy 사용 불가: {type(e).__name__}"


if _requested in ("auto", "cupy", "gpu"):
    _cp, BACKEND_NOTE = _try_cupy()
    if _cp is not None:
        xp = _cp
        BACKEND_NAME = "CuPy"
        IS_GPU = True
    elif _requested != "auto":
        BACKEND_NOTE = (BACKEND_NOTE or "CuPy 사용 불가") + " → NumPy로 전환"


# ---------------------------------------------------------------------------
# 호스트(CPU) 변환
# ---------------------------------------------------------------------------
def to_numpy(a) -> np.ndarray:
    """xp 배열을 NumPy 배열로 (CPU 백엔드면 그대로 반환, 복사 없음)."""
    if isinstance(a, np.ndarray):
        return a
    if IS_GPU:
        return xp.asnumpy(a)
    return np.asarray(a)


def to_float(a) -> float:
    return float(a)


def to_int(a) -> int:
    return int(a)


# ---------------------------------------------------------------------------
# 산포 덧셈 (중복 인덱스 누적)
# ---------------------------------------------------------------------------
if IS_GPU:
    import cupyx  # type: ignore

    def scatter_add(arr, idx, vals) -> None:
        """arr[idx] += vals (중복 인덱스도 모두 누적)."""
        cupyx.scatter_add(arr, idx, vals)
else:

    def scatter_add(arr, idx, vals) -> None:
        """arr[idx] += vals (중복 인덱스도 모두 누적)."""
        np.add.at(arr, idx, vals)


def bincount(idx, weights=None, minlength: int = 0):
    """xp.bincount 래퍼 (결과 dtype 은 백엔드 기본)."""
    return xp.bincount(idx, weights=weights, minlength=minlength)


# ---------------------------------------------------------------------------
# 난수: 시드 하나로 관리하는 생성기
# ---------------------------------------------------------------------------
class Rng:
    """시뮬레이션 전체가 공유하는 단일 난수 생성기.

    CPU 백엔드에서는 상태를 JSON으로 저장·복원할 수 있어 저장/되돌리기 뒤에도
    결과가 비트 단위로 같다. CuPy에서는 상태 저장이 안 되므로 재시드로 대체한다
    (명세: 재현성은 CPU 백엔드 기준).
    """

    def __init__(self, seed: int = 0):
        self.seed = int(seed)
        self._draws = 0
        if IS_GPU:
            self._g = xp.random.default_rng(self.seed)
        else:
            self._g = np.random.Generator(np.random.PCG64(self.seed))

    # -- 분포 -----------------------------------------------------------
    def random(self, size=None):
        """[0, 1) 균등, float32."""
        self._draws += 1
        return self._g.random(size, dtype=xp.float32)

    def uniform(self, lo, hi, size=None):
        return lo + (hi - lo) * self.random(size)

    def normal(self, size=None):
        """표준정규, float32."""
        self._draws += 1
        return self._g.standard_normal(size, dtype=xp.float32)

    def integers(self, lo, hi, size=None):
        """[lo, hi) 정수."""
        self._draws += 1
        return self._g.integers(lo, hi, size=size)

    # -- 스칼라 편의 (군집 수준의 드문 결정용. 개미별 루프에 쓰지 말 것) -----
    def rand_float(self) -> float:
        return float(self.random())

    def rand_int(self, lo: int, hi: int) -> int:
        return int(self.integers(lo, hi))

    # -- 상태 저장/복원 -------------------------------------------------
    def get_state(self) -> dict:
        if IS_GPU:
            return {"backend": "cupy", "seed": self.seed, "draws": self._draws}
        return {"backend": "numpy", "seed": self.seed, "draws": self._draws,
                "state": self._g.bit_generator.state}

    def set_state(self, st: dict) -> None:
        self.seed = int(st.get("seed", self.seed))
        self._draws = int(st.get("draws", 0))
        if IS_GPU or st.get("backend") != "numpy" or "state" not in st:
            # 정확한 복원 불가: (seed, draws)로 결정적인 재시드
            reseed = (self.seed * 1_000_003 + self._draws) % (2**63 - 1)
            if IS_GPU:
                self._g = xp.random.default_rng(reseed)
            else:
                self._g = np.random.Generator(np.random.PCG64(reseed))
        else:
            self._g.bit_generator.state = _fix_state(st["state"])


def _fix_state(state: dict) -> dict:
    """JSON 왕복 뒤에도 PCG64 상태 dict 형식을 유지한다."""
    out = dict(state)
    if "state" in out and isinstance(out["state"], dict):
        out["state"] = {k: int(v) for k, v in out["state"].items()}
    for k in ("has_uint32", "uinteger"):
        if k in out:
            out[k] = int(out[k])
    return out
