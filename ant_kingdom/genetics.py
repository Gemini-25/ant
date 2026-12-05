"""유전자 정의·파생 능력치, 부모 선택(토너먼트), 교차, 돌연변이, 유전자 은행 (명세 5장).

- 유전자는 개미마다 실수 8개(`config.GENE_NAMES` 순서)이고 평생 변하지 않는다.
- 파생 능력치(속도, 체력, 공격력, tick당 소모 …) 공식은 `derive_stats` 한 곳에만 둔다
  (시뮬레이션·설계도 에디터·테스트 공용).
- 번식 관련 연산(알 하나의 유전자 8개)은 아주 작아서 호스트 NumPy 로 한다. 난수는 항상
  `sim.rng`(backend.Rng)에서만 뽑는다.
"""
from __future__ import annotations

import math

import numpy as np

from .backend import to_numpy, xp
from .config import (
    CASTE_ATTACK_MULT, CASTE_COST_MULT, CASTE_EGG_COST, CASTE_EXPLORE_ADD, CASTE_HP_MULT,
    CASTE_RANGE_MULT, CASTE_SPEED_MULT, G_AGGR, G_ANGLE, G_BODY, G_DEPOSIT, G_EXPLORE, G_RANGE,
    G_SENS, G_SPEED, GENE_DEFAULT, GENE_MAX, GENE_MIN, N_GENES,
)

GENE_MIN_NP = np.asarray(GENE_MIN, dtype=np.float32)
GENE_MAX_NP = np.asarray(GENE_MAX, dtype=np.float32)
GENE_DEFAULT_NP = np.asarray(GENE_DEFAULT, dtype=np.float32)
GENE_RANGE_NP = GENE_MAX_NP - GENE_MIN_NP

DEG2RAD = math.pi / 180.0


def _mod(a):
    """배열이 속한 모듈 (NumPy 배열·스칼라·리스트 → numpy, 그 외 → xp)."""
    if isinstance(a, (np.ndarray, np.generic, list, tuple, float, int)):
        return np
    return xp


def clip_genes(genes):
    """유전자를 허용 범위 안으로 자른다 (마지막 축 길이 8)."""
    m = _mod(genes)
    return m.clip(genes, m.asarray(GENE_MIN_NP), m.asarray(GENE_MAX_NP)).astype(m.float32)


def derive_stats(genes, caste, cfg) -> dict:
    """유전자(…, 8)와 계급으로 파생 능력치를 계산한다.

    반환 dict (모두 float32, 모양은 genes[..., 0] 과 같음):
      speed       이동 속도 (속도 유전자 × 계급 배수)
      max_hp      최대 체력 (기본 체력 × 체격 × 계급 배수)
      attack      공격력 (기본 공격 × 체격 × 계급 배수)
      cost        tick당 에너지 소모 (5장 식 × 계급 배수)
      sens_range  센서 거리 L (감지 거리 × 계급 배수)
      sens_angle  센서 각도 θ (라디안)
      p_rand      무작위 회전 확률 (base + k × 탐험; 정찰은 탐험 +0.4, 최대 1)
      deposit     분비량 유전자
      sensitivity 민감도 유전자
      aggression  공격성 유전자
      prod_cost   생산비(알 비용) = 계급 알 비용 × 체격
    """
    m = _mod(genes)
    f32 = m.float32
    g = m.asarray(genes, dtype=f32)
    c = m.asarray(caste).astype(m.intp)

    def tab(t):
        return m.asarray(t, dtype=f32)[c]

    speed_g = g[..., G_SPEED]
    body = g[..., G_BODY]
    dep = g[..., G_DEPOSIT]
    rng_g = g[..., G_RANGE]
    cost = (cfg.cost_c0 * body * (0.5 + 0.5 * speed_g * speed_g)
            + cfg.cost_c1 * dep + cfg.cost_c2 * rng_g / 6.0) * tab(CASTE_COST_MULT)
    expl = m.minimum(g[..., G_EXPLORE] + tab(CASTE_EXPLORE_ADD), 1.0)
    out = {
        "speed": speed_g * tab(CASTE_SPEED_MULT),
        "max_hp": cfg.base_hp * body * tab(CASTE_HP_MULT),
        "attack": cfg.base_attack * body * tab(CASTE_ATTACK_MULT),
        "cost": cost,
        "sens_range": rng_g * tab(CASTE_RANGE_MULT),
        "sens_angle": g[..., G_ANGLE] * DEG2RAD,
        "p_rand": cfg.rand_turn_base + cfg.rand_turn_expl * expl,
        "deposit": dep + 0.0,
        "sensitivity": g[..., G_SENS] + 0.0,
        "aggression": g[..., G_AGGR] + 0.0,
        "prod_cost": tab(CASTE_EGG_COST) * body,
    }
    return {k: m.asarray(v, dtype=f32) for k, v in out.items()}


# ---------------------------------------------------------------------------
# 초기 유전자·번식 (호스트 NumPy, 알 하나 = 유전자 8개)
# ---------------------------------------------------------------------------
def sample_genes(mean, std, n: int, rng) -> np.ndarray:
    """평균±표준편차 정규분포에서 n마리 유전자를 뽑아 범위로 자른다. (n, 8) float32 (호스트)."""
    mean = np.asarray(mean, dtype=np.float32).reshape(1, N_GENES)
    std = np.asarray(std, dtype=np.float32).reshape(1, N_GENES)
    if n <= 0:
        return np.zeros((0, N_GENES), dtype=np.float32)
    z = to_numpy(rng.normal((n, N_GENES))).astype(np.float32)
    return np.clip(mean + std * z, GENE_MIN_NP, GENE_MAX_NP).astype(np.float32)


def tournament(scores: np.ndarray, k: int, rng) -> int:
    """기여도 기준 토너먼트 선택: 후보 k개를 무작위(복원)로 뽑아 점수가 가장 높은 후보의 인덱스."""
    n = int(scores.shape[0])
    picks = to_numpy(rng.integers(0, n, max(1, int(k)))).astype(np.intp)
    return int(picks[int(np.argmax(scores[picks]))])


def crossover(pa: np.ndarray, pb: np.ndarray, rng) -> np.ndarray:
    """유전자마다 부모 중 하나를 무작위로 고른다."""
    mask = to_numpy(rng.random(N_GENES)) < 0.5
    return np.where(mask, pa, pb).astype(np.float32)


def mutate(genes: np.ndarray, cfg, rng) -> np.ndarray:
    """유전자마다 확률 mutation_rate 로 가우시안 잡음(σ = 범위 × mutation_sigma), 범위로 자름."""
    hit = to_numpy(rng.random(N_GENES)) < cfg.mutation_rate
    z = to_numpy(rng.normal(N_GENES)).astype(np.float32)
    out = genes + hit * z * (cfg.mutation_sigma * GENE_RANGE_NP)
    return np.clip(out, GENE_MIN_NP, GENE_MAX_NP).astype(np.float32)


# ---------------------------------------------------------------------------
# 유전자 은행: 계급별 기여도 상위 size 마리 (죽은 개미의 유전자)
# ---------------------------------------------------------------------------
def bank_insert(bank_genes: np.ndarray, bank_score: np.ndarray, n: int,
                genes: np.ndarray, scores: np.ndarray) -> int:
    """은행(한 계급분: genes (B, 8), score (B,), 채워진 수 n)에 후보를 넣고 새 n 을 돌려준다.

    기여도 0 이하는 넣지 않는다. 가득 차면 점수 상위 B 개만 남긴다(안정 정렬 → 결정적).
    """
    keep = scores > 0
    if not keep.any():
        return n
    genes = genes[keep]
    scores = scores[keep]
    cap = bank_score.shape[0]
    m = int(scores.shape[0])
    if n + m <= cap:
        bank_genes[n:n + m] = genes
        bank_score[n:n + m] = scores
        return n + m
    all_s = np.concatenate([bank_score[:n], scores.astype(bank_score.dtype)])
    all_g = np.concatenate([bank_genes[:n], genes.astype(bank_genes.dtype)])
    order = np.argsort(-all_s, kind="stable")[:cap]
    bank_genes[:] = all_g[order]
    bank_score[:] = all_s[order]
    return cap
