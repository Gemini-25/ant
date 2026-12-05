"""전투: 적/위협 탐지, 접촉 판정, 피해, 여왕 공격, 도주, 영역 계산 (명세 7장, 계약서 6장).

탐지 방법
---------
1. 개미를 8×8 칸(coarse block)으로 세어 "주변 3×3 칸에 다른 군집 개미가 있는" 개미만 후보로 고른다.
2. 후보끼리만 군집별 "셀 → 슬롯" 격자에 기록하고, 감지 반경 원판 스텐실(거리 오름차순)로
   가장 가까운 적 슬롯을 찾는다.
모든 피해는 한 tick 안에서 모아서 한꺼번에 적용한다(동시 처리 → 군집 번호에 따른 유불리 없음).
"""
from __future__ import annotations

import numpy as np

from .backend import bincount, scatter_add, to_numpy, xp
from .config import ALERT, DEATH_COMBAT, FIGHT, FOOD, HOME, HUNGRY, RETURN, SEARCH

BLOCK = 8
K_NONE, K_ANT, K_PRED, K_QUEEN = 0, 1, 2, 3


class CombatGrid:
    """군집별 셀→슬롯 격자와 coarse block 도우미 (모두 매 tick 다시 만드는 파생 데이터)."""

    def __init__(self, world, n_colonies: int):
        self.C = int(n_colonies)
        self.BW = (world.W + BLOCK - 1) // BLOCK + 2      # 좌우 1칸 테두리
        self.BH = (world.H + BLOCK - 1) // BLOCK + 2
        self.NB = self.BW * self.BH
        self.grid = xp.zeros(self.C * world.plane, dtype=xp.int32)     # 슬롯 + 1 (0 = 없음)
        self._written = None


def _expire_alerts(sim) -> None:
    """위협이 alert_ticks 동안 감지되지 않은 경계 개미를 이전 상태로 돌린다."""
    A = sim.ants
    n = A.n_hi
    if n == 0:
        A.alert_possible = False
        return
    tick = sim.tick
    st = A.state[:n]
    special = (st >= ALERT) & A.alive[:n]
    if sim.tick % 32 == 0 and not bool(special.any()):
        A.alert_possible = False
        return
    exp = special & (st == ALERT) & ((tick - A.threat_t[:n]) > sim.cfg.alert_ticks)
    idx = xp.flatnonzero(exp)
    if int(idx.size):
        A.state[idx] = A.prev_state[idx]
        A.search_start_t[idx] = tick


def sense_threats(sim) -> None:
    """3. 적/위협 탐지: 이번 tick 의 위협 정보(A._tk, _tang, _tdist, _tslot, thr_idx)를 채우고 경계 전환."""
    A = sim.ants
    n = A.n_hi
    A.thr_idx = None
    C = len(sim.colonies)
    ev = sim.events
    has_pred = ev.n_pred_alive > 0
    if n == 0 or (C < 2 and not has_pred):
        if A.alert_possible:
            A._tk[:n].fill(0)
            _expire_alerts(sim)
        return
    cfg = sim.cfg
    world = sim.world
    tick = sim.tick
    x = A.pos[:n, 0]
    y = A.pos[:n, 1]
    alive = A.alive[:n]
    st = A.state[:n]
    tk = A._tk[:n]
    tk.fill(0)
    tang = A._tang[:n]
    tdist = A._tdist[:n]
    tslot = A._tslot[:n]

    # --- 포식자 (우선순위 가장 낮음: 먼저 기록하고 뒤에서 덮어쓴다) --------------------
    if has_pred:
        r2 = float(cfg.anteater_alert_radius) ** 2
        for p in range(ev.P):
            if not ev.pred_alive[p]:
                continue
            dx = float(ev.pred_pos[p, 0]) - x
            dy = float(ev.pred_pos[p, 1]) - y
            d2 = dx * dx + dy * dy
            idx = xp.flatnonzero((d2 <= r2) & alive)
            if int(idx.size):
                tk[idx] = K_PRED
                tang[idx] = xp.arctan2(dy[idx], dx[idx])
                tdist[idx] = xp.sqrt(d2[idx])
                tslot[idx] = p

    if C >= 2:
        colony = A.colony[:n]
        # --- 적 둥지(여왕) ---------------------------------------------------------------
        # 전투 중인 개미와 병정은 둥지가 보이는 거리(둥지 반경 + 감지 반경)부터, 나머지는 둥지 반경
        # 안에 들어왔을 때 여왕을 표적으로 삼는다(싸울지는 resolve 에서 접촉 판정과 같은 확률로 정함).
        rq2 = float(cfg.nest_radius + cfg.detect_radius) ** 2
        rn2 = float(cfg.nest_radius) ** 2
        fighting = st == FIGHT
        ready = A.no_fight_until[:n] <= tick
        soldier = A.is_soldier[:n]
        for c, col in enumerate(sim.colonies):
            if not col.queen_alive:
                continue
            dx = col.nest[0] - x
            dy = col.nest[1] - y
            d2 = dx * dx + dy * dy
            seen = d2 <= rq2
            m = seen & (fighting | (ready & (soldier | (d2 <= rn2)))) & alive & (colony != c)
            idx = xp.flatnonzero(m)
            if int(idx.size):
                tk[idx] = K_QUEEN
                tang[idx] = xp.arctan2(dy[idx], dx[idx])
                tdist[idx] = xp.sqrt(d2[idx])
                tslot[idx] = c

        # --- 적 개미: coarse block 으로 후보를 추린 뒤 스텐실 탐색 --------------------------
        G = sim._cgrid
        BW, NB = G.BW, G.NB
        bx = (x * (1.0 / BLOCK)).astype(xp.intp)
        by = (y * (1.0 / BLOCK)).astype(xp.intp)
        blk = (by + 1) * BW + (bx + 1)
        ci = colony.astype(xp.intp)
        key = xp.where(alive, ci * NB + blk, C * NB)
        cnt = bincount(key, minlength=C * NB + 1)[:C * NB].reshape(C, G.BH, BW)
        total = cnt.sum(axis=0)
        enemy = total[None, :, :] - cnt                              # 군집별: 그 칸의 다른 군집 개미 수
        e = enemy > 0
        near = e.copy()                                              # 3×3 팽창
        near[:, 1:, :] |= e[:, :-1, :]
        near[:, :-1, :] |= e[:, 1:, :]
        nh = near.copy()
        nh[:, :, 1:] |= near[:, :, :-1]
        nh[:, :, :-1] |= near[:, :, 1:]
        cand = nh.reshape(-1).take(xp.minimum(key, C * NB - 1)) & alive
        idx = xp.flatnonzero(cand)
        if int(idx.size):
            plane = world.plane
            grid = G.grid
            pcs = A.pcell[idx]
            cc = ci[idx]
            gcell = cc * plane + pcs
            grid[gcell] = (idx + 1).astype(xp.int32)
            off = world.disc_off
            if C == 2:
                vals = grid.take(((1 - cc) * plane + pcs)[:, None] + off[None, :])
                j = (vals > 0).argmax(axis=1)
                es = vals[xp.arange(int(idx.size)), j].astype(xp.intp) - 1
            else:
                es = xp.full(int(idx.size), -1, dtype=xp.intp)
                bestj = xp.full(int(idx.size), 1 << 30, dtype=xp.intp)
                ar = xp.arange(int(idx.size))
                for k in range(1, C):
                    ec = (cc + k) % C
                    vals = grid.take((ec * plane + pcs)[:, None] + off[None, :])
                    j = (vals > 0).argmax(axis=1)
                    s_k = vals[ar, j].astype(xp.intp) - 1
                    better = (s_k >= 0) & (j < bestj)
                    es = xp.where(better, s_k, es)
                    bestj = xp.where(better, j, bestj)
            grid[gcell] = 0                                          # 격자 원상 복구
            found = es >= 0
            if bool(found.any()):
                fi = idx[found]
                fe = es[found]
                dx = A.pos[fe, 0] - x[fi]
                dy = A.pos[fe, 1] - y[fi]
                d2 = dx * dx + dy * dy
                ok = d2 <= float(cfg.detect_radius) ** 2 + 2.0       # 셀 단위 탐색의 오차 여유
                fi = fi[ok]
                tk[fi] = K_ANT
                tang[fi] = xp.arctan2(dy[ok], dx[ok])
                tdist[fi] = xp.sqrt(d2[ok])
                tslot[fi] = fe[ok]

    # --- 경계 전환 -------------------------------------------------------------------
    idx = xp.flatnonzero(tk)
    A.thr_idx = idx
    if int(idx.size):
        s = st[idx]
        k = tk[idx]
        threat = k != K_QUEEN
        to_alert = (s <= HUNGRY) & threat
        ia = idx[to_alert]
        if int(ia.size):
            A.prev_state[ia] = s[to_alert]
            A.state[ia] = ALERT
            r = sim.rng.random(int(ia.size))
            brave = A.is_soldier[ia] | (r < A.aggression[ia])
            nf = A.no_fight_until[ia]
            A.no_fight_until[ia] = xp.where(nf > tick, nf, xp.where(brave, 0, tick + int(cfg.alert_ticks)))
        A.threat_t[idx[threat]] = tick
        A.alert_possible = True
    if A.alert_possible:
        _expire_alerts(sim)


def resolve(sim) -> None:
    """6. 전투: 접촉 판정 → 전투/도망 결정 → 피해(개미·포식자·여왕) → 사망·도주·전투 종료."""
    A = sim.ants
    n = A.n_hi
    if n == 0 or not A.alert_possible:
        return
    cfg = sim.cfg
    tick = sim.tick
    rng = sim.rng
    ev = sim.events
    C = len(sim.colonies)
    idx = A.thr_idx
    tk = A._tk[:n]
    if idx is not None and int(idx.size):
        alive_i = A.alive[idx]
        if not bool(alive_i.all()):
            idx = idx[alive_i]
    if idx is not None and int(idx.size):
        k = tk[idx].astype(xp.intp)
        ts = A._tslot[idx]
        px = A.pos[idx, 0]
        py = A.pos[idx, 1]
        # 표적 좌표 (이동 뒤 기준)
        is_ant = k == K_ANT
        ant_slot = xp.where(is_ant, ts, 0)
        tx = A.pos[ant_slot, 0]
        ty = A.pos[ant_slot, 1]
        valid = xp.where(is_ant, A.alive[ant_slot], True)
        if bool((k == K_PRED).any()):
            pp = xp.asarray(ev.pred_pos)
            m = k == K_PRED
            pi = xp.where(m, ts, 0)
            tx = xp.where(m, pp[pi, 0], tx)
            ty = xp.where(m, pp[pi, 1], ty)
        if C >= 2 and bool((k == K_QUEEN).any()):
            nests = xp.asarray(sim.world.nests, dtype=xp.float32)
            m = k == K_QUEEN
            qi = xp.where(m, ts, 0)
            tx = xp.where(m, nests[qi, 0], tx)
            ty = xp.where(m, nests[qi, 1], ty)
        d2 = (tx - px) ** 2 + (ty - py) ** 2
        reach = sim._contact_r.take(k)
        contact = (d2 <= reach * reach) & valid

        # --- 전투/도망 결정: 접촉했고 아직 전투 중이 아니며 도망 유지 시간이 지난 개미 ----------
        s = A.state[idx]
        can = contact & (s != FIGHT) & (A.no_fight_until[idx] <= tick)
        ic = idx[can]
        if int(ic.size):
            aggr = A.aggression[ic]
            p = xp.where(A.is_soldier[ic], xp.maximum(aggr, xp.float32(cfg.soldier_fight_min)), aggr)
            fight = rng.random(int(ic.size)) < p
            sc = s[can]
            fi = ic[fight]
            A.prev_state[fi] = xp.where(sc[fight] <= HUNGRY, sc[fight], A.prev_state[fi])
            A.state[fi] = FIGHT
            fl = ic[~fight]
            A.no_fight_until[fl] = tick + int(cfg.flee_ticks)          # 도망 결정 유지
            if not sim._first_contact and int(fi.size):
                sim._first_contact = True
                if C >= 2:
                    j = int(fi[0])
                    sim.log.add(tick, "첫 교전이 벌어졌습니다", x=float(A.pos[j, 0]), y=float(A.pos[j, 1]),
                                kind="battle")

        # --- 공격: 전투 상태이고 접촉 중 ---------------------------------------------------
        att = contact & (A.state[idx] == FIGHT)
        ia = idx[att]
        if int(ia.size):
            ka = k[att]
            ta = ts[att]
            dmg = A.attack[ia] * (0.8 + 0.4 * rng.random(int(ia.size)))
            m1 = ka == K_ANT
            if bool(m1.any()):
                victims = ta[m1]
                scatter_add(A._dmg, victims, dmg[m1])
                A._last_att[victims] = ia[m1]
                uv = xp.unique(victims)
                A.hp[uv] -= A._dmg[uv]
                A._dmg[uv] = 0
                dead = uv[(A.hp[uv] <= 0) & A.alive[uv]]
                if int(dead.size):
                    killers = A._last_att[dead]
                    scatter_add(A.contribution, killers, xp.full(int(dead.size), cfg.contrib_kill, dtype=xp.float32))
                    per = to_numpy(bincount(A.colony[killers].astype(xp.intp), minlength=C))
                    for c in range(C):
                        sim.colonies[c].kills += int(per[c])
                    sim.kill_ants(dead, DEATH_COMBAT)
            m2 = ka == K_PRED
            if bool(m2.any()):
                d2p = dmg[m2]
                per = to_numpy(bincount(ta[m2], weights=d2p, minlength=ev.P))
                ev.pred_damage += per.astype(np.float32)
                A.contribution[ia[m2]] += d2p * xp.float32(cfg.contrib_predator_dmg)
            m3 = ka == K_QUEEN
            if C >= 2 and bool(m3.any()):
                per = to_numpy(bincount(ta[m3], weights=dmg[m3], minlength=C))
                for c in range(C):
                    if per[c] > 0:
                        sim._damage_queen(c, float(per[c]))

    # --- 도주: 체력 30% 밑이고 공격성 0.5 미만 → 전투를 포기하고 귀환 --------------------------
    st = A.state[:n]
    fighters = xp.flatnonzero((st == FIGHT) & A.alive[:n])
    if int(fighters.size):
        hp = A.hp[fighters]
        flee = (hp < cfg.flee_hp_frac * A.max_hp[fighters]) & (A.aggression[fighters] < cfg.flee_aggr)
        # 표적이 사라진 전투 개미 → 먹이를 들고 있으면 귀환, 아니면 탐색
        lost = tk[fighters] == K_NONE
        fl = fighters[flee]
        if int(fl.size):
            A.state[fl] = HUNGRY
            A.prev_state[fl] = HUNGRY
            A.no_fight_until[fl] = tick + int(cfg.alert_ticks)
        lo = fighters[lost & ~flee]
        if int(lo.size):
            A.state[lo] = xp.where(A.carrying[lo] > 0, xp.int8(RETURN), xp.int8(SEARCH))
            A.search_start_t[lo] = tick


def nest_threat_counts(sim) -> list[float]:
    """군집별: 둥지 반경 cfg.threat_nest_radius 안의 적 개미 + 포식자 수 (위협 수준 T 의 표본)."""
    A = sim.ants
    n = A.n_hi
    cfg = sim.cfg
    C = len(sim.colonies)
    ev = sim.events
    r2 = float(cfg.threat_nest_radius) ** 2
    out = []
    for c, col in enumerate(sim.colonies):
        cnt = 0.0
        if C >= 2 and n > 0:
            dx = A.pos[:n, 0] - col.nest[0]
            dy = A.pos[:n, 1] - col.nest[1]
            m = (dx * dx + dy * dy <= r2) & A.alive[:n] & (A.colony[:n] != c)
            cnt += float(xp.count_nonzero(m))
        if ev.n_pred_alive > 0:
            for p in range(ev.P):
                if ev.pred_alive[p]:
                    ddx = float(ev.pred_pos[p, 0]) - col.nest[0]
                    ddy = float(ev.pred_pos[p, 1]) - col.nest[1]
                    if ddx * ddx + ddy * ddy <= r2:
                        cnt += 1.0
        out.append(cnt)
    return out


def territory(world, cfg):
    """영역: 셀마다 군집별 HOME+FOOD 합이 가장 큰 군집 번호 (합이 territory_min 미만이면 −1). int8 (H, W)."""
    ph = world.phero
    s = ph[:, FOOD] + ph[:, HOME]                    # (C, H, W)
    if world.C == 1:
        return xp.where(s[0] >= cfg.territory_min, 0, -1).astype(xp.int8)
    best = s.argmax(axis=0).astype(xp.int8)
    return xp.where(s.max(axis=0) >= cfg.territory_min, best, xp.int8(-1)).astype(xp.int8)
