"""기본 파라미터 (명세 11장).

모든 조정 가능한 값은 여기 `Config` 한 곳에 모은다. 시뮬레이션·UI·테스트는
`Config()` 인스턴스를 받아 쓰고, 설정 패널은 이 필드를 직접 바꾼다.
명세 표에 없는 값(튜닝용)은 아래쪽 "명세 밖 세부값" 구역에 모으고 README "가정"에 적는다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

# ---------------------------------------------------------------------------
# 열거 상수 (모듈 전역에서 공유)
# ---------------------------------------------------------------------------
# 지형
EMPTY, WALL, WATER, MUD = 0, 1, 2, 3
# 페로몬 종류 (phero[colony, kind, y, x])
FOOD, HOME, ALARM = 0, 1, 2
# 개미 상태
SEARCH, RETURN, HUNGRY, ALERT, FIGHT = 0, 1, 2, 3, 4
STATE_NAMES = ("탐색", "귀환", "배고픔", "경계", "전투")
# 계급
WORKER, SOLDIER, SCOUT = 0, 1, 2
CASTE_KEYS = ("worker", "soldier", "scout")
CASTE_NAMES = ("일개미", "병정", "정찰")
# 사인
DEATH_NONE, DEATH_STARVE, DEATH_AGE, DEATH_COMBAT, DEATH_PREDATOR = 0, 1, 2, 3, 4
DEATH_NAMES = ("", "굶주림", "수명", "전투", "포식자")
# 계절
SEASON_NAMES = ("봄", "여름", "가을", "겨울")

# ---------------------------------------------------------------------------
# 유전자 8개 (명세 5장). genes[:, i] 의 i 가 아래 순서다.
# ---------------------------------------------------------------------------
GENE_NAMES = (
    "speed", "sensitivity", "exploration", "deposit",
    "sensor_range", "sensor_angle", "body", "aggression",
)
GENE_LABELS = ("속도", "민감도", "탐험", "분비량", "감지 거리", "감지 각도", "체격", "공격성")
G_SPEED, G_SENS, G_EXPLORE, G_DEPOSIT, G_RANGE, G_ANGLE, G_BODY, G_AGGR = range(8)
N_GENES = 8
#            speed  sens  expl  depo  range angle body aggr
GENE_MIN = (0.5, 0.0, 0.0, 0.2, 3.0, 15.0, 0.5, 0.0)
GENE_MAX = (2.0, 1.0, 1.0, 2.0, 12.0, 70.0, 2.0, 1.0)
GENE_DEFAULT = (1.0, 0.6, 0.2, 1.0, 6.0, 35.0, 1.0, 0.3)

# ---------------------------------------------------------------------------
# 계급 보정 (명세 6장). 인덱스 = WORKER, SOLDIER, SCOUT
# ---------------------------------------------------------------------------
CASTE_HP_MULT = (1.0, 3.0, 0.7)
CASTE_ATTACK_MULT = (1.0, 3.0, 1.0)
CASTE_SPEED_MULT = (1.0, 0.8, 1.3)
CASTE_COST_MULT = (1.0, 2.0, 1.0)        # 에너지 소모 배수
CASTE_RANGE_MULT = (1.0, 1.0, 1.5)       # 감지 거리 배수
CASTE_EXPLORE_ADD = (0.0, 0.0, 0.4)      # 탐험 가산 (최대 1)
CASTE_EGG_COST = (5.0, 10.0, 4.0)        # 알 비용 (× body)
SCOUT_DISCOVERY_DEPOSIT_MULT = 2.0       # 정찰: 발견 후 귀환 때 FOOD 분비 ×2


@dataclass
class Config:
    # ---- 격자·시간 -------------------------------------------------------
    width: int = 512                 # 격자 가로 (128~1024)
    height: int = 384                # 격자 세로
    base_tps: int = 30               # 1배속 tick/초
    max_ants: int = 40000            # 개미 배열 최대 용량 (미리 할당)
    seed: int = 1                    # 난수 시드 (하나로 전체 관리)

    # ---- 군집·번식 -------------------------------------------------------
    initial_ants: int = 300          # 생태계 초기 개미 수 (10~5000)
    initial_food: float = 20.0       # 생태계 초기 저장고 먹이 (명세 밖)
    pop_cap: int = 3000              # 군집 인구 상한 (알 포함)
    egg_interval: int = 5            # 산란 간격 (tick)
    hatch_time: int = 300            # 부화 시간 (tick)
    lifespan: int = 12000            # 수명 (tick)
    lifespan_jitter: float = 0.2     # 수명 ±20%
    energy_max: float = 100.0        # 에너지 최대치
    hungry_frac: float = 0.3         # 배고픔 기준 (에너지 비율)
    food_energy: float = 50.0        # 먹이 1 단위의 에너지
    cost_c0: float = 0.015           # 유지비 계수 c0 (기본 대사)
    cost_c1: float = 0.003           # 유지비 계수 c1 (체격)
    cost_c2: float = 0.002           # 유지비 계수 c2 (속도²·체격)

    # ---- 페로몬 ----------------------------------------------------------
    evap_food: float = 0.003         # FOOD 페로몬 증발률 (tick당)
    evap_home: float = 0.002         # HOME 페로몬 증발률 (tick당)
    evap_alarm: float = 0.02         # ALARM 페로몬 증발률 (tick당)
    diffusion: float = 0.1           # 페로몬 확산률
    phero_cap: float = 10.0          # 셀당 페로몬 상한
    deposit_d0: float = 1.0          # 페로몬 분비 기본량 D0
    deposit_tau: float = 200.0       # 명세 11장 300 → 200 (튜닝 기록: 평지 경로 형성 20/20 시드)

    # ---- 센서·이동 -------------------------------------------------------
    max_turn_deg: float = 25.0       # tick당 최대 회전
    rand_turn_base: float = 0.02     # 무작위 회전 확률 = base + k × 탐험
    rand_turn_expl: float = 0.3      # 무작위 회전 확률의 탐험 계수 k
    rand_turn_deg: float = 45.0      # 무작위 회전 각도 ±
    detect_radius: float = 5.0       # 먹이·둥지 감지 반경
    nest_radius: float = 6.0         # 둥지 반지름 (셀)
    mud_speed: float = 0.5           # 진흙 속도 배수

    # ---- 먹이 ------------------------------------------------------------
    food_src_radius: int = 5         # 재생성 먹이원 반지름
    food_src_amount: float = 30.0    # 재생성 먹이원 셀당 양
    food_cell_max: float = 50.0      # 셀당 최대
    food_regen: bool = True          # 먹이원이 바닥나면 새로 생김
    lost_ticks: int = 3000           # 길 잃음 기준 (탐색 지속 tick)
    corpse_food: float = 0.5         # 시체가 남기는 먹이 (들고 있던 먹이는 따로 더해진다)

    # ---- 유전·진화 -------------------------------------------------------
    evolution: bool = True           # False = "진화 끄기": 모두 같은 유전자, 돌연변이 0
    mutation_rate: float = 0.1       # 돌연변이 확률
    mutation_sigma: float = 0.05     # 범위 대비
    tournament_k: int = 5            # 토너먼트 선택 후보 수
    gene_bank_size: int = 256        # 유전자 은행 크기 (계급별)
    contrib_decay: float = 0.9995    # 기여도·유전자 은행 점수 감쇠 (tick마다 곱함)
    contrib_deliver: float = 1.0     # 먹이 1 단위 전달
    contrib_kill: float = 0.5        # 적 개미 처치
    contrib_predator_dmg: float = 0.05   # 포식자 피해 1당
    contrib_discovery: float = 2.0   # 새 먹이원 첫 발견
    discovery_threshold: float = 0.1     # 그 셀 FOOD 페로몬이 이 값 미만이면 "첫 발견"

    # ---- 계급 ------------------------------------------------------------
    caste_w: tuple = (2.0, 0.0, 3.0, 0.0, 2.0)   # w1~w5
    caste_window: int = 1000         # T, S 계산 구간 (tick)
    threat_nest_radius: float = 40.0     # 둥지 주변 위협 감지 반경

    # ---- 전투 ------------------------------------------------------------
    contact_radius: float = 1.5      # 전투 접촉 반경
    base_hp: float = 10.0            # 기본 체력
    base_attack: float = 1.0         # 기본 공격력
    queen_hp: float = 200.0          # 여왕 체력
    flee_hp_frac: float = 0.3        # 체력 30% 밑 + 공격성 0.5 미만이면 도주
    flee_aggr: float = 0.5           # 공격성이 이 값 미만이면 체력이 낮을 때 도망
    alert_ticks: int = 300           # 위협이 사라진 뒤 경계 유지 시간
    battle_budget: float = 500.0     # 대전 설계도 예산
    battle_time_limit: int = 60000   # 대전 제한 시간 (tick)
    territory_min: float = 0.05      # HOME+FOOD 합이 이 값 미만이면 중립

    # ---- 환경 이벤트 -----------------------------------------------------
    rain_enabled: bool = False       # 자동 비
    rain_interval: int = 20000       # 자동 비 평균 간격 (tick)
    rain_duration: int = 1500        # 비 지속 시간 (tick)
    rain_evap_mult: float = 10.0     # 비 올 때 증발 배수
    rain_puddles_min: int = 3        # 비가 만드는 물웅덩이 최소 개수
    rain_puddles_max: int = 6        # 비가 만드는 물웅덩이 최대 개수
    puddle_r_min: int = 5            # 물웅덩이 반지름 최소
    puddle_r_max: int = 15           # 물웅덩이 반지름 최대
    puddle_dry_ticks: int = 3000     # 물웅덩이가 마르는 시간 (tick)
    season_enabled: bool = False     # 계절 순환
    season_length: int = 15000       # 계절 길이 (tick)
    season_regen: tuple = (1.0, 1.5, 0.7, 0.1)   # 봄·여름·가을·겨울 먹이 재생성량 배수
    winter_cost_mult: float = 0.7    # 겨울 유지비 배수
    anteater_enabled: bool = False   # 자동 개미핥기
    anteater_interval: int = 25000   # 자동 등장 평균 간격 (tick)
    anteater_speed: float = 0.5      # 개미핥기 속도
    anteater_radius: float = 4.0     # 개미핥기 반경
    anteater_eat_prob: float = 0.05  # 개미핥기 포식 확률 (tick당, 반경 안 개미마다)
    anteater_hp: float = 150.0       # 개미핥기 체력
    anteater_stay: int = 2000        # 개미핥기 머무는 시간 (tick)
    anteater_alert_radius: float = 10.0  # 개미핥기 경보 반경
    density_cell: int = 8            # 밀도 추적 칸 크기

    # ---- 저장·스냅샷 -----------------------------------------------------
    snapshot_interval: int = 5000    # 자동 스냅샷 간격 (tick, 0 = 끔)
    snapshot_keep: int = 10          # 자동 스냅샷 보관 개수
    stats_interval: int = 100        # 그래프 기록 간격

    # ---- 도전 과제 -------------------------------------------------------
    path_window: int = 100           # 경로 안정: 최근 운반 횟수
    path_ratio: float = 1.3          # 경로 안정: 이론 최단 왕복 대비 배수
    mud_cost: float = 2.0            # 다익스트라 진흙 비용
    bridge_window: int = 1000        # 이중 다리 이동평균 구간 (tick)
    bridge_success: float = 0.8      # 이중 다리 성공 기준 (짧은 다리 비율)

    # ---- 명세 밖 세부값 (튜닝용, README "가정"에 기록) --------------------
    turn_gain: float = 12.0          # 회전(rad) = 민감도 × 값 차이 × turn_gain, 최대 max_turn
    regen_delay: int = 300           # 먹이원 고갈 → 새 먹이원 등장까지 지연 (tick)
    regen_dist_min: float = 0.0      # 새 먹이원이 둥지에서 떨어지는 최소 거리 (프리셋 "황무지"용)
    regen_dist_max: float = 1.0e9    # 최대 거리 (프리셋 "풍족한 땅"용)
    pickup_min: float = 0.25         # 이 양 이상 있는 셀에서만 먹이를 집음
    alarm_deposit: float = 1.0       # ALARM 분비 D0
    alarm_tau: float = 30.0          # ALARM 분비 감쇠 (위협 마지막 감지 뒤 경과 시간 기준)
    alarm_norm: float = 300.0        # 위협 수준 T 정규화: 평균 ALARM 총량 기준
    threat_norm: float = 3.0         # 위협 수준 T 정규화: 둥지 주변 평균 위협 개체 수 기준
    tie_steer: bool = True           # 가운데와 한쪽 센서가 같은 최댓값이면 그 사이 방향으로 돈다 (고원 가장자리·벽 회피)
    stagger_start: bool = True       # 초기 개미의 탐색 경과 시간을 U(0, lost_ticks) 로 흩어 놓는다
    nest_turnaround: bool = True     # 둥지에 막 들어온 개미는 상태와 무관하게 180° 돌아 나간다 (False: 귀환 개미만)
    alarm_follow_min: float = 0.05   # 병정: 센서의 ALARM 이 이 값 이상이면 ALARM 을 우선 따라감
    raid_follow_min: float = 0.02    # 습격 병정: 적 페로몬이 이 값 이상 감지되면 그것을 따라감
    soldier_fight_min: float = 0.8   # 병정이 접촉 시 전투를 택할 최소 확률 (max(공격성, 이 값))
    flee_ticks: int = 20             # 전투를 피한 개미가 다시 판정하지 않고 도망치는 시간 (tick)
    cast_ticks: int = 150            # 먹이를 집은 뒤 이 시간 안에 HOME 을 못 느끼면 맴돌며 찾는다 (0 = 끔)
    cast_min: float = 0.05           # "HOME 을 못 느낀다"의 기준 (세 센서 최댓값)
    cast_turn_deg: float = 60.0      # 맴돌 때 tick당 무작위 회전 ±
    rand_turn_add: bool = False      # True: 무작위 회전을 페로몬 조향에 더한다 / False: 그 tick 은 페로몬 대신 무작위 회전
    sensor_blur: int = 0             # 센서가 읽는 범위: 0 = 그 셀, 1 = 십자 5칸 평균, 2 = 3×3 평균
    raid_out_bias: float = 2.0       # 습격 병정이 적 페로몬을 못 찾았을 때 자기 둥지 반대쪽 센서에 더하는 값 (0 = 끔)
    #                                  (0 이면 습격대가 자기 둥지 둘레만 맴돌아 적 둥지를 거의 못 찾는다 — 튜닝 기록)
    egg_reserve: float = 0.0         # 산란 비축분: 살아 있는 개미 1마리당 이만큼은 저장고에 남기고 그 위로만 알을 낳는다
    #                                  (기본 0 = 명세 5장 그대로 "알 비용 이상이면 산란". 1 로 두었던 까닭인 척박 맵 멸종은
    #                                   시체 먹이 순환(corpse_trail)이 원인이었고, 0 이어도 빈 맵·황무지가 6만 tick 생존 — 튜닝 기록)
    corpse_trail: float = 0.0        # 먹이원 밖 시체 먹이를 집어 귀환할 때 FOOD 분비 배수 (1 = 먹이원과 같음)
    #                                  (1 이면 흩어진 시체로 가는 헛길이 먹이원 길을 덮어, 먹이원이 가득한데도 빈 맵·황무지
    #                                   군집이 2~6만 tick 에 멸종 — 튜닝 기록. 시체 먹이를 집는 것 자체와 발견 보너스 제외는 그대로)

    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        d = asdict(self)
        for k, v in d.items():
            if isinstance(v, tuple):
                d[k] = list(v)
        return d

    @classmethod
    def from_dict(cls, d: dict | None) -> "Config":
        cfg = cls()
        cfg.update(d or {})
        return cfg

    def update(self, d: dict) -> "Config":
        """알려진 필드만 덮어쓴다 (모르는 키는 무시). tuple 필드는 tuple로 되돌린다."""
        known = {f.name: f for f in fields(self)}
        for k, v in d.items():
            if k not in known:
                continue
            cur = getattr(self, k)
            if isinstance(cur, tuple):
                v = tuple(v)
            elif isinstance(cur, bool):
                v = bool(v)
            elif isinstance(cur, int) and not isinstance(v, bool):
                v = int(v)
            elif isinstance(cur, float):
                v = float(v)
            setattr(self, k, v)
        return self

    def copy(self) -> "Config":
        return Config.from_dict(self.to_dict())
