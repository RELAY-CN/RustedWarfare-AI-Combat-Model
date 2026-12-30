"""用当前战况、经济与地形驱动双港策略的三隐藏层网络。"""
import numpy as np

from tactical import AA, SILO_COST, unpack
from tactical_port import Squadron as PortSquadron

# 三层 tanh 网络：27 个归一化输入（含战况、威胁与地形），14 个行为旋钮。
SHAPES = ((27, 48), (48,), (48, 24), (24,), (24, 16), (16,), (16, 14), (14,))
SIZE = sum(int(np.prod(shape)) for shape in SHAPES)
# 各旋钮的 (基准, 幅度)，共同构成 [base, base+2*amp] 的可变区间。
KNOBS = {
    'wave': (6, 14),  # 进攻集结规模
    'guard': (2, 8),  # 驻防规模
    'factories': (3, 7),  # 生产建筑目标
    'tech': (2, 8),  # 升级时机
    'threshold': (2, 5),  # 矿点升级门槛
    'escort': (2, 3),  # 护航比
    'bomb': (0, 1.2),  # 轰炸比
    'aggression': (0.6, 0.7),  # 进攻阈值
    'defense': (0.5, 1.0),  # 防御倍率与回防强度
    'economy': (0.5, 0.8),  # 经济投入门槛
    'air': (0.5, 0.8),  # 空军规模偏好
    'silo': (2, 4),  # 核井上限
    'burst': (8, 4),  # 齐射弹药阈值
    'expand': (0.5, 0.8),  # 实验设施扩张门槛
}
BASE, SPAN = np.array(list(KNOBS.values())).T


def decode(weights):
    return unpack(weights, SHAPES)


class Squadron(PortSquadron):
    decode_weights = staticmethod(decode)

    def __init__(self, weights, **options):
        super().__init__(weights, **options)
        self.own_hp = 0
        self.smoothed = None

    def plan(self, features):
        w1, b1, w2, b2, w3, b3, w4, b4 = self.params
        h1 = np.tanh(features @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        h3 = np.tanh(h2 @ w3 + b3)
        return BASE + SPAN * (1 + np.tanh(h3 @ w4 + b4))

    def strategy(self, player, own, enemy, counts, wing, nearby, tick, advanced, mines):
        terrain = self.terrain
        geography = ([terrain.water, len(terrain.mines)/12, float(bool(terrain.docks))]
                     if terrain else [0, 0, 0])
        own_combat = [u for u in own if u['combat']]
        hp_own = sum(u['hp'] for u in own_combat)
        lost = max(0, self.own_hp - hp_own)
        self.own_hp = hp_own
        defense_built = sum(n for k, n in counts.items() if k.startswith(('c_turret', 'c_antiAir')))
        # 所有量归一化到大致 0..1，便于权重在演化初期就落在有效区。
        values = [
            min(1.0, tick/180000), min(2.0, player['credits']/8000), advanced/10, mines/12,
            len(wing)/24, len(own_combat)/30, len(nearby)/6,
            sum(u.get('airborne', False) for u in nearby)/4,
            sum(u['type'] in AA for u in nearby)/4,
            sum(u['building'] for u in nearby)/6,
            len(enemy)/10, sum(u.get('airborne', False) for u in enemy)/4,
            sum(u['type'] in AA for u in enemy)/4,
            (counts['airFactory'] + counts['landFactory'] + counts['seaFactory'])/8,
            defense_built/8, min(1.0, lost/1200), float(self.attack),
            sum(n for k, n in counts.items() if k in SILO_COST)/4,
            len(self.ports)/3, len([u for u in own if u['type']=='combatEngineer'])/3,
            min(1.0, (player.get('income') or 0)/80) if isinstance(player.get('income'), (int, float)) else 0.0,
            float(any(u['type'].startswith('experimental') for u in own)),
            float(not self.rich), float(terrain is not None),
        ]
        latest = self.plan(np.array(values + geography, dtype=float))
        # 平滑短期损失，避免在连续两次调度间反复切换生产目标。
        self.smoothed = latest if self.smoothed is None else .75 * self.smoothed + .25 * latest
        return self.smoothed
