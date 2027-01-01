"""从玩家视野生成宏动作和原生命令。"""
from collections import Counter
from math import cos, sin, hypot

from fronts import movement_order

ACTIONS = ('wait', 'builder', 'extractorT1', 'airFactory', 'c_antiAirTurret', 'c_turret_t1',
           'lightGunship', 'c_interceptor', 'c_helicopter', 'raid', 'defend', 'focus',
           'extractorT2', 'extractorT3', 'upgrade:110', 'gunShip', 'heavyInterceptor')
ROLES = ('commandCenter', 'builder', 'airFactory', 'army', 'extractorT1', 'extractorT2')


def point(unit):
    return unit['x'], unit['y']


def distance(a, b):
    return hypot(a[0]-b[0], a[1]-b[1])


class Commander:
    """每个席位独立保存侦察记忆与建造位置，网络仅共享参数。"""

    def __init__(self):
        self.home = None
        self.attempt = 0
        self.target = None
        self.last_attack = -1000
        self.tried = {}
        self.pending = {}

    def orders(self, state, player, choose):
        own = [u for u in player['units'] if u['side'] == 'own']
        if not own:
            return []
        enemy = [u for u in player['units'] if u['side'] == 'enemy']
        tick = state['tick']
        width, height = state['width'], state['height']
        if self.home is None:
            self.home = point(next((u for u in own if u['type'] == 'commandCenter'), own[0]))
        hx, hy = self.home
        army = [u for u in own if u['combat']]
        counts = Counter(u['type'] for u in own)
        structures = [point(u) for u in player['units'] if u['building']]
        structures.extend(state.get('mine_claims', ()))
        nearby = [u for u in enemy if distance(point(u), self.home) < 620]
        bases = [u for u in enemy if u['type'] == 'commandCenter']
        if bases:
            self.target = point(min(bases, key=lambda u: distance(point(u), self.home)))
        elif self.target and any(distance(point(u), self.target) < 120 for u in army):
            self.target = None
        mines = sorted((tuple(p) for p in state['resources'] if distance(p, self.home) < 1100
                        and tick >= self.tried.get(tuple(p), 0)
                        and all(distance(p, q) > 45 for q in structures)),
                       key=lambda p: distance(p, self.home))
        credits = player['credits']
        orders = []

        def decide(role, legal):
            # 归一化状态和动作掩码同时送入网络，推理时只在合法动作间取最大值。
            features = [float(role == r) for r in ROLES] + [
                min(credits / 4000, 2), min(tick / 18000, 2), len(army)/12,
                counts['builder']/3, sum(counts[k] for k in ('extractorT1','extractorT2','extractorT3'))/4, counts['airFactory']/3,
                (counts['c_interceptor']+counts['heavyInterceptor'])/4, counts['gunShip']/4,
                counts['c_antiAirTurret']/3, counts['c_turret_t1']/3,
                len(nearby)/5, len(enemy)/10, len(bases), len(mines)/5,
                sum(u['type'] in ('c_interceptor', 'lightGunship', 'c_helicopter') for u in enemy)/4,
                float(self.target is not None), float(any(u['busy'] for u in army)),
                counts['extractorT1']/4, counts['extractorT3']/4]
            mask = [a in legal for a in ACTIONS]
            return choose(features + mask, mask)

        for u in sorted(own, key=lambda unit: (not unit['type'].startswith('extractor'), unit['type'] != 'builder')):
            role = u['type']
            if role not in ROLES or u.get('busy') or u.get('queued') or not u.get('options'):
                continue
            options = {k for k, price in u['options'].items() if price <= credits and k in ACTIONS}
            if not mines:
                options.discard('extractorT1')
            if not options:
                continue
            action = decide(role, options | {'wait'})
            if action == 'wait':
                continue
            order = dict(team=player['team'], unit=u['id'], kind='produce', type=action)
            if role == 'builder':
                if action == 'extractorT1':
                    x, y = mines.pop(0)
                    self.tried[x, y] = tick + 2400
                    self.pending[u['id']] = action, (x, y), u['options'][action]
                else:
                    # 以基地为中心轮换候选地块，地形不可建时下一次换位。
                    for _ in range(48):
                        self.attempt += 1
                        angle = self.attempt * 2.4
                        radius = 130 + 80 * (self.attempt % 4)
                        x, y = hx + radius*cos(angle), hy + radius*sin(angle)
                        if (60 < x < width-60 and 60 < y < height-60
                                and all(distance((x,y), p) > 105 for p in structures + mines)):
                            break
                    else:
                        continue
                order.update(kind='build', x=x, y=y)
                structures.append((x,y))
            credits -= u['options'][action]
            if role.startswith('extractor'):
                counts[role] -= 1
            counts[action] += 1
            orders.append(order)

        if army and tick - self.last_attack >= 480:
            legal = {'wait', 'raid'}
            if nearby:
                legal.add('defend')
            if enemy:
                legal.add('focus')
            action = decide('army', legal)
            if action != 'wait':
                self.last_attack = tick
                if action == 'defend':
                    target = point(min(nearby, key=lambda u: distance(point(u), self.home)))
                elif action == 'focus':
                    target = point(min(enemy, key=lambda u: (u['type'] != 'commandCenter', u['hp'])))
                else:
                    # 未见敌人时先侦察对称出生区，再搜索矿点。
                    locations = [(width-hx, height-hy), (width-hx, hy), (hx, height-hy)]
                    locations.extend(sorted(state['resources'], key=lambda p: -distance(p, self.home)))
                    target = self.target or locations[(max(0, tick-10000)//2100) % len(locations)]
                for unit in army:
                    orders.append(movement_order(player['team'], unit['id'], 'attack', target, width, height))
        return orders


def teacher(x, mask):
    """规则教师仅在采集阶段提供行为克隆标签。"""
    role = ROLES[x[:len(ROLES)].index(1)]
    money, time, army, workers, mines, factories, fighters, gunships, aa, guns, threat, enemies, bases, free, planes, target, busy, basic, advanced = x[len(ROLES):-len(ACTIONS)]

    def can(action):
        return mask[ACTIONS.index(action)]

    if role == 'commandCenter':
        return 'builder' if can('builder') and workers < .5 and money > .4 else 'wait'
    if role == 'extractorT1':
        return 'extractorT2' if can('extractorT2') else 'wait'
    if role == 'extractorT2':
        return 'extractorT3' if can('extractorT3') and factories and not threat else 'wait'
    if role == 'builder':
        if mines < .75 and can('extractorT1') and (mines == 0 or money > .3):
            return 'extractorT1'
        if factories == 0:
            return 'airFactory' if can('airFactory') else 'wait'
        if aa == 0 and can('c_antiAirTurret') and (planes or money > .4):
            return 'c_antiAirTurret'
        if factories < .6 and money > .65 and can('airFactory'):
            return 'airFactory'
        if guns < .6 and money > .5 and can('c_turret_t1'):
            return 'c_turret_t1'
        if money > .85 and factories < 1.3 and can('airFactory'):
            return 'airFactory'
        return 'wait'
    if role == 'airFactory':
        if can('upgrade:110') and not threat:
            return 'upgrade:110'
        if basic and time < .35 and not threat:
            return 'wait'
        if (planes or fighters < army) and can('heavyInterceptor') and fighters < .75:
            return 'heavyInterceptor'
        if can('gunShip'):
            return 'gunShip'
        if planes and can('c_interceptor'):
            return 'c_interceptor'
        if threat and can('lightGunship'):
            return 'lightGunship'
        return 'wait'
    if threat and not bases:
        return 'defend'
    if enemies:
        return 'focus'
    return 'raid' if army >= .5 or time > .8 or target else 'wait'
