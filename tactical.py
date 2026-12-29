"""通过真实对局优化经济和空军战术的双隐层策略。"""
from collections import Counter
from math import cos, sin

import numpy as np

from commander import distance, point

AIR = {'c_helicopter', 'gunShip', 'bomber', 'heavyInterceptor', 'c_interceptor',
       'lightGunship', 'missileAirship', 'aaBeamGunship', 'amphibiousJet', 'dropship', 'fireBee'}
AA = {'c_antiAirTurret', 'c_antiAirTurretT2', 'antiAirTurretFlak', 'missileTank',
      'aaBeamGunship', 'heavyAAShip', 'mechMissile', 'mechHeavyMissile'}
WING = {'heavyInterceptor', 'gunShip', 'bomber'}
SHAPES = ((7, 12), (12,), (12, 8), (8,), (8, 7), (7,))
SIZE = sum(int(np.prod(shape)) for shape in SHAPES)


def decode(weights):
    if weights.shape != (SIZE,) or weights.dtype.kind != 'f' or not np.isfinite(weights).all():
        raise ValueError('战术网络参数无效')
    params = []
    offset = 0
    for shape in SHAPES:
        end = offset + int(np.prod(shape))
        params.append(weights[offset:end].reshape(shape))
        offset = end
    return params


class Squadron:
    def __init__(self, weights):
        self.params = decode(weights)
        self.home = None
        self.pending = {}
        self.tried = {}
        self.attempt = 0
        self.attack = False
        self.last = -1000
        self.route = []
        self.index = 0
        self.seen_hp = {}
        self.damage = 0
        self.building_damage = 0

    def plan(self, features):
        w1, b1, w2, b2, w3, b3 = self.params
        h1 = np.tanh(features @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        # 输出范围来自原版价格和首轮实战的可行编队规模。
        limits = np.array([14, 8, 7, 5, 5, 3, 1.2])
        return np.array([6, 2, 3, 2, 2, 2, 0]) + limits * (1 + np.tanh(h2 @ w3 + b3))

    def deploy(self, state, own):
        base = next((u for u in own if u['type'] == 'commandCenter'), own[0])
        self.home = point(base)
        x, y = self.home
        opposite = (state['width'] - x, state['height'] - y)
        self.route = [(x, opposite[1]), opposite, (opposite[0], y)]
        self.route.extend(sorted(state['resources'], key=lambda p: -distance(p, self.home)))
        self.stage = (.78*x + .11*state['width'], .78*y + .11*state['height'])

    def site(self, state, occupied):
        for _ in range(100):
            self.attempt += 1
            angle = self.attempt * 2.4
            radius = 110 + 35 * (self.attempt % 11)
            x = self.home[0] - radius * sin(angle)
            y = self.home[1] + radius * cos(angle)
            if (60 < x < state['width']-60 and 60 < y < state['height']-60
                    and all(distance((x, y), b) > 76 for b in occupied)
                    and all(distance((x, y), b) > 53 for b in state['resources'])):
                return x, y
        return None

    def orders(self, state, player, choose):
        own = [u for u in player['units'] if u['side'] == 'own']
        if not own:
            return []
        if self.home is None:
            self.deploy(state, own)
        tick = state['tick']
        enemy = [u for u in player['units'] if u['side'] == 'enemy']
        for u in enemy:
            # 只计连续观测的血量下降，离开视野不推定为击毁。
            lost = max(0, self.seen_hp.get(u['id'], u['hp']) - u['hp'])
            self.damage += lost
            if u['building']:
                self.building_damage += lost
        self.seen_hp = {u['id']: u['hp'] for u in enemy}
        nearby = [u for u in enemy if distance(self.home, point(u)) < 800]
        wing = [u for u in own if u['type'] in WING]
        counts = Counter(u['type'] for u in own)
        cash = player['credits']
        advanced = sum(u['type'].startswith('extractorT3') and u['progress'] >= 1 for u in own)
        mines = sum(n for k, n in counts.items() if k.startswith('extractor'))
        features = np.array([tick/60000, cash/8000, advanced/10, mines/12, len(wing)/24,
                             len(nearby)/6, sum(u['type'] in AIR for u in nearby)/4])
        wave, guard, factories, tech, threshold, escort, bomb = self.plan(features)
        orders = []
        occupied = [point(u) for u in player['units'] if u['building']]
        for u in own:
            if u.get('busy') and u['id'] in self.pending:
                action, site = self.pending[u['id']]
                if all(distance(site, b) > 40 for b in occupied):
                    occupied.append(site)
                    counts[action] += 1
        free = [tuple(q) for q in state['resources'] if distance(self.home, q) < 1150
                and tick >= self.tried.get(tuple(q), 0) and all(distance(q, b) > 28 for b in occupied)]
        # 先给经济升级留款，再按同一席位的剩余预算下单。
        for u in sorted(own, key=lambda v: (not v['type'].startswith('extractor'), v['type'] != 'builder')):
            if u.get('busy') or u.get('queued') or not u.get('options'):
                continue
            role = u['type']
            aa = counts['c_antiAirTurret'] + counts['c_antiAirTurretT2']
            guns = sum(n for k, n in counts.items() if k.startswith('c_turret'))
            if role == 'builder':
                if free and mines < 12 and (tick < 17000 or cash > 2400 or mines < 5):
                    action = 'extractorT1'
                elif tick >= 9000 and guns < 2:
                    action = 'c_turret_t1'
                elif tick >= 9000 and aa < 1:
                    action = 'c_antiAirTurret'
                elif tick >= 10000 and not counts['landFactory']:
                    action = 'landFactory'
                elif advanced >= min(tech, 5) and counts['airFactory'] < factories and cash > 2100:
                    action = 'airFactory'
                elif advanced >= 5 and aa < 4 and cash > 2300:
                    action = 'c_antiAirTurret'
                elif advanced >= 5 and guns < 5 and cash > 2800:
                    action = 'c_turret_t1'
                elif advanced >= 6 and counts['laserDefence'] < 2 and cash > 3000:
                    action = 'laserDefence'
                elif advanced >= 6 and counts['repairbay'] < 2 and cash > 3000:
                    action = 'repairbay'
                elif cash > 9500:
                    action = 'fabricatorT1'
                else:
                    continue
            elif role == 'commandCenter' and (not counts['builder'] or counts['builder'] < 5 and (tick < 9000 or cash > 3500)):
                action = 'builder'
            elif role == 'extractorT1' and cash > (1300 if tick < 14000 else 2400) and (mines >= threshold or not free or tick > 11000):
                action = 'extractorT2'
            elif role == 'extractorT2' and cash > 3900 and (tick < 16000 or counts['heavyTank'] >= 3 or cash > 6500):
                action = 'extractorT3'
            elif role == 'extractorT3' and cash > 13500 and len(wing) > 12:
                action = 'extractorT3_overclocked'
            elif role == 'c_turret_t1':
                action = 'c_turret_t1_artillery'
            elif role == 'c_turret_t1_artillery' and cash > 7000:
                action = 'c_turret_t2_artillery'
            elif role == 'c_antiAirTurret':
                action = 'c_antiAirTurretT2'
            elif role == 'fabricatorT1' and cash > 5000:
                action = 'fabricatorT2'
            elif role == 'fabricatorT2' and cash > 8500:
                action = 'fabricatorT3'
            elif role == 'landFactory' and counts['heavyTank'] < guard and (mines > 7 or tick > 11000):
                action = 'upgrade:110' if 'upgrade:110' in u['options'] else 'heavyTank'
            elif role == 'airFactory':
                if 'upgrade:110' in u['options']:
                    action = 'upgrade:110'
                elif counts['heavyInterceptor'] * escort < counts['gunShip'] + counts['bomber']:
                    action = 'heavyInterceptor'
                elif counts['bomber'] < counts['gunShip'] * bomb:
                    action = 'bomber'
                else:
                    action = 'gunShip'
            else:
                continue
            if action not in u['options'] or cash < u['options'][action]:
                continue
            order = dict(team=player['team'], unit=u['id'], kind='produce', type=action)
            if role == 'builder':
                if action == 'extractorT1':
                    site = min(free, key=lambda q: distance(q, point(u)) + .4*distance(q, self.home))
                    free.remove(site)
                    self.tried[site] = tick + 2700
                    mines += 1
                else:
                    site = self.site(state, occupied)
                    if site is None:
                        continue
                self.pending[u['id']] = action, site
                occupied.append(site)
                order.update(kind='build', x=site[0], y=site[1])
            orders.append(order)
            counts[action] += 1
            cash -= u['options'][action]
        if tick - self.last >= 360:
            self.last = tick
            orders.extend(self.maneuver(player['team'], wing, own, enemy, nearby, wave))
        return orders

    def maneuver(self, team, wing, own, enemy, nearby, wave):
        if len(wing) >= wave:
            self.attack = True
        elif len(wing) < wave / 4:
            self.attack = False
        aim = self.route[self.index]
        if any(distance(point(u), aim) < 150 for u in wing):
            self.index = (self.index + 1) % len(self.route)
        if self.attack:
            buildings = [u for u in enemy if u['building']]
            if buildings:
                aim = point(min(buildings, key=lambda u: (u['type'] != 'commandCenter', distance(point(u), aim))))
        else:
            aim = self.stage
        for u in own:
            if u['type'] not in WING and u['type'] != 'heavyTank':
                continue
            tank = u['type'] == 'heavyTank'
            fighter = u['type'] == 'heavyInterceptor'
            targets = enemy if self.attack and not tank else nearby
            local = [v for v in targets if (v['type'] in AIR) == fighter and distance(point(u), point(v)) < 400]
            if local:
                target = min(local, key=lambda v: (v['type'] not in AA, v['type'] != 'commandCenter', v['hp']))
                yield dict(team=team, unit=u['id'], kind='focus', target=target['id'])
            elif not tank or not u.get('busy'):
                x, y = self.stage if tank else aim
                yield dict(team=team, unit=u['id'], kind='attack', x=x, y=y)
