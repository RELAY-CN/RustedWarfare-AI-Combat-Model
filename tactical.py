"""通过真实对局优化经济和海陆空协同的双隐层策略。"""
from collections import Counter
from math import cos, sin

import numpy as np

from commander import distance, point
from fronts import movement_order

AIR = {'c_helicopter', 'gunShip', 'bomber', 'heavyInterceptor', 'c_interceptor',
       'lightGunship', 'missileAirship', 'aaBeamGunship', 'amphibiousJet', 'dropship', 'fireBee'}
AA = {'c_antiAirTurretT3', 'c_antiAirTurret', 'c_antiAirTurretT2', 'antiAirTurretFlak', 'missileTank',
      'aaBeamGunship', 'heavyAAShip', 'mechMissile', 'mechHeavyMissile'}
WING = {'lightGunship', 'c_helicopter', 'heavyInterceptor', 'gunShip', 'bomber'}
FLEET = {'battleShip', 'missileShip', 'attackSubmarine', 'heavyBattleship', 'heavyAAShip'}
GROUND = {'c_tank', 'heavyTank', 'c_artillery'}
ARMOR = GROUND | {'hoverTank', 'heavyHoverTank', 'scout'}
DEFENSES = ('c_turret', 'c_antiAir', 'repairbay', 'laserDefence')
# 资金不足时原版会隐藏对应的可选动作，实际下单仍以宿主报价为准。
SILO_COST = {'nukeLauncherC': 45000, 'antiNukeLauncherC': 15000}
SHAPES = ((10, 12), (12,), (12, 8), (8,), (8, 7), (7,))
SIZE = sum(int(np.prod(shape)) for shape in SHAPES)


def expand(weights):
    # 旧网络保留前七个输入的投影，新地形输入从零权重开始训练。
    if weights.shape == (SIZE - 36,):
        return np.insert(weights, 7 * 12, np.zeros(36))
    return weights


def decode(weights):
    return unpack(expand(weights), SHAPES)


def unpack(weights, shapes):
    size = sum(int(np.prod(shape)) for shape in shapes)
    if weights.shape != (size,) or weights.dtype.kind != 'f' or not np.isfinite(weights).all():
        raise ValueError('战术网络参数无效')
    params = []
    offset = 0
    for shape in shapes:
        end = offset + int(np.prod(shape))
        params.append(weights[offset:end].reshape(shape))
        offset = end
    return params


def _connected(mask, start):
    rows, cols = mask.shape
    reached = np.zeros_like(mask)
    if not mask[start]:
        return reached
    stack = [start]
    reached[start] = True
    while stack:
        y, x = stack.pop()
        for j, i in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
            if 0 <= i < cols and 0 <= j < rows and mask[j, i] and not reached[j, i]:
                reached[j, i] = True
                stack.append((j, i))
    return reached


class Terrain:
    def __init__(self, state, home):
        grid = state['terrain']
        rows, cols = grid['rows'], grid['cols']
        cells = np.fromiter((int(c, 16) for c in grid['cells']), dtype=np.uint8).reshape(rows, cols)
        dx, dy = state['width'] / cols, state['height'] / rows
        land = (cells & 1) != 0
        water = (cells & 4) != 0
        # 出生建筑和矿点可能占用不可行走格，从离基地最近的陆地开始洪泛。
        yy, xx = np.indices(land.shape)
        radius = np.hypot((xx + .5)*dx - home[0], (yy + .5)*dy - home[1])
        start = np.unravel_index(np.where(land, radius, np.inf).argmin(), land.shape)
        reached = _connected(land, start)

        def footprint(mask, size):
            windows = np.lib.stride_tricks.sliding_window_view(np.pad(mask, size//2), (size, size))
            return windows.all(axis=(-1, -2))

        def points(mask):
            return [((int(x)+.5)*dx, (int(y)+.5)*dy) for y, x in zip(*np.where(mask))]

        self.reached = reached
        self.dx, self.dy = dx, dy
        # 第四位是悬浮通行性。旧地形只含前三位时，保留原来的陆海判断。
        hover = (cells & 8) != 0
        self.hover = None
        if hover.any():
            origin = np.unravel_index(np.where(hover, radius, np.inf).argmin(), hover.shape)
            self.hover = _connected(hover, origin)
        self.mines = {tuple(q) for q in state['resources'] if self.reachable(q)}
        self.fields = points(footprint(land, 5) & (radius > 650) & (xx % 3 == 0) & (yy % 3 == 0))
        buildable = footprint(reached & ((cells & 2) != 0), 5)
        self.islet_sites = points(footprint(land & ~reached & ((cells & 2) != 0), 5)
                                  & (xx % 3 == 0) & (yy % 3 == 0))
        self.sites = points(buildable & (radius < 540))
        # 可空降的陆地未必能盖塔，前哨同样要求可建且与总部连通。
        self.outposts = points(buildable & (radius >= 540) & (xx % 3 == 0) & (yy % 3 == 0))
        shore = np.lib.stride_tricks.sliding_window_view(np.pad(reached, 5), (11, 11)).any(axis=(-1, -2))
        docks = footprint(water, 5) & shore & (radius < 900)
        self.docks = points(docks)
        # 近岸浅水格在原版可能拒建，优先选周围不足五格内全为水域的泊位。
        y, x = np.ogrid[-4:5, -4:5]
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(water, 4), (9, 9))
        deep = windows[docks][:, y*y + x*x < 25].all(axis=1)
        self.deep_docks = {q for q, clear in zip(self.docks, deep) if clear}
        self.water = float(water.mean())
        self._water = water
        self._remote = {tuple(q) for q in state['resources']} - self.mines
        self._coasts = []

    def coastal_mines(self, pos):
        """返回当前水域内工程船可施工、基地陆路不可达的矿点。"""
        cell = int(pos[1] / self.dy), int(pos[0] / self.dx)
        rows, cols = self._water.shape
        if not (0 <= cell[0] < rows and 0 <= cell[1] < cols and self._water[cell]):
            return frozenset()
        for region, mines in self._coasts:
            if region[cell]:
                return mines
        # 实机工程船可在约 250 距离施工，给船体靠岸和格心取整留出余量。
        region = _connected(self._water, cell)
        y, x = np.nonzero(region)
        x, y = (x + .5) * self.dx, (y + .5) * self.dy
        mines = frozenset(q for q in self._remote if ((x-q[0])**2 + (y-q[1])**2 <= 240**2).any())
        self._coasts.append((region, mines))
        return mines

    def reachable(self, pos):
        # 矿点和建筑中心可能不可通行，检查相邻格能否从基地步行到达。
        i, j = int(pos[0]/self.dx), int(pos[1]/self.dy)
        return self.reached[max(0, j-1):j+2, max(0, i-1):i+2].any()

    def hover_near(self, pos, radius):
        """检查总部一侧的悬浮单位能否进入目标周边，允许隔岸射击。"""
        if self.hover is None:
            return True
        x, y = pos
        left, right = max(0, int((x - radius) / self.dx)), int((x + radius) / self.dx)
        top, bottom = max(0, int((y - radius) / self.dy)), int((y + radius) / self.dy)
        return bool(self.hover[top:bottom+1, left:right+1].any())


class Squadron:
    decode_weights = staticmethod(decode)

    def __init__(self, weights):
        self.params = self.decode_weights(weights)
        self.home = None
        self.terrain = None
        self.confirmed = Counter()
        self.transport_factory = None
        self.scout_index = 0
        self.next_scout = 0
        self.next_drop = 0
        self.passenger = None
        self.landing = None
        self.loaded = False
        self.ammo = {}
        self.pending = {}
        self.tried = {}
        self.attempt = 0
        self.attack = False
        self.rich = False
        self.push_deadline = 14400
        self.opening = None
        self.dock_attempt = 0
        self.next_dock = 0
        self.next_silo = 0
        self.first_push = None
        self.joint_ticks = 0
        self.lead_position = None
        self.lead_tick = 0
        self.front = Counter()
        self.last = -1000
        self.route = []
        self.index = 0
        self.seen_hp = {}
        self.targets = {}
        self.damage = 0
        self.building_damage = 0

    def plan(self, features):
        w1, b1, w2, b2, w3, b3 = self.params
        terrain = self.terrain
        geography = [terrain.water, len(terrain.mines)/12, float(bool(terrain.docks))] if terrain else [0, 0, 0]
        h1 = np.tanh(np.append(features, geography) @ w1 + b1)
        h2 = np.tanh(h1 @ w2 + b2)
        # 输出范围来自原版价格和首轮实战的可行编队规模。
        limits = np.array([14, 8, 7, 5, 5, 3, 1.2])
        return np.array([6, 2, 3, 2, 2, 2, 0]) + limits * (1 + np.tanh(h2 @ w3 + b3))

    def deploy(self, state, own):
        base = next((u for u in own if u['type'] == 'commandCenter'), own[0])
        self.bounds = state['width'], state['height']
        self.home = point(base)
        x, y = self.home
        opposite = (state['width'] - x, state['height'] - y)
        mirrors = [opposite, (x, opposite[1]), (opposite[0], y)]
        self.route = [p for p in mirrors if distance(p, self.home) > 500] or [opposite]
        self.route.extend(sorted((p for p in state['resources'] if distance(p, self.home) > 500),
                                 key=lambda p: -distance(p, self.home)))
        self.island = any(u['type'] == 'seaFactory' for u in own)
        if 'terrain' in state:
            self.terrain = Terrain(state, self.home)
            self.island |= self.terrain.water > .15 and not self.terrain.reachable(opposite) and len(self.terrain.mines) <= 4
            if not self.terrain.docks:
                self.dock_attempt = 30
        self.stage = (.78*x + .11*state['width'], .78*y + .11*state['height'])
        # 以朝向地图中心的投影区分前后排。空间有限时优先保留内侧两处大建筑用地。
        length = max(1, distance(self.stage, self.home))
        self.forward = ((self.stage[0]-x)/length, (self.stage[1]-y)/length)
        self.reserved = {}
        if self.terrain and len(self.terrain.sites) >= 100:
            rear = (q for q in self.terrain.sites if self.depth(q) < -60 and 100 <= distance(q, self.home) < 340
                    and all(distance(q, p) > 80 for p in state['resources']))
            for q in sorted(rear, key=lambda p: distance(p, self.home) + 1.6*self.depth(p)):
                if all(distance(q, p) >= 160 for p in self.reserved.values()):
                    self.reserved['antiNukeLauncherC' if self.reserved else 'nukeLauncherC'] = q
                    if len(self.reserved) == 2:
                        break
        resources = self.terrain.mines if self.terrain else state['resources']
        local = sum(distance(self.home, q) < 600 for q in resources)
        self.rich = local >= 8
        if self.rich:
            self.push_deadline = state.get('tick', 0) + 32400
            self.mine_front = max((p for p in resources if distance(self.home, p) < 600),
                                  key=lambda p: distance(self.home, p))
        self.workers = min(5, max(2, local))
        # 从对角出生位附近的密集矿区切入，避免先绕到无人侧翼。
        pools = [p for p in state['resources'] if distance(p, self.home) > 950]
        if pools and self.rich and not self.island:
            target = min(pools, key=lambda p: distance(p, opposite) - 70 * sum(
                distance(p, q) < 180 for q in pools))
            self.route.insert(0, target)

    def dock(self, state, occupied):
        # 从基地朝地图中心搜索海岸，限制无水地图上的尝试次数。
        for index in range(self.dock_attempt, 30):
            self.dock_attempt = index + 1
            dx = 355 + 80 * ((index + 1) % 5 - 1)
            dy = 400 + 80 * ((index // 5 + 1) % 6 - 1)
            x, y = self.home
            x += dx if x < state['width']/2 else -dx
            y += dy if y < state['height']/2 else -dy
            if (60 < x < state['width']-60 and 60 < y < state['height']-60
                    and all(distance((x, y), b) > 76 for b in occupied)):
                return x, y
        return None

    def depth(self, q):
        return (q[0]-self.home[0])*self.forward[0] + (q[1]-self.home[1])*self.forward[1]

    @staticmethod
    def fits(q, action, occupied):
        for (x, y), other in occupied.items():
            dx, dy = abs(q[0]-x), q[1]-y
            gap = 100 if other == 'commandCenter' or {action, other} & {'seaFactory', 'nukeLauncherC'} else 80
            if max(dx, abs(dy)) < gap:
                return False
            # 陆厂向下出兵，既要避开现有出口，也要为新工厂留通道。
            if dx < 60 and (other == 'landFactory' and 0 < dy < 120 or action == 'landFactory' and -120 < dy < 0):
                return False
        return True

    def site(self, state, occupied, action):
        if self.terrain:
            sea = action == 'seaFactory'
            candidates = self.terrain.docks if sea else self.terrain.sites
            if sea:
                self.dock_attempt += 1
            # 防御塔前置，生产设施靠近基地。保留矿位和工厂出口。
            front = action.startswith(DEFENSES)
            valuable = action in SILO_COST or action.startswith('fabricator')
            anchor = self.stage if front else self.home
            if valuable:
                anchor = self.reserved.get(action, (self.home[0]-180*self.forward[0], self.home[1]-180*self.forward[1]))
                # 背靠地图边缘时允许向基地两侧收拢，禁止挤到前线。
                candidates = [q for q in candidates if self.depth(q) < 100 and distance(q, self.home) < 360]
            if self.rich and front:
                # 轮流覆盖矿区外缘和正面，避免火炮从侧翼白拆整片矿区。
                defenses = [p for p, role in occupied.items() if role.startswith(DEFENSES)]
                if sum(distance(p, self.stage) < 180 for p in defenses) >= sum(distance(p, self.mine_front) < 180 for p in defenses):
                    anchor = self.mine_front
            reserved = [pos for role, pos in self.reserved.items() if role != action]
            neighbors = {(x+dx, y) for (x, y), role in occupied.items()
                         if role in ('landFactory', 'airFactory') for dx in (-80, 80)}

            def rank(q):
                # 工厂横排，后方空间留给能源和发射井。
                if action in ('landFactory', 'airFactory'):
                    return distance(q, anchor) + .5*abs(q[1]-anchor[1]) + max(0, -self.depth(q)) - 100*(q in neighbors)
                return distance(q, anchor) + (max(0, self.depth(q))*3 if valuable else 0)

            for q in sorted(candidates, key=rank):
                if state['tick'] < self.tried.get(q, 0) or any(distance(q, b) < 90 for b in reserved):
                    continue
                if any(distance(q, b) <= 58 for b in state['resources']):
                    continue
                if self.fits(q, action, occupied):
                    self.tried[q] = state['tick'] + 2400
                    return q
            if sea:
                self.dock_attempt = 30
            return None
        if action == 'seaFactory':
            return self.dock(state, occupied)
        for _ in range(100):
            self.attempt += 1
            angle = self.attempt * 2.4
            radius = 100 + 25 * (self.attempt % 5) if self.island else 110 + 35 * (self.attempt % 11)
            x = self.home[0] - radius * sin(angle)
            y = self.home[1] + radius * cos(angle)
            if (60 < x < state['width']-60 and 60 < y < state['height']-60
                    and all(distance((x, y), b) > 76 for b in occupied)
                    and all(distance((x, y), b) > 53 for b in state['resources'])):
                return x, y
        return None

    def _construction(self, state, player, own, counts):
        # 先结算本席的在途预算，再加入友军矿位，避免把队友的支出记到本席。
        cash = player['credits']
        occupied = {point(u): u['type'] for u in player['units'] if u['building']}
        for u in own:
            if u.get('busy') and u['id'] in self.pending:
                action, site, cost = self.pending[u['id']]
                if all(distance(site, b) > 40 for b in occupied):
                    occupied[site] = action
                    counts[action] += 1
                    cash -= cost
        for site in state.get('mine_claims', ()):
            occupied.setdefault(site, 'extractorT1')
        return occupied, cash

    def orders(self, state, player, choose):
        own = [u for u in player['units'] if u['side'] == 'own']
        if not own:
            return []
        if self.home is None:
            self.deploy(state, own)
        tick = state['tick']
        enemy = [u for u in player['units'] if u['side'] == 'enemy']
        self.observe_targets(own, enemy, tick)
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
        advanced = sum(u['type'].startswith('extractorT3') and u['progress'] >= 1 for u in own)
        mines = sum(n for k, n in counts.items() if k.startswith('extractor'))
        features = np.array([tick/60000, player['credits']/8000, advanced/10, mines/12, len(wing)/24,
                             len(nearby)/6, sum(u['type'] in AIR for u in nearby)/4])
        wave, guard, factories, tech, threshold, escort, bomb = self.plan(features)
        # 开局只选一次，避免资金波动导致首座工厂反复切换。
        if self.opening is None:
            factory = 'airFactory' if self.island or bomb >= .6 else 'landFactory'
            self.opening = factory, int(360 * (tech - 2)), max(2, round(wave / 6))
        factory, build_tick, group = self.opening
        rush = not self.rich and tick < 6300
        air_ready = advanced >= 3 if self.rich else tick >= (6300 if self.island else 12000)
        orders = []
        special = self.terrain is not None
        dispatch = tick - self.last >= 360
        if dispatch:
            self.last = tick
            if special:
                others = [u for u in player['units'] if u['side'] == 'other']
                orders.extend(self.special_orders(player['team'], own, enemy, others))
        # 宿主每轮只接受同一单位的首条命令，已发射的核井留到下一轮补弹。
        launching = {o['unit'] for o in orders if o['kind'] == 'launch'}
        threatened = any(role == 'nukeLauncherC' for role, _ in self.targets.values())
        drop = special and self.terrain.fields and advanced >= tech / 2 and counts['landFactory']
        # 只跟踪接单机场，队列清空或机场被摧毁后允许其他机场补产。
        if not any(u['id'] == self.transport_factory and u.get('queued') for u in own):
            self.transport_factory = None
        occupied, cash = self._construction(state, player, own, counts)
        reserve = None
        if special and counts['builder'] and tick >= self.next_silo:
            if not counts['antiNukeLauncherC'] and (threatened or counts['nukeLauncherC'] and advanced >= 10):
                reserve = 'antiNukeLauncherC'
            elif advanced >= max(9, tech) and not counts['nukeLauncherC'] and (self.targets or len(wing) >= guard):
                reserve = 'nukeLauncherC'
        # 第一枚弹药优先。远处的侦察兵或敌舰不应反复打断储备。
        empty_silos = {u['id']: 11000 if u['type'] == 'nukeLauncherC' else 4000 for u in own
                       if u['type'] in SILO_COST and not u.get('ammo') and not u.get('queued')}
        emergency = any(distance(point(u), self.home) < 320 for u in nearby)
        free = [tuple(q) for q in state['resources'] if distance(self.home, q) < (550 if self.island and not self.terrain else 1150)
                and (not self.terrain or tuple(q) in self.terrain.mines)
                and all(distance(q, b) > 28 for b in occupied)]
        # 敌人离开视野后仍给前线矿点留出撤离时间，避免连续派出工程车。
        for q in free:
            if any(distance(q, point(v)) < 360 for v in enemy):
                self.tried[q] = tick + 3600
        free = [q for q in free if tick >= self.tried.get(q, 0)]
        # 先给经济升级留款，再按同一席位的剩余预算下单。
        for u in sorted(own, key=lambda v: (v['type'] not in SILO_COST, not v['type'].startswith('extractor'),
                                           v['type'] != 'builder')):
            if u.get('busy') or u.get('queued') or not u.get('options') or u['id'] in launching:
                continue
            role = u['type']
            replace_hq = role == 'landFactory' and not counts['commandCenter'] and 'builder' in u['options']
            aa = sum(counts[k] for k in ('c_antiAirTurret', 'c_antiAirTurretT2', 'c_antiAirTurretT3', 'antiAirTurretFlak'))
            guns = sum(n for k, n in counts.items() if k.startswith('c_turret'))
            if role == 'builder':
                # 同轮升级和先前工程车的开支都要从扩建预算中扣除。
                expand_ready = not self.rich or advanced >= 10 or cash >= 5000
                if reserve and reserve in u['options'] and not counts[reserve]:
                    action = reserve
                elif rush and tick >= build_tick and not counts[factory] and factory in u['options']:
                    action = factory
                elif free and mines < 12 and (tick < 17000 or cash > 2400 or mines < 5):
                    action = 'extractorT1'
                elif air_ready and not counts['airFactory']:
                    action = 'airFactory'
                elif tick >= (9000 if self.rich else 6300) and aa < (2 if tick >= 14500 else 1):
                    action = 'c_antiAirTurret'
                elif tick >= 8000 and not counts['landFactory']:
                    action = 'landFactory'
                elif tick >= 9300 and guns < 2:
                    action = 'c_turret_t1'
                elif (expand_ready and tick >= self.next_dock and self.dock_attempt < 30 and cash > 1800
                      and (not self.rich or advanced >= 7)
                      and counts['seaFactory'] < (2 if advanced >= 8 else 1) and tick > 9000 + 1000 * tech):
                    action = 'seaFactory'
                elif advanced >= 5 and aa < 4 and cash > 2300:
                    action = 'c_antiAirTurret'
                elif advanced >= 5 and counts['laserDefence'] < 2 and cash > 3000:
                    action = 'laserDefence'
                elif advanced >= 5 and counts['repairbay'] < 2 and cash > 3000:
                    action = 'repairbay'
                elif expand_ready and advanced >= tech / 2 and counts['airFactory'] < min(6, factories) and cash > 2300:
                    action = 'airFactory'
                elif expand_ready and advanced >= 7 and counts['landFactory'] < 3 and cash > 3000:
                    action = 'landFactory'
                elif cash > 9500:
                    action = 'fabricatorT1'
                else:
                    continue
            elif role in SILO_COST and u.get('ammo', 0) < 2:
                action = 'upgrade:_0'
            elif (role == 'commandCenter' or replace_hq) and (
                    not counts['builder'] or counts['builder'] < self.workers and (tick < 9000 or cash > 3500)):
                action = 'builder'
            elif role == 'extractorT1' and cash > (1300 if tick < 14000 else 2400) and (mines >= threshold or not free or tick > 11000):
                action = 'extractorT2'
            elif role == 'extractorT2' and cash > 3900:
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
            elif role == 'seaFactory' and (advanced >= 3 or cash > 3000 or mines < 6):
                # 小岛只有少量矿，先留出机场与首架飞机的预算。
                if self.island and tick >= 5400 and not wing and cash < 2200 and counts['missileShip']:
                    continue
                if counts['missileShip'] * (1 + guard / 6) <= counts['battleShip']:
                    action = 'missileShip'
                elif counts['attackSubmarine'] * 3 < counts['battleShip']:
                    action = 'attackSubmarine'
                else:
                    action = 'battleShip'
            elif role == 'landFactory' and not self.rich and tick < 13500:
                # 陆路连通时持续补轻坦，攒够前排再出远程炮兵。
                if self.terrain and not self.terrain.reachable(self.route[0]):
                    action = 'hoverTank'
                elif counts['c_tank'] >= 2*(1 + counts['c_artillery']) and 'c_artillery' in u['options']:
                    action = 'c_artillery'
                else:
                    action = 'c_tank'
            elif role == 'landFactory' and (mines > 7 or tick > 11000):
                if drop and counts['dropship'] and not counts['c_tank'] and not self.loaded:
                    action = 'c_tank'
                elif 'upgrade:110' in u['options']:
                    action = 'upgrade:110'
                elif counts['seaFactory'] and (not self.rich or counts['heavyTank'] >= 4):
                    action = 'heavyHoverTank'
                elif counts['heavyTank'] > guard and counts['c_artillery']*4 < counts['heavyTank']:
                    action = 'c_artillery'
                else:
                    action = 'heavyTank'
            elif role == 'airFactory' and rush:
                action = 'lightGunship' if 'lightGunship' in u['options'] else 'c_helicopter'
            elif role == 'airFactory' and (advanced >= 3 or cash > 3000 or mines < 6):
                if 'upgrade:110' in u['options']:
                    action = 'upgrade:110'
                elif (advanced >= 6 and tick >= self.next_scout and not counts['spyDrone']
                      and not self.targets and 'spyDrone' in u['options']):
                    action = 'spyDrone'
                elif (drop and tick >= self.next_drop and not counts['dropship'] and self.transport_factory is None
                      and len(wing) >= 2 and 'dropship' in u['options']):
                    action = 'dropship'
                elif counts['heavyInterceptor'] * escort < counts['gunShip'] + counts['bomber'] + bool(nearby):
                    action = 'heavyInterceptor'
                elif counts['bomber'] < counts['gunShip'] * bomb:
                    action = 'bomber'
                else:
                    action = 'gunShip'
            else:
                continue
            if action not in u['options'] or cash < u['options'][action]:
                continue
            cost = u['options'][action]
            if action != 'builder' and u['id'] not in empty_silos and not emergency:
                saving = SILO_COST[reserve] if reserve and not counts[reserve] and action != reserve else 0
                if cash - cost < max(saving, sum(empty_silos.values())):
                    continue
            order = dict(team=player['team'], unit=u['id'], kind='produce', type=action)
            if role == 'builder':
                if action == 'extractorT1':
                    site = min(free, key=lambda q: distance(q, point(u)) + .4*distance(q, self.home))
                    free.remove(site)
                    self.tried[site] = tick + 2700
                    mines += 1
                else:
                    if action == 'seaFactory':
                        self.next_dock = tick + 540
                    site = self.site(state, occupied, action)
                    if site is None:
                        if action == reserve:
                            # 后排无地时先恢复生产，避免整局持币等待。
                            reserve = None
                            self.next_silo = tick + 2400
                        continue
                self.pending[u['id']] = action, site, cost
                occupied[site] = action
                order.update(kind='build', x=site[0], y=site[1])
            if action == 'dropship':
                self.transport_factory = u['id']
                self.next_drop = tick + 7200
            if action == 'spyDrone':
                self.next_scout = tick + 5400
            if action == 'upgrade:_0':
                empty_silos.pop(u['id'], None)
            orders.append(order)
            counts[action] += 1
            cash -= cost
        if dispatch:
            troops = [u for u in own if u['id'] != self.passenger]
            orders.extend(self.maneuver(player['team'], troops, enemy, 4 * group if rush else wave, tick))
        return orders

    def special_orders(self, team, own, enemy, others=()):
        bases = [u for u in enemy if u['building']]
        # 只使用己方侦察到的建筑，保留短期反核覆盖记忆。
        known = {pos: role for pos, (role, _) in self.targets.items()}
        known.update((point(u), u['type']) for u in bases)
        shields = [pos for pos, role in known.items() if role == 'antiNukeLauncherC']
        for drone in own:
            if drone['type'] == 'spyDrone':
                aim = self.route[self.scout_index]
                if distance(point(drone), aim) < 180:
                    self.scout_index = (self.scout_index + 1) % len(self.route)
                    aim = self.route[self.scout_index]
                yield dict(team=team, unit=drone['id'], kind='move', x=aim[0], y=aim[1])
        for silo in own:
            if 'ammo' not in silo:
                continue
            uid = silo['id']
            spent = self.ammo.get(uid, 0) - silo['ammo']
            if spent > 0:
                self.confirmed[silo['type'] + '_spent'] += spent
            self.ammo[uid] = silo['ammo']
            if not silo.get('canLaunch'):
                continue
            targets = [pos for pos in known if 350 < distance(pos, point(silo)) <= 9999
                       and all(distance(pos, q) > 1000 for q in shields)
                       and all(distance(pos, point(v)) > 260 for v in (*own, *others))]
            if targets:
                target = max(targets, key=lambda pos: 3 * (known[pos] == 'commandCenter')
                             + sum(distance(pos, other) < 180 for other in known))
                yield dict(team=team, unit=uid, kind='launch', x=target[0], y=target[1])

        plane = next((u for u in own if u['type'] == 'dropship'), None)
        if not plane:
            self.passenger = self.landing = None
            self.loaded = False
            return
        command = dict(team=team, unit=plane['id'])
        if plane.get('cargo'):
            if not self.loaded:
                self.confirmed['loaded'] += 1
                self.loaded = True
            if self.landing is None:
                aim = point(bases[0]) if bases else self.route[self.index]
                safe = (q for q in self.terrain.fields if all(distance(q, point(u)) > 320
                        for u in enemy if u['type'] in AA))
                self.landing = min(safe, key=lambda q: abs(distance(q, aim) - 360)
                                   + .25 * distance(q, self.home), default=None)
                if self.landing is None:
                    yield dict(**command, kind='move', x=self.home[0], y=self.home[1])
                    return
            if distance(point(plane), self.landing) < 30:
                yield dict(**command, kind='unload')
            else:
                yield dict(**command, kind='move', x=self.landing[0], y=self.landing[1])
            return
        # 只把乘员在落点附近重新出现计为成功空投。
        if self.loaded and self.landing and any(u['id'] == self.passenger and distance(point(u), self.landing) < 150 for u in own):
            self.confirmed['landed'] += 1
        self.loaded = False
        self.passenger = self.landing = None
        if distance(point(plane), self.home) > 300:
            yield dict(**command, kind='move', x=self.home[0], y=self.home[1])
            return
        tank = next((u for u in own if u['type'] == 'c_tank' and distance(point(u), self.home) < 500), None)
        if tank:
            self.passenger = tank['id']
            yield dict(team=team, unit=self.passenger, kind='board', target=plane['id'])

    def observe_targets(self, own, enemy, tick):
        # 视野外只记坐标，部队抵达或记忆过期后重新侦察。
        self.targets = {pos: info for pos, info in self.targets.items()
                        if tick - info[1] < 10800 and all(distance(point(u), pos) > 150 for u in own)}
        for u in enemy:
            if u['building'] and (u['type'] in SILO_COST or distance(self.home, point(u)) > 500):
                self.targets[point(u)] = (u['type'], tick)

    def maneuver(self, team, own, enemy, wave, tick):
        army = [u for u in own if u['type'] in WING | ARMOR | FLEET]
        aim = self.route[self.index]
        if self.targets:
            aim = min(self.targets, key=lambda pos: (not self.targets[pos][0].startswith('extractor'),
                      self.targets[pos][0] != 'commandCenter', distance(pos, aim)))
        elif self.attack and any(distance(point(u), aim) < 165 for u in army):
            self.index = (self.index + 1) % len(self.route)
            aim = self.route[self.index]
        # 只把能上前线的兵力计入渡海波次，已经空投到对岸的坦克就地参战。
        crossing = self.terrain is not None and not self.terrain.reachable(aim)
        garrison = {u['id'] for u in army if crossing and u['type'] in GROUND
                    and self.terrain.reachable(point(u))}
        mobile = len(army) - len(garrison)
        if self.rich and self.attack and mobile < wave / 4:
            self.attack = False
            self.push_deadline = tick + 14400
        if not army:
            self.attack = False
            return
        minimum = max(3, wave / 4) if self.rich and crossing else 1
        if mobile >= (wave if self.rich else wave / 4) or tick >= self.push_deadline and mobile >= minimum:
            self.attack = True
        if self.attack:
            if self.first_push is None:
                self.first_push = tick
        else:
            aim = self.stage
        ships = [u for u in army if u['type'] in FLEET]
        lead = min(ships, key=lambda u: distance(point(u), aim), default=None)
        # 舰艇受海岸阻挡时，解除护航以免战机反复折返。
        if lead and (self.lead_position is None or distance(point(lead), self.lead_position) > 100):
            self.lead_position = point(lead)
            self.lead_tick = tick
        at_front = {'sea': [], 'air': [], 'land': []}
        for u in army:
            role = u['type']
            guarding = u['id'] in garrison
            if self.attack and not guarding and distance(point(u), self.home) > 650:
                branch = 'sea' if role in FLEET else 'air' if role in WING else 'land'
                at_front[branch].append(point(u))
            fighter = role == 'heavyInterceptor'
            local = [v for v in enemy if (role == 'scout' or (v['type'] in AIR) == fighter)
                     and distance(point(u), point(v)) < (360 if role in FLEET else 240)]
            if local:
                target = min(local, key=lambda v: (v['type'] not in AA, v['type'] != 'commandCenter', v['hp']))
                yield dict(team=team, unit=u['id'], kind='focus', target=target['id'])
            else:
                # 空军先掩护推进中的舰艇，接近滩头后直接打击岸上目标。
                destination = aim
                if guarding:
                    destination = self.mine_front if self.rich and u['id'] % 2 else self.stage
                if (self.attack and role in WING and lead and tick - self.lead_tick < 1080
                        and distance(point(lead), aim) > 500 and distance(point(u), aim) > distance(point(lead), aim)
                        and distance(point(u), point(lead)) > 300):
                    destination = point(lead)
                yield movement_order(team, u['id'], 'attack', destination, *self.bounds)
        self.front.update(branch for branch, positions in at_front.items() if positions)
        # 只有同一艘前出舰艇附近同时有陆军和空军才计为协同。
        if any(all(any(distance(ship, pos) <= 360 for pos in at_front[branch])
                   for branch in ('air', 'land')) for ship in at_front['sea']):
            self.joint_ticks += 1
