"""通过真实对局优化经济和海陆空协同的双隐层策略。"""
from collections import Counter
from math import cos, sin

import numpy as np

from commander import distance, point

AIR = {'c_helicopter', 'gunShip', 'bomber', 'heavyInterceptor', 'c_interceptor',
       'lightGunship', 'missileAirship', 'aaBeamGunship', 'amphibiousJet', 'dropship', 'fireBee'}
AA = {'c_antiAirTurretT3', 'c_antiAirTurret', 'c_antiAirTurretT2', 'antiAirTurretFlak', 'missileTank',
      'aaBeamGunship', 'heavyAAShip', 'mechMissile', 'mechHeavyMissile'}
WING = {'lightGunship', 'c_helicopter', 'heavyInterceptor', 'gunShip', 'bomber','fireBee'}
FLEET = {'battleShip', 'missileShip', 'attackSubmarine', 'heavyBattleship', 'heavyAAShip','heavyMissileShip'}
GROUND = {'c_tank', 'heavyTank', 'c_artillery'}
ARMOR = GROUND | {'hoverTank', 'heavyHoverTank', 'scout','experimentalHoverTank'}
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
    weights = expand(weights)
    if weights.shape != (SIZE,) or weights.dtype.kind != 'f' or not np.isfinite(weights).all():
        raise ValueError('战术网络参数无效')
    params = []
    offset = 0
    for shape in SHAPES:
        end = offset + int(np.prod(shape))
        params.append(weights[offset:end].reshape(shape))
        offset = end
    return params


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
        reached = np.zeros_like(land)
        if land.any():
            start = np.unravel_index(np.where(land, radius, np.inf).argmin(), land.shape)
            stack = [start]
            reached[start] = True
            while stack:
                y, x = stack.pop()
                for j, i in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                    if 0 <= i < cols and 0 <= j < rows and land[j, i] and not reached[j, i]:
                        reached[j, i] = True
                        stack.append((j, i))

        def footprint(mask, size):
            windows = np.lib.stride_tricks.sliding_window_view(np.pad(mask, size//2), (size, size))
            return windows.all(axis=(-1, -2))

        def points(mask):
            return [((int(x)+.5)*dx, (int(y)+.5)*dy) for y, x in zip(*np.where(mask))]

        self.reached = reached
        self.dx, self.dy = dx, dy
        self.mines = {tuple(q) for q in state['resources'] if self.reachable(q)}
        self.fields = points(footprint(land, 5) & (radius > 650) & (xx % 3 == 0) & (yy % 3 == 0))
        self.sites = points(footprint(reached & ((cells & 2) != 0), 5) & (radius < 540))
        shore = np.lib.stride_tricks.sliding_window_view(np.pad(reached, 5), (11, 11)).any(axis=(-1, -2))
        self.docks = points(footprint(water, 5) & shore & (radius < 900))
        self.water = float(water.mean())

    def reachable(self, pos):
        # 矿点和建筑中心可能不可通行，检查相邻格能否从基地步行到达。
        i, j = int(pos[0]/self.dx), int(pos[1]/self.dy)
        return self.reached[max(0, j-1):j+2, max(0, i-1):i+2].any()


class Squadron:
    def __init__(self, weights):
        self.params = decode(weights)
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
        self.strikes = {}
        self.raids={}
        self.last_seen={}
        self.salvo=0
        self.end=0
        self.shots=0
        self.burst=11
        self.history={}
        self.next_exp=0
        self.outpost = {}
        self.ports = []
        self.resources = []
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
        self.home = point(base)
        x, y = self.home
        opposite = (state['width'] - x, state['height'] - y)
        mirrors = [opposite, (x, opposite[1]), (opposite[0], y)]
        self.route = [p for p in mirrors if distance(p, self.home) > 500] or [opposite]
        self.route.extend(sorted((p for p in state['resources'] if distance(p, self.home) > 500),
                                 key=lambda p: -distance(p, self.home)))
        self.resources = [tuple(q) for q in state['resources']]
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
            rear = (q for q in self.terrain.sites if self.depth(q) < 80 and 100 <= distance(q, self.home) < 370
                    and all(distance(q, p) > 80 for p in state['resources']))
            for q in sorted(rear, key=lambda p: distance(p, self.home) + 1.6*self.depth(p)):
                if all(max(abs(q[0]-p[0]),abs(q[1]-p[1])) >= 110 for p in self.reserved.values()):
                    key = ('nukeLauncherC','antiNukeLauncherC','extra1','extra2','extra3')[len(self.reserved)]
                    self.reserved[key] = q
                    if len(self.reserved) == 5:
                        break
        resources = self.terrain.mines if self.terrain else state['resources']
        local = sum(distance(self.home, q) < 600 for q in resources)
        self.rich = local >= 8
        if self.rich:
            self.push_deadline = 49000
            self.mine_front = max((p for p in resources if distance(self.home, p) < 600),
                                  key=lambda p: distance(self.home, p))
        self.workers = min(5, max(2, local))
        # 从对角出生位附近的密集矿区切入，避免先绕到无人侧翼。
        pools = [p for p in state['resources'] if distance(p, self.home) > 950]
        if pools and self.rich and not self.island:
            target = min(pools, key=lambda p: distance(p, opposite) - 70 * sum(
                distance(p, q) < 180 for q in pools))
            close=[tuple(q) for q in pools if distance(q,target)<210]
            target=min(close,key=lambda q:sum(distance(q,v) for v in close))
            self.route.insert(0, target)
            for guess in mirrors[1:][::-1]:
                group = [q for q in self.resources if distance(q,guess)<600 and distance(q,target)>850]
                if len(group)>=7:
                    self.ports.append(min(group,key=lambda q:sum(distance(q,v) for v in group)))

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
            if 'experimentalLandFactory' in (action,other):gap=120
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
            valuable = action in SILO_COST or action=='experimentalLandFactory' or action.startswith('fabricator')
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
            reserved = [pos for role, pos in self.reserved.items() if role != action and not (action=='nukeLauncherC' and role.startswith('extra'))]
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
            if u['building'] and distance(point(u),self.home)>600:self.last_seen[point(u)]=(u['type'],tick)
        for pos in list(self.last_seen):
            if tick-self.last_seen[pos][1]>34000 or (self.last_seen[pos][1]!=tick and any(distance(point(v),pos)<190 for v in own)):del self.last_seen[pos]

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
        # 开局只选一次，避免资金波动导致首座工厂反复切换。
        if self.opening is None:
            factory = 'airFactory' if self.island or bomb >= .6 else 'landFactory'
            self.opening = factory, int(360 * (tech - 2)), max(2, round(wave / 6))
        factory, build_tick, group = self.opening
        rush = not self.rich and tick < 6300
        air_ready = advanced >= 3 if self.rich else tick >= (6300 if self.island else 12000)
        orders = []
        special = self.terrain is not None
        threatened = any(role == 'nukeLauncherC' for role, _ in self.targets.values())
        drop = special and self.terrain.fields and advanced >= tech / 2 and counts['landFactory']
        # 只跟踪接单机场，队列清空或机场被摧毁后允许其他机场补产。
        if not any(u['id'] == self.transport_factory and u.get('queued') for u in own):
            self.transport_factory = None
        occupied = {point(u): u['type'] for u in player['units'] if u['building']}
        for u in own:
            if u.get('busy') and u['id'] in self.pending:
                action, site, cost = self.pending[u['id']]
                if all(distance(site, b) > 40 for b in occupied):
                    occupied[site] = action
                    counts[action] += 1
                    cash -= cost
        reserve = None
        boom = tick<34000
        engineers = [u for u in own if u['type']=='combatEngineer']
        for u in engineers:
            if u['id'] not in self.outpost and self.ports:
                self.outpost[u['id']] = min(self.ports,key=lambda q:sum(distance(point(v),q)<300 for v in own if v['building'])+4*sum(self.outpost.get(v['id'])==q for v in engineers))
        rush_eng = self.ports and tick<12600 and len(engineers)<len(self.ports)
        local_mines=sum(u['type'].startswith('extractor') and distance(self.home,point(u))<700 for u in own)
        self.burst = max(10,min(14,round(wave)))
        silo_limit = 4
        target_wing = max(4,round(wave/2)) + min(12, advanced//3)
        army_floor = 12500 if len(wing)<target_wing or counts['nukeLauncherC']>=silo_limit else 51000
        if special and counts['builder'] and tick >= self.next_silo:
            if not counts['antiNukeLauncherC'] and (threatened or counts['nukeLauncherC'] and advanced >= 10 and cash>18000):
                reserve = 'antiNukeLauncherC'
            elif advanced>=8 and tick>41000 and counts['nukeLauncherC']<silo_limit and cash>46000:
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
        for u in sorted(own, key=lambda v: (v['type'] not in SILO_COST, v['type']!='combatEngineer', v['type']!='landFactory' or len(engineers)>=len(self.ports), v['type']!='builder' or tick>=17000,not v['type'].startswith('extractor'),
                                           v['type'] != 'builder')):
            if u['type']=='nukeLauncherC' and self.end>=tick and u.get('ammo'):continue
            if u.get('busy') or u.get('queued') or not u.get('options'):
                continue
            role = u['type']
            aa = sum(counts[k] for k in ('c_antiAirTurret', 'c_antiAirTurretT2', 'c_antiAirTurretT3', 'antiAirTurretFlak'))
            guns = sum(n for k, n in counts.items() if k.startswith('c_turret'))
            if role=='combatEngineer' and u['id'] in self.outpost:
                center=self.outpost[u['id']]
                spots=[q for q in self.resources if distance(q,center)<300 and tick>=self.tried.get(q,0)
                       and all(distance(b,q)>28 for b in occupied) and all(distance(point(e),q)>260 for e in enemy)]
                guards=[r for q,r in occupied.items() if distance(q,center)<380]
                localguns=sum(r.startswith('c_turret') for r in guards)
                localaa=sum(r.startswith('c_antiAir') for r in guards)
                localeco=sum(r.startswith('extractor') for r in guards)
                action='extractorT1'
                if not localguns and (localeco or tick>18000):action='c_turret_t2_gun'
                elif not localaa and localeco>=3:action='c_antiAirTurret'
                elif localguns<2 and localeco>=4:action='c_turret_t2_gun'
                elif localaa<2 and localeco>=6:action='c_antiAirTurret'
                elif localeco>=6 and 'repairbay' not in guards:action='repairbay'
                elif localeco>=8 and 'laserDefence' not in guards:action='laserDefence'
                elif localeco>=8 and localguns<4:action='c_turret_t2_gun'
                elif localeco>=9 and localaa<3:action='c_antiAirTurret'
                elif localeco>=10 and cash>65000 and guards.count('experimentalLandFactory')<3:action='experimentalLandFactory'
                if action not in u['options']:continue
                if action=='extractorT1':
                    if not spots:continue
                    site=min(spots,key=lambda q:distance(q,point(u)))
                else:
                    land=(q for q in self.terrain.fields if distance(q,center)<350 and tick>=self.tried.get(q,0) and all(distance(q,b)>58 for b in self.resources) and self.fits(q,action,occupied))
                    site=min(land,key=lambda q:distance(q,center)+.16*distance(q,self.route[0]),default=None)
                    if not site:continue
                cost=u['options'][action]
                if cash<cost:continue
                self.tried[site]=tick+2700
                self.pending[u['id']]=action,site,cost
                occupied[site]=action
                orders.append(dict(team=player['team'],unit=u['id'],kind='build',type=action,x=site[0],y=site[1]))
                cash-=cost
                continue
            if role == 'builder':
                # 同轮升级和先前工程车的开支都要从扩建预算中扣除。
                expand_ready = not self.rich or advanced >= 10 or cash >= 5000
                local=Counter(v for q,v in occupied.items() if distance(q,self.home)<650)
                defenses=sum(n for k,n in local.items() if k.startswith('c_turret'))
                flak=sum(n for k,n in local.items() if k.startswith('c_antiAir'))
                if reserve and reserve in u['options'] and counts[reserve]<(silo_limit if reserve=='nukeLauncherC' else 1):
                    action = reserve
                elif rush and tick >= build_tick and not counts[factory] and factory in u['options']:
                    action = factory
                elif free and local_mines < 12 and (local_mines < 5 or counts['landFactory'] or not self.ports) and (tick < 17000 or cash > 2400 or mines < 5):
                    action = 'extractorT1'
                elif self.ports and mines >= 4 and not counts['landFactory']:
                    action='landFactory'
                elif rush_eng and tick < 10200:
                    continue
                elif tick>=7600 and defenses < (3 if tick<37000 else min(7,4+round(guard/4))):
                    action='c_turret_t1'
                elif tick>=9000 and flak < (1 if tick<14000 else 2 if tick<36000 else min(6,3+round(guard/4))):
                    action='c_antiAirTurret'
                elif advanced>=11 and (not counts['airFactory'] or cash>army_floor+2000 and counts['airFactory']<min(round(factories),1+advanced//6)):
                    action='airFactory'
                elif boom:continue
                elif tick>=self.next_exp and advanced>=8 and (cash>58000 or counts['nukeLauncherC']>=3 and cash>24000) and counts['experimentalLandFactory']<min(4,round(factories)) and 'experimentalLandFactory' in u['options']:
                    action='experimentalLandFactory'
                elif advanced>=5 and local['repairbay']<2 and cash>3000:action='repairbay'
                elif advanced>=5 and local['laserDefence']<2 and cash>3000:action='laserDefence'
                elif cash>65000 and counts['nukeLauncherC']>=3 and counts['airFactory']<min(10,3+round(factories)):action='airFactory'
                elif cash>90000 and counts['nukeLauncherC']>=4 and sum(n for k,n in counts.items() if k.startswith('fabricator'))<6: action='fabricatorT1'
                else:
                    continue
            elif role in SILO_COST and u.get('ammo', 0) < (4 if role=='nukeLauncherC' else 2):
                action = 'upgrade:_0'
            elif role == 'commandCenter' and (not counts['builder'] or counts['builder'] < self.workers and (tick < 9000 or cash > 3500)):
                action = 'builder'
            elif rush_eng and role.startswith('extractor'):
                continue
            elif role == 'extractorT1' and cash > (1300 if tick < 14000 else 2400) and (mines >= threshold or not free or tick > 11000):
                action = 'extractorT2'
            elif role == 'extractorT2' and cash > (14500 if advanced>=8 and counts['c_turret_t3_gun']<2 else 3900) and (not self.ports or engineers or tick > 19000):
                action = 'extractorT3'
            elif role == 'extractorT3' and cash > 16500 and tick>=49000 and distance(self.home,point(u))<600:
                action = 'extractorT3_overclocked'
            elif role == 'c_turret_t1':
                action = 'c_turret_t2_gun' if sum(v.startswith(('c_turret_t2_gun','c_turret_t3_gun')) and distance(q,self.home)<600 for q,v in occupied.items()) < 3 else 'c_turret_t1_artillery'
            elif role == 'c_turret_t2_gun' and cash > 11000 and (distance(self.home,point(u))<600 or counts['c_turret_t3_gun']>=1):
                action = 'c_turret_t3_gun'
            elif role == 'c_antiAirTurretT2' and cash > 12000 and (counts['c_turret_t3_gun']>0):
                action = 'c_antiAirTurretT3'
            elif role == 'laserDefence' and cash > 3500:
                action = 'upgrade:102'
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
                if self.rich and 'upgrade:110' in u['options']:
                    action='upgrade:110'
                elif self.rich and counts['attackSubmarine']*2 < counts['heavyBattleship']:
                    action='attackSubmarine'
                elif self.rich and counts['heavyMissileShip']*2<counts['heavyBattleship'] and 'heavyMissileShip' in u['options']:
                    action='heavyMissileShip'
                elif self.rich:
                    action='heavyBattleship'
                elif counts['missileShip'] * (1 + guard / 6) <= counts['battleShip']:
                    action = 'missileShip'
                elif counts['attackSubmarine'] * 3 < counts['battleShip']:
                    action = 'attackSubmarine'
                else:
                    action = 'battleShip'
            elif role=='experimentalLandFactory':
                if cash<48000 and counts['nukeLauncherC']<silo_limit:continue
                action='fireBee' if counts['fireBee'] < max(1,bomb*2)*(1+counts['experimentalHoverTank']) else 'experimentalHoverTank'
            elif role=='landFactory' and not counts['commandCenter'] and counts['builder']<4:
                action='builder'
            elif role == 'landFactory' and not self.rich and tick < 13500:
                # 陆路连通时持续补轻坦，攒够前排再出远程炮兵。
                if self.terrain and not self.terrain.reachable(self.route[0]):
                    action = 'hoverTank'
                elif counts['c_tank'] >= 2*(1 + counts['c_artillery']) and 'c_artillery' in u['options']:
                    action = 'c_artillery'
                else:
                    action = 'c_tank'
            elif role == 'landFactory' and (mines > 7 or tick > 11000):
                if self.ports and len(engineers)<2*len(self.ports) and (tick<28000 or cash>18000):
                    action='upgrade:110' if 'upgrade:110' in u['options'] else 'combatEngineer'
                elif boom:
                    continue
                elif drop and counts['dropship'] and not counts['c_tank'] and not self.loaded:
                    action = 'c_tank'
                elif 'upgrade:110' in u['options']:
                    action = 'upgrade:110'
                elif self.rich:
                    continue
                elif counts['seaFactory'] or self.rich:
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
                elif (advanced >= 4 and tick >= self.next_scout and not counts['spyDrone']
                      and 'spyDrone' in u['options']):
                    action = 'spyDrone'
                elif boom:
                    continue
                elif self.rich and cash<army_floor:continue
                elif self.rich and counts['heavyInterceptor']*max(1.5,escort*.7) <= counts['bomber']:
                    action='heavyInterceptor'
                elif self.rich:
                    action='bomber'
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
            if action in ('bomber','heavyInterceptor') and advanced>=5 and not counts['c_turret_t3_gun'] and cash-cost<6500:continue
            if action != 'builder' and u['id'] not in empty_silos and not emergency:
                saving = SILO_COST[reserve] if reserve and not counts[reserve] and action != reserve else 0
                if action not in ('spyDrone','c_turret_t3_gun','c_antiAirTurretT3') and cash - cost < max(saving, sum(empty_silos.values())):
                    continue
            order = dict(team=player['team'], unit=u['id'], kind='produce', type=action)
            if role == 'builder':
                if action == 'extractorT1':
                    site = min(free, key=lambda q: distance(q, point(u)) + .4*distance(q, self.home))
                    free.remove(site)
                    self.tried[site] = tick + 2700
                    mines += 1
                else:
                    if action=='experimentalLandFactory':self.next_exp=tick+2700
                    if action == 'seaFactory':
                        self.next_dock = tick + 540
                    site = self.site(state, occupied, action)
                    if site is None:
                        if action=='experimentalLandFactory':self.next_exp=tick+8000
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
        if tick - self.last >= (180 if self.end>=tick else 360):
            self.last = tick
            if special:
                others = [u for u in player['units'] if u['side'] == 'other']
                specials=list(self.special_orders(player['team'], own, enemy, others))
                fired={o['unit'] for o in specials if o['kind']=='launch'}
                orders=[o for o in orders if o['unit'] not in fired]+specials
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
        for u in bases:
            self.history[point(u)]=(u['type'],self.last)
        for pos in list(self.history):
            if pos not in known and any(distance(point(v),pos)<190 for v in own):self.history.pop(pos)
        launchers=[u for u in own if u['type']=='nukeLauncherC']
        stock=sum(u.get('ammo',0) for u in launchers)
        if self.last>self.end and (stock>=self.burst or stock>=len(launchers)*4 and stock>=8 and (self.last>120000 or len(launchers)>=3)):
            self.salvo+=1
            self.end=self.last+1800
            self.shots=0
        for silo in own:
            if 'ammo' not in silo:continue
            uid=silo['id']
            spent=self.ammo.get(uid,0)-silo['ammo']
            if spent>0:self.confirmed[silo['type']+'_spent']+=spent
            self.ammo[uid]=silo['ammo']
            if self.last>self.end or not silo.get('canLaunch'):continue
            primary=self.route[0]
            head=self.route[1]
            shields=[q for q,(k,t) in self.history.items() if k=='antiNukeLauncherC']
            hqs=[q for q,(k,t) in self.history.items() if k=='commandCenter']
            if hqs:head=hqs[0]
            factories=[q for q,(k,t) in self.history.items() if 'Factory' in k]
            newest=sorted(factories,key=lambda q:-self.history[q][1])
            mid=tuple((x+y)/2 for x,y in zip(primary,head))
            options=[primary,head]+shields[:2]+[primary,head,mid]+newest[:6]+self.ports
            if self.salvo>=2:options=[primary,head]+shields[:1]+newest[:7]+self.ports
            if self.shots<4:options=[primary,head]+shields[:2]
            choices=[q for q in options if distance(point(silo),q)>360 and all(distance(point(v),q)>270 for v in (*own,*others))]
            if choices:
                target=choices[self.shots%len(choices)]
                self.shots+=1
                self.strikes[target]=self.last
                yield dict(team=team,unit=uid,kind='launch',x=target[0],y=target[1])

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
        self.targets = {pos:info for pos,info in self.targets.items() if all(t+1700 > tick or info[1] > t+1700 or distance(q,pos)>210 for q,t in self.strikes.items())}
        for u in enemy:
            if u['building'] and (u['type'] in SILO_COST or distance(self.home, point(u)) > 500):
                self.targets[point(u)] = (u['type'], tick)

    def maneuver(self, team, own, enemy, wave, tick):
        army = [u for u in own if u['type'] in WING | ARMOR | FLEET]
        if False:
            raid = [u for u in army if u['type']=='bomber']
            ready = [u for u in raid if u['id'] not in self.raids]
            if len(ready)>=max(5,min(18,round(wave*.9))) or (tick>125000 and len(ready)>=3):
                targets=[p for p,(role,t) in self.last_seen.items() if role in ('antiNukeLauncherC','commandCenter')]
                aim=min(targets,key=lambda q: (self.last_seen[q][0]!='antiNukeLauncherC',distance(q,self.home)),default=(self.route[0] if tick<65000 else self.route[self.scout_index]))
                for u in ready:self.raids[u['id']]=aim
                self.first_push=self.first_push or tick
            for u in raid:
                if u['id'] not in self.raids:
                    dest=self.home
                    if distance(dest,point(u))>150:yield dict(team=team,unit=u['id'],kind='move',x=dest[0],y=dest[1])
                    continue
                aim=self.raids[u['id']]
                if tick>=70000 and self.last_seen and aim not in self.last_seen:
                    aim=min(self.last_seen,key=lambda q:(self.last_seen[q][0]!='antiNukeLauncherC',self.last_seen[q][0]!='commandCenter',distance(point(u),q)))
                    self.raids[u['id']]=aim
                targets=[v for v in enemy if v['building'] and distance(point(v),aim)<490]
                if targets:
                    target=min(targets,key=lambda v:(v['type']!='antiNukeLauncherC',v['type']!='commandCenter',not v['type'].startswith('extractor'),distance(aim,point(v))))
                    self.raids[u['id']]=point(target)
                    yield dict(team=team,unit=u['id'],kind='focus',target=target['id'])
                else:
                    if distance(aim,point(u))<170:
                        aim=min(self.last_seen,key=lambda q:distance(point(u),q),default=self.route[self.index]); self.raids[u['id']]=aim
                    yield dict(team=team,unit=u['id'],kind='move',x=aim[0],y=aim[1])
            army=[u for u in army if u['type']!='bomber']
        wave=max(3,round(wave*.60))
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
        if self.rich and self.attack and mobile < 2:
            self.attack = False
            self.push_deadline = tick + 14400
        if not army:
            self.attack = False
            return
        minimum = max(3, wave / 2) if self.rich and crossing else 1
        if mobile >= (wave if self.rich else wave / 4) or tick >= self.push_deadline and mobile >= minimum:
            self.attack = True
        if self.end>tick-1000 and self.salvo:self.attack=False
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
            local = [v for v in enemy if (role in ('scout','fireBee','experimentalHoverTank') or (v['type'] in AIR) == fighter)
                     and distance(point(u), point(v)) < (360 if role in FLEET else 110 if role=='bomber' else 240)]
            if local:
                target = min(local, key=lambda v: (v['type'] not in AA, v['type'] != 'commandCenter',v['hp']))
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
                if role=='bomber' and self.attack and self.last < 90000:destination=self.route[0]
                yield dict(team=team, unit=u['id'], kind='move' if role=='bomber' and self.attack and distance(point(u),destination)>180 else 'attack', x=destination[0], y=destination[1])
        self.front.update(branch for branch, positions in at_front.items() if positions)
        # 只有同一艘前出舰艇附近同时有陆军和空军才计为协同。
        if any(all(any(distance(ship, pos) <= 360 for pos in at_front[branch])
                   for branch in ('air', 'land')) for ship in at_front['sea']):
            self.joint_ticks += 1
