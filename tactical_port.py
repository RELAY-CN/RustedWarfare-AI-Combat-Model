"""双港经济、纵深防御和海陆空协同，供旧权重与扩展网络共用。"""
from collections import Counter
from math import cos, sin

import numpy as np

from commander import distance, point
from fronts import movement_order
from roster import recruit, can_target
from tactical import (AA, AIR, DEFENSES, SILO_COST, Terrain, Squadron as BaseSquadron,
                      decode, expand, SHAPES, SIZE)

__all__ = ['Squadron', 'Terrain', 'decode', 'expand', 'SHAPES', 'SIZE']
FACTORIES = ('landFactory', 'airFactory', 'seaFactory', 'mechFactory')
MINE_RADIUS = 360  # 前线据点的支援半径，也用于识别相邻的中场矿。
BUILD_RADIUS = 1150
REPAIR_RANGE = 230
BASE_RADIUS = 530  # 生存模式只为主基地附近的矿井和防线安排升级。
FLAGSHIP_COST = 6000  # 原版船厂在余额不足时隐藏重型战舰报价。


class Squadron(BaseSquadron):
    def __init__(self, weights, *, roster, fronts):
        super().__init__(weights)
        self.roster = roster
        self.fronts = fronts
        self.strikes = {}
        self.salvo = 0
        self.end = 0
        self.shots = 0
        self.burst = 11
        self.history = {}
        self.next_exp = 0
        self.outpost = {}
        self.ports = []
        self.resources = []
        self.mine_sites = []
        self.center_mine = None
        self.allied_center = False
        self.board_tick = 0
        self.dock_ids = set()
        self.air_gap = False

    def strategy(self, player, own, enemy, counts, wing, nearby, tick, advanced, mines):
        features = np.array([tick/60000, player['credits']/8000, advanced/10, mines/12, len(wing)/24,
                             len(nearby)/6, sum(u['type'] in AIR for u in nearby)/4])
        plan = self.plan(features)
        # 旧版只预测前七项；新增倍率取中性值，保留原来的核井和齐射上限。
        return (*plan, 1, 1, 1, 1, 4, max(10, min(14, round(plan[0]))), 1)

    def deploy(self, state, own):
        base = next((u for u in own if u['type'] == 'commandCenter'), own[0])
        self.home = point(base)
        self.bounds = state['width'], state['height']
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
            self.air_gap = not self.terrain.reachable(opposite) and not self.terrain.hover_near(opposite, MINE_RADIUS)
            self.island |= self.terrain.water > .15 and not self.terrain.reachable(opposite) and len(self.terrain.mines) <= 4
            if not self.terrain.docks:
                self.dock_attempt = 30
        self.stage = (.78*x + .11*state['width'], .78*y + .11*state['height'])
        self.rally = self.stage
        # 以朝向地图中心的投影区分前后排。在内侧为发射井和反核设施预留用地。
        length = max(1, distance(self.stage, self.home))
        self.forward = ((self.stage[0]-x)/length, (self.stage[1]-y)/length)
        self.reserved = {}
        if state.get('mode') == 'survival':
            # 生存关保护总部，收紧防线以覆盖从侧后方刷出的波次，近矿优先。
            self.stage = self.rally = (x + min(70, length)*self.forward[0], y + min(70, length)*self.forward[1])
            resources = self.terrain.mines if self.terrain else self.resources
            self.mine_sites = sorted((q for q in resources if distance(self.home, q) < BASE_RADIUS),
                                     key=lambda q: (distance(self.home, q), q))
            return
        if self.terrain and len(self.terrain.sites) >= 100:
            rear = (q for q in self.terrain.sites if self.depth(q) < 80 and 100 <= distance(q, self.home) < 370
                    and all(distance(q, p) > 80 for p in state['resources']))
            for q in sorted(rear, key=lambda p: distance(p, self.home) + 1.6*self.depth(p)):
                if all(max(abs(q[0]-p[0]),abs(q[1]-p[1])) >= 110 for p in self.reserved.values()):
                    key = ('nukeLauncherC','antiNukeLauncherC','extra1','extra2','extra3')[len(self.reserved)]
                    self.reserved[key] = q
                    if len(self.reserved) == 5:
                        break
        resources = self.terrain.mines if self.terrain else self.resources
        local = sum(distance(self.home, q) < 600 for q in resources)
        self.rich = local >= 8
        center = state['width'] / 2, state['height'] / 2
        radius = 550 if self.island and not self.terrain else BUILD_RADIUS
        # 两岸的桥头矿可能超出本地派工圈。开矿、集结和推进共用陆路可达的候选点。
        midfield = not self.rich and self.terrain is not None
        self.mine_sites = [q for q in self.resources if (not self.terrain or q in resources) and (
            distance(self.home, q) < radius or midfield and distance(center, q) <= MINE_RADIUS)]
        if midfield:
            front_mines = sorted(
                (q for q in self.mine_sites if distance(self.home, q) > 650),
                key=lambda q: (distance(q, center), distance(self.home, q), q),
            )
            if front_mines:
                self.center_mine = front_mines[0]
                self.route = [*front_mines, *(p for p in self.route if tuple(p) not in front_mines)]
        if self.rich:
            self.push_deadline = 49000
            self.mine_front = max((p for p in resources if distance(self.home, p) < 600),
                                  key=lambda p: distance(self.home, p))
        self.workers = min(5, max(2, local, (len(self.mine_sites) + 1) // 2))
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

    def turret_range(self, role):
        # 旧宿主不提供射程时，以原版一级枪塔的覆盖范围保守布防。
        return self.roster.get(role, {}).get('range') or 165

    def holds_center(self, own):
        """友军中矿动工后即可继续推进，单纯派工仍需掩护。"""
        return self.allied_center or self.center_mine is not None and any(
            u['type'].startswith('extractor') and distance(point(u), self.center_mine) < 100 for u in own
        )

    def site(self, state, occupied, action, *, outpost=None):
        if self.terrain:
            sea = action == 'seaFactory'
            candidates = self.terrain.docks if sea else self.terrain.sites
            if sea:
                self.dock_attempt += 1
            # 防御塔前置，生产设施靠近基地。保留矿位和工厂出口。
            front = action.startswith(DEFENSES)
            valuable = action in SILO_COST or action=='experimentalLandFactory' or action.startswith('fabricator')
            anchor = self.stage if front else self.home
            if outpost:
                # 远矿只在同一片可达陆地上布防，炮塔射程至少覆盖矿井。
                anchor = outpost
                if action == 'airFactory':
                    candidates = [q for q in self.terrain.islet_sites if distance(q, anchor) <= 220]
                else:
                    reach = REPAIR_RANGE if action == 'repairbay' else self.turret_range(action)
                    candidates = [q for q in self.terrain.outposts if distance(q, anchor) <= reach]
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
                         if role in ('landFactory', 'mechFactory', 'airFactory') for dx in (-80, 80)}

            def rank(q):
                if sea and not self.rich:
                    # 海岸向外开口的船厂能更早接应侧矿，避免舰队绕过整座岛。
                    return q not in self.terrain.deep_docks, distance(q, self.route[0]) + .4 * distance(q, self.home)
                # 工厂横排，后方空间留给能源和发射井。
                if action in ('landFactory', 'mechFactory', 'airFactory'):
                    return distance(q, anchor) + .5*abs(q[1]-anchor[1]) + max(0, -self.depth(q)) - 100*(q in neighbors)
                return distance(q, anchor) + (max(0, self.depth(q))*3 if valuable else 0)

            for q in sorted(candidates, key=rank):
                if state['tick'] < self.tried.get(q, 0) or any(distance(q, b) < 90 for b in reserved):
                    continue
                if any(distance(q, b) <= 58 for b in state['resources']):
                    continue
                if self.fits(q, action, occupied):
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

    def mine_defense(self, state, builder, mines, occupied, hostile):
        # 由刚完工的工程车就近保护矿井，避免从后方反复派人穿过交战区。
        nearby = sorted(mines, key=lambda q: (q != self.center_mine, distance(q, point(builder))))
        for q in nearby:
            if distance(q, point(builder)) > 280:
                continue
            guards = [role for pos, role in occupied.items() if pos not in hostile and role.startswith(DEFENSES)
                      and distance(pos, q) <= (REPAIR_RANGE if role == 'repairbay' else self.turret_range(role))]
            guns = sum(role.startswith('c_turret') for role in guards)
            flak = any(role.startswith('c_antiAir') for role in guards)
            priorities = []
            if not guns:
                priorities.append('c_turret_t1')
            if not flak:
                priorities.append('c_antiAirTurret')
            if q == self.center_mine:
                if guns == 1:
                    priorities.append('c_turret_t1')
                if guns and flak and 'repairbay' not in guards:
                    priorities.append('repairbay')
            for action in priorities:
                if action in builder['options']:
                    site = self.site(state, occupied, action, outpost=q)
                    if site:
                        return action, site
        return None, None

    def _fortify(self, state, player, own, guard, defense, economy):
        """波次间补齐本部火力与维修，用近矿收入逐层升级防线。"""
        tick = state['tick']
        team = player['team']
        # 场景赠送的远方哨所不能充当总部防线。仍允许空闲的远端工人回援。
        local = [u for u in own if distance(point(u), self.home) < BASE_RADIUS]
        counts = Counter(u['type'] for u in local)
        occupied, cash = self._construction(state, player, own, counts)
        threats = [u for u in self.nearby_now if distance(point(u), self.home) < BASE_RADIUS]
        defenders = [u for u in own if u['combat'] and u['progress'] >= 1
                     and not self.roster.get(u['type'], {}).get('builder')]
        orders = []
        if defenders and tick - self.last >= 180:
            self.last = tick
            orders = self.fronts.orders(team, defenders, threats, self.home, self.stage, tick, *self.bounds, attack=False)

        site = next((q for q in self.mine_sites if tick >= self.tried.get(q, 0)
                     and all(distance(q, p) > 28 for p in occupied)
                     and all(distance(q, point(u)) > (u.get('range') or 0) + 50 for u in threats)), None)
        mines = sum(n for role, n in counts.items() if role.startswith('extractor'))
        towers = sum(n for role, n in counts.items() if role.startswith('c_turret'))
        flak = sum(n for role, n in counts.items() if role.startswith('c_antiAir'))
        heavy = counts['c_turret_t2_gun'] + counts['c_turret_t3_gun']
        first_line = max(3, min(7, round(guard / 2 + defense)))
        expansion = max(2, round(3 * economy))
        # 同一时间只给最急需的可用产线拨款。工人赶路时，空闲的塔和矿仍可升级。
        priorities = (
            (not counts['builder'], 'commandCenter', 'builder'),
            (not mines, 'builder', 'extractorT1'),
            (not flak, 'builder', 'c_antiAirTurret'),
            (towers < first_line, 'builder', 'c_turret_t1'),
            (flak == counts['c_antiAirTurret'], 'c_antiAirTurret', 'c_antiAirTurretT2'),
            (mines < expansion, 'builder', 'extractorT1'),
            (heavy < 2, 'c_turret_t1', 'c_turret_t2_gun'),
            (not counts['repairbay'], 'builder', 'repairbay'),
            (counts['builder'] < 2, 'commandCenter', 'builder'),
            (True, 'extractorT1', 'extractorT2'),
            (flak < 2, 'builder', 'c_antiAirTurret'),
            (True, 'c_antiAirTurret', 'c_antiAirTurretT2'),
            (not counts['laserDefence'], 'builder', 'laserDefence'),
            (towers < first_line + 3, 'builder', 'c_turret_t1'),
            (heavy < first_line, 'c_turret_t1', 'c_turret_t2_gun'),
            (True, 'builder', 'extractorT1'),
            (True, 'extractorT2', 'extractorT3'),
            (flak < first_line, 'builder', 'c_antiAirTurret'),
            (counts['repairbay'] < 3, 'builder', 'repairbay'),
            (counts['laserDefence'] < 3, 'builder', 'laserDefence'),
            (towers < 2 * first_line, 'builder', 'c_turret_t1'),
            (True, 'c_turret_t1', 'c_turret_t1_artillery'),
            (True, 'c_turret_t2_gun', 'c_turret_t3_gun'),
            (True, 'c_antiAirTurretT2', 'c_antiAirTurretT3'),
            (True, 'c_turret_t1_artillery', 'c_turret_t2_artillery'),
        )
        for needed, role, action in priorities:
            mining = action == 'extractorT1'
            if not needed or mining and not site:
                continue
            workers = own if role == 'builder' else local
            actor = min((u for u in workers if u['type'] == role and u['progress'] >= 1
                         and not u.get('busy') and not u.get('queued')),
                        key=lambda u: distance(point(u), site if mining else self.home), default=None)
            if not actor:
                continue
            cost = (actor.get('options') or {}).get(action)
            if cost is None:
                # 低余额会隐藏报价。达到整机图鉴价格后仍无此选项时，允许下一条产线工作。
                if cash < self.roster.get(action, {}).get('credits', 0):
                    break
                continue
            if cash < cost:
                break
            order = dict(team=team, unit=actor['id'], kind='produce', type=action)
            if role == 'builder':
                pos = site if mining else self.site(state, occupied, action)
                if pos is None:
                    continue
                self.pending[actor['id']] = action, pos, cost
                self.tried[pos] = tick + 1800
                order.update(kind='build', x=pos[0], y=pos[1])
            orders.append(order)
            break
        return orders

    def orders(self, state, player, choose):
        own = [u for u in player['units'] if u['side'] == 'own']
        if not own:
            return []
        if self.home is None:
            self.deploy(state, own)
        self.allied_center = self.center_mine in state.get('allied_mines', ())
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
        outlying = [point(u) for u in own if not self.rich and self.terrain and u['type'].startswith('extractor')
                    and u['progress'] >= 1 and distance(point(u), self.home) > 650]
        watch = set(outlying)
        if self.center_mine:
            watch.add(self.center_mine)
        mine_threats = {u['id'] for u in enemy if any(distance(q, point(u)) < MINE_RADIUS for q in watch)}
        nearby = [u for u in enemy if distance(self.home, point(u)) < 800 or u['id'] in mine_threats]
        wing = [u for u in own if u['combat'] and u.get('airborne')]
        aircraft = {'airborne': True}
        income = player.get('income') or 0
        # 海岛靠工程船扩张后也能供养重型编队，避免远处单架敌机挤掉升级和轰炸机。
        heavy = self.rich or income >= 180
        air_threats = [u for u in enemy if not heavy and u.get('airborne') and u.get('can_attack')]
        air_cover = sum(can_target(v, aircraft) for v in wing)
        counts = Counter(u['type'] for u in own)
        # 只限制连续失败次数，完整建成后即使船厂被摧毁也能重新选址。
        docks = {u['id'] for u in own if u['type'] == 'seaFactory' and u['progress'] >= 1}
        if docks - self.dock_ids:
            self.dock_attempt = 0
        self.dock_ids = docks
        advanced = sum(u['type'].startswith('extractorT3') and u['progress'] >= 1 for u in own)
        mines = sum(n for k, n in counts.items() if k.startswith('extractor'))
        (wave, guard, factories, tech, threshold, escort, bomb, self.aggression, defense,
         economy, air, silo, burst, expansion) = self.strategy(
            player, own, enemy, counts, wing, nearby, tick, advanced, mines)
        self.recall = max(0.0, defense - 1.25) * 0.5
        self.nearby_now = nearby
        if state.get('mode') == 'survival':
            return self._fortify(state, player, own, guard, defense, economy)
        # 开局只选一次，避免资金波动导致首座工厂反复切换。
        if self.opening is None:
            # 中矿已经过陆路筛选，先用陆厂驻军，隔水目标才优先船厂。
            factory = 'airFactory' if not self.center_mine and (self.island or bomb >= .6) else 'landFactory'
            if (self.center_mine and can_target(self.roster.get('mechGun'), {})
                    and can_target(self.roster.get('mechMissile'), aircraft)
                    and any('mechFactory' in (u.get('options') or {}) for u in own if u['type'] == 'builder')):
                factory = 'mechFactory'
            if (not self.rich and self.terrain and (self.island or self.terrain.water > .5) and self.terrain.docks
                    and not self.terrain.reachable(self.route[0])):
                factory = 'seaFactory'
            self.opening = factory, int(360 * (tech - 2)), max(2, round(wave / 6))
        factory, build_tick, group = self.opening
        rush = not self.rich and tick < 6300
        # 高水域连通图仍需在前线抢矿后尽早接入空军。
        water_heavy = self.island or bool(self.terrain and self.terrain.water > .5)
        air_ready = (advanced >= 3 and (advanced >= 8 or nearby) if self.rich
                     else tick >= (6300 if water_heavy else 12000))
        orders = []
        special = self.terrain is not None
        threatened = any(role == 'nukeLauncherC' for role, _ in self.targets.values())
        crossing = special and not self.terrain.reachable(self.route[0])
        drop = (special and self.terrain.fields and counts['landFactory']
                and (advanced >= tech / 2 or crossing and tick >= 18000))
        # 只跟踪接单机场，队列清空或机场被摧毁后允许其他机场补产。
        if not any(u['id'] == self.transport_factory and u.get('queued') for u in own):
            self.transport_factory = None
        occupied, cash = self._construction(state, player, own, counts)
        hostile = {point(u) for u in enemy if u['building']}
        reserve = None
        boom = self.rich and tick < 34000
        engineers = [u for u in own if u['type']=='combatEngineer']
        for u in engineers:
            if u['id'] not in self.outpost and self.ports:
                self.outpost[u['id']] = min(self.ports,key=lambda q:sum(distance(point(v),q)<300 for v in own if v['building'])+4*sum(self.outpost.get(v['id'])==q for v in engineers))
        rush_eng = self.ports and tick<12600 and len(engineers)<len(self.ports)
        local_mines=sum(u['type'].startswith('extractor') and distance(self.home,point(u))<700 for u in own)
        opening_mines = rush and local_mines > 0 and counts['extractorT1'] >= 2
        self.burst = int(max(4, min(16, round(burst))))
        silo_limit = max(1, min(6, round(silo)))
        target_wing = max(3, round(wave * air / 2)) + min(12, advanced//3)
        army_floor = 12500 if len(wing)<target_wing or counts['nukeLauncherC']>=silo_limit else 51000 * economy
        if special and counts['builder'] and tick >= self.next_silo:
            if not counts['antiNukeLauncherC'] and (threatened or counts['nukeLauncherC'] and advanced >= 10 and cash>18000):
                reserve = 'antiNukeLauncherC'
            elif (not counts['nukeLauncherC'] and counts['airFactory'] and (
                    self.ports and advanced >= 8 and tick > 41000 or
                    not self.rich and income >= 300 * economy and tick >= 24000)):
                # 双港和海岛的持续造舰会让余额长期低于首座核井报价。
                reserve = 'nukeLauncherC'
            elif advanced>=8 and tick>41000 and counts['nukeLauncherC']<silo_limit and cash>46000 * economy:
                reserve = 'nukeLauncherC'
        # 第一枚弹药优先。远处的侦察兵或敌舰不应反复打断储备。
        empty_silos = {u['id']: 11000 if u['type'] == 'nukeLauncherC' else 4000 for u in own
                       if u['type'] in SILO_COST and not u.get('ammo') and not u.get('queued')}
        emergency = any(distance(point(u), self.home) < 320 for u in nearby)
        # 连悬浮单位也无法通过的地形，只按网络给出的驻防规模保留本地兵力。
        guard_ready = (self.air_gap and not emergency and
                       sum(u['combat'] and not u.get('airborne') for u in own) >= max(3, round(guard), mines, len(nearby)))
        # 扩矿后需要舰队掩护。船厂正在生产或模组没有该舰时，不冻结其他产线。
        fleet = (self.island and not self.rich and heavy and not emergency and not guard_ready
                 and counts['heavyBattleship'] < min(3, int(income / 150))
                 and 'heavyBattleship' in self.roster)
        shipyard = next((u for u in own if fleet and u['type'] == 'seaFactory' and not u.get('queued')
                         and not u.get('busy') and u.get('options')
                         and (cash < FLAGSHIP_COST or 'heavyBattleship' in u['options']
                              or 'upgrade:110' in u['options'])), None)
        if shipyard and reserve == 'nukeLauncherC' and not counts['heavyBattleship']:
            reserve = None
        saving_for_ship = shipyard and not {'upgrade:110', 'heavyBattleship'} & shipyard['options'].keys()
        if (reserve and cash >= SILO_COST[reserve] and not any(
                reserve in (u.get('options') or {}) for u in own if u['type'] == 'builder')):
            # 禁核房或模组没有对应报价时，立即释放预算。
            reserve = None
            self.next_silo = tick + 2400
        # 资金不足时宿主隐藏升级动作；达到报价仍不可选时不得一直冻结生产。
        upgrade = None
        save_mine = False
        if not self.rich and not advanced and not emergency and not mine_threats and tick >= 7200:
            ready = [u for u in own if u['type'] == 'extractorT2' and not u.get('busy') and u['progress'] >= 1]
            if ready and not any(u['type'] == 'extractorT2' and u.get('queued') for u in own):
                # 报价按账面余额显示，扣掉在途订单后才知道本轮能否真正升级。
                upgrade = min((u for u in ready if (u.get('options') or {}).get('extractorT3', np.inf) <= cash),
                              key=lambda u: distance(point(u), self.home), default=None)
                # 双矿首轮救援后主动攒钱，避免每次刚够买轻型机就把储备花掉。
                start = (1000 if mines >= 2 else 1800) * economy
                save_mine = upgrade is None and cash < 4000 and (cash >= start or mines >= 2 and tick >= 9000)
        footholds = [q for q in outlying if q in self.terrain.mines]
        self.rally = self.center_mine or min(footholds, key=lambda q: distance(q, self.home), default=self.stage)
        sites = self.mine_sites
        if footholds:
            # 依托已完工的矿井逐段扩张，前哨丢失后不再派工深入该方向。
            center = state['width'] / 2, state['height'] / 2
            limit = distance(self.home, center) + MINE_RADIUS
            screen = [point(u) for u in own if u['combat'] and can_target(u, {})]
            sites = [q for q in self.terrain.mines if q in self.mine_sites or (
                any(distance(q, p) < BUILD_RADIUS for p in footholds)
                and (self.depth(q) < limit or any(distance(q, p) < MINE_RADIUS for p in screen)))]
        coasts = {u['id']: self.terrain.coastal_mines(point(u)) for u in own
                  if special and not self.rich and u['type'] in ('seaFactory', 'builderShip')}
        # 不同海盆的工程船不能互相替班；同一轮新下单的船也占用该海盆的名额。
        ship_counts = Counter(coasts[u['id']] for u in own if u['type'] == 'builderShip' and u['id'] in coasts)
        candidates = set(sites).union(*coasts.values())
        vacant = {q for q in candidates if all(distance(q, b) > 28 for b in occupied)}
        # 敌人离开视野后仍给前线矿点留出撤离时间，避免连续派出工程车。
        for q in vacant:
            if any(distance(q, point(v)) < MINE_RADIUS for v in enemy):
                self.tried[q] = tick + 3600
        vacant = {q for q in vacant if tick >= self.tried.get(q, 0)}
        free = [q for q in sites if q in vacant]
        sea_jobs = vacant.difference(sites)
        # 矿区受袭且兵力不足一队时，先补能反击的单位，避免静态升级花光增援款。
        reinforce = not self.rich and bool(nearby) and sum(u['combat'] for u in own) < max(3, round(guard))
        relief = {role for role in FACTORIES if reinforce and self.roster.get(role, {}).get('factory')}
        grow = not self.rich and mines >= 4 and not emergency
        # 一条机甲产线连续生产约需 60/秒，额外留出前哨与扩矿的开支。
        capacity = min(round(factories), int(income / 75))
        expand_mechs = 0 < counts['mechFactory'] < capacity and not emergency and not guard_ready
        air_limit = min(round(factories * air), int(income / (70 if self.air_gap else 100)))
        # 最近的直射塔拦截近身单位，外侧炮塔才转为远程火炮。
        bridgehead = [u for u in own if self.center_mine and u['type'].startswith(('c_turret', 'c_antiAir'))
                      and distance(point(u), self.center_mine) <= self.turret_range(u['type'])]
        gun = min((u for u in bridgehead if u['type'].startswith('c_turret') and 'artillery' not in u['type']),
                  key=lambda u: (u['type'] == 'c_turret_t1', distance(point(u), self.center_mine)), default=None)

        def priority(u):
            role = u['type']
            return (role not in SILO_COST, u is not shipyard, role != 'builderShip', u is not upgrade,
                    role not in relief, u not in bridgehead,
                    expand_mechs and role != 'builder', grow and role != 'extractorT1', role != 'combatEngineer',
                    role != 'landFactory' or len(engineers) >= len(self.ports),
                    role != 'builder' or tick >= 17000, not role.startswith('extractor'), role != 'builder')

        for u in sorted(own, key=priority):
            if u['type']=='nukeLauncherC' and self.end>=tick and u.get('ammo'):continue
            if u.get('busy') or u.get('queued') or not u.get('options'):
                continue
            role = u['type']
            air_site = cover_site = None
            coast = coasts.get(u['id'], frozenset())
            if role=='combatEngineer' and u['id'] in self.outpost:
                center=self.outpost[u['id']]
                spots=[q for q in self.resources if distance(q,center)<300 and tick>=self.tried.get(q,0)
                       and all(distance(b,q)>28 for b in occupied) and all(distance(point(e),q)>260 for e in enemy)]
                guards = [r for q, r in occupied.items() if q not in hostile and distance(q, center) < 380]
                localguns=sum(r.startswith('c_turret') for r in guards)
                localaa=sum(r.startswith('c_antiAir') for r in guards)
                localeco=sum(r.startswith('extractor') for r in guards)
                action='extractorT1'
                if not localaa and localeco and (localguns or any(
                        v.get('airborne') and distance(point(v), center) < 550 for v in enemy)):
                    action = 'c_antiAirTurret'
                elif not localguns and (localeco or tick>18000):action='c_turret_t2_gun'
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
                if action == 'extractorT1':
                    if site in free:
                        free.remove(site)
                    sea_jobs.discard(site)
                self.tried[site]=tick+2700
                self.pending[u['id']]=action,site,cost
                occupied[site]=action
                orders.append(dict(team=player['team'],unit=u['id'],kind='build',type=action,x=site[0],y=site[1]))
                cash-=cost
                continue
            if (u['combat'] and 'landFactory' in u['options'] and not counts['commandCenter']
                    and not counts['landFactory'] and not counts['builder']):
                # 仅有可建造的战斗单位开局时，先建立能接替它派出工程车的产线。
                action = 'landFactory'
            elif role == 'builderShip':
                coastal = coast & sea_jobs
                if (counts['airFactory'] < air_limit and cash >= 2500 and 'airFactory' in u['options']
                        and not reserve and not empty_silos):
                    # 只在已有矿井、工程船仍在附近且未接敌的海岸扩建。
                    anchor = min((q for q in outlying if q in coast and distance(point(u), q) < 360
                                  and all(distance(point(v), q) >= MINE_RADIUS for v in nearby)),
                                 key=lambda q: distance(q, self.home), default=None)
                    if anchor:
                        air_site = self.site(state, occupied, 'airFactory', outpost=anchor)
                if air_site:
                    action = 'airFactory'
                elif coastal:
                    action = 'extractorT1'
                else:
                    continue
            elif role == 'builder':
                # 同轮升级和先前工程车的开支都要从扩建预算中扣除。
                expand_ready = not self.rich or advanced >= 10 or cash >= 5000
                local = Counter(v for q, v in occupied.items() if q not in hostile and distance(q, self.home) < 650)
                defenses=sum(n for k,n in local.items() if k.startswith('c_turret'))
                flak=sum(n for k,n in local.items() if k.startswith('c_antiAir'))
                # 第二矿已派工后，留一辆近基地工程车开厂，避免双车出远门错过首轮出兵。
                start_now = opening_mines and distance(point(u), self.home) < 500
                opening = (not self.rich and (tick >= build_tick or start_now)
                           and not any(counts[k] for k in FACTORIES)
                           and factory in u['options']
                           and (factory != 'seaFactory' or tick >= self.next_dock and self.dock_attempt < 30))
                cover = None
                if footholds and not emergency and not reserve:
                    # 多矿扩张先覆盖争夺点，避免每处安全后矿都抢占升级和增援资金。
                    exposed = [q for q in footholds if not grow or q == self.center_mine
                               or any(distance(q, point(v)) < MINE_RADIUS for v in nearby)]
                    cover, cover_site = self.mine_defense(state, u, exposed, occupied, hostile)
                expand_air = not self.rich and counts['airFactory'] < air_limit and cash >= 2500
                if (not opening and air_ready and (not counts['airFactory'] or expand_air) and not reserve and not empty_silos
                        and 'airFactory' in u['options'] and cash >= u['options']['airFactory']):
                    air_site = self.site(state, occupied, 'airFactory')
                if reserve and reserve in u['options'] and counts[reserve]<(silo_limit if reserve=='nukeLauncherC' else 1):
                    action = reserve
                elif air_site:
                    action = 'airFactory'
                elif cover:
                    action = cover
                elif opening:
                    action = factory
                elif (expand_mechs and counts['mechFactory'] < capacity and cash >= 1600
                      and 'mechFactory' in u['options']):
                    action = 'mechFactory'
                elif not counts['landFactory'] and not counts['mechFactory'] and (
                        self.ports and mines >= 4 or
                        not self.rich and tick >= 8000 and (not counts['seaFactory'] or cash > 2400)):
                    # 产线被毁后先恢复机动兵力，再把工程车派去扩建矿区。
                    action = 'mechFactory' if factory == 'mechFactory' else 'landFactory'
                elif free and local_mines < 12 and (local_mines < 5 or counts['landFactory'] or not self.ports) and (tick < 17000 or cash > 2400 or mines < 5):
                    action = 'extractorT1'
                elif rush_eng and tick < 10200:
                    continue
                elif (expand_ready and (self.rich or self.island or crossing or water_heavy)
                      and (not self.ports or counts['nukeLauncherC'] or tick < self.next_silo or emergency)
                      and tick >= self.next_dock and self.dock_attempt < 30
                      and tick >= 9000 + 600 * tech and cash > 1800 and (not self.rich or advanced >= 8)
                      and counts['seaFactory'] < (2 if advanced >= 8 else 1) and 'seaFactory' in u['options']):
                    action = 'seaFactory'
                elif not self.rich and not emergency and tick < 18000 and cash < 3000:
                    continue
                elif tick>=7600 and defenses < max(1, round(defense * (3 if tick<37000 else min(7,4+round(guard/4))))):
                    action='c_turret_t1'
                elif tick>=9000 and flak < max(1, round(defense * (1 if tick<14000 else 2 if tick<36000 else min(6,3+round(guard/4))))):
                    action='c_antiAirTurret'
                elif advanced>=11 and (not counts['airFactory'] or cash>army_floor+2000 and counts['airFactory']<min(max(1, round(factories * air)),1+advanced//6)):
                    action='airFactory'
                elif boom:continue
                elif tick>=self.next_exp and advanced>=8 and (cash>58000*expansion or counts['nukeLauncherC']>=3 and cash>24000*expansion) and counts['experimentalLandFactory']<max(1, min(4, round(factories * expansion))) and 'experimentalLandFactory' in u['options']:
                    action='experimentalLandFactory'
                elif advanced>=5 and local['repairbay']<2 and cash>3000:action='repairbay'
                elif advanced>=5 and local['laserDefence']<2 and cash>3000:action='laserDefence'
                elif cash>65000*economy and counts['nukeLauncherC']>=3 and counts['airFactory']<min(10, round((3+factories)*air)):action='airFactory'
                elif cash>90000 and counts['nukeLauncherC']>=4 and sum(n for k,n in counts.items() if k.startswith('fabricator'))<6: action='fabricatorT1'
                else:
                    continue
            elif role in SILO_COST and u.get('ammo', 0) < (4 if role=='nukeLauncherC' else 2):
                action = 'upgrade:_0'
            elif role == 'commandCenter' and (not counts['builder'] or counts['builder'] < self.workers and (tick < 9000 or cash > 3500)):
                action = 'builder'
            elif rush_eng and role.startswith('extractor'):
                continue
            elif role == 'extractorT1' and (
                    grow or opening_mines and distance(point(u), self.home) < 600
                    or cash > (1300 if tick < 14000 else 2400) * economy and (mines >= threshold or not free or tick > 11000)):
                action = 'extractorT2'
            elif u is upgrade or (role == 'extractorT2' and cash > (14500 if advanced>=8 and counts['c_turret_t3_gun']<2 else 3900) and (not self.ports or engineers or tick > 19000)):
                action = 'extractorT3'
            elif role == 'extractorT3' and cash > 16500 and tick>=49000 and distance(self.home,point(u))<600:
                action = 'extractorT3_overclocked'
            elif u is gun and role == 'c_turret_t1':
                action = 'c_turret_t2_gun'
            elif role == 'c_antiAirTurret' and u in bridgehead:
                action = 'c_antiAirTurretT2'
            elif role == 'c_turret_t1' and not self.rich and distance(self.home, point(u)) > 650:
                # 远矿容易被射程 290 的自行火炮或驱逐舰隔岸拆除。
                action = 'c_turret_t1_artillery'
            elif role in ('c_turret_t1', 'c_antiAirTurret') and not self.rich and not emergency and tick < 13500 and cash < 2400:
                # 贫矿开局先保证有产线和机动部队，再升级静态防线。
                continue
            elif role == 'c_turret_t1':
                action = 'c_turret_t2_gun' if sum(v.startswith(('c_turret_t2_gun','c_turret_t3_gun')) and distance(q,self.home)<600 for q,v in occupied.items()) < 3 else 'c_turret_t1_artillery'
            elif role == 'c_turret_t2_gun' and cash >= 11000 and (u is gun or distance(self.home,point(u))<600 or counts['c_turret_t3_gun']>=1):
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
            elif role == 'landFactory' and not counts['commandCenter'] and counts['builder'] < 4:
                action = 'builder'
            elif guard_ready and role in ('mechFactory', 'landFactory'):
                continue
            elif role == 'mechFactory':
                # 防空跟随地面纵队，前排和护航到位后再补能越过炮塔射程的火炮。
                guns = counts['mechGun']
                missiles = counts['mechMissile']
                if guns >= max(2, round(missiles * escort)) or not missiles and any(v.get('airborne') for v in nearby):
                    action = 'mechMissile'
                elif missiles and guns >= 2 * (1 + counts['mechArtillery']):
                    action = 'mechArtillery'
                else:
                    action = 'mechGun'
            elif u is shipyard and (counts['builderShip'] or not sea_jobs):
                action = 'upgrade:110' if 'upgrade:110' in u['options'] else 'heavyBattleship'
            elif (role == 'seaFactory' and 'builderShip' in u['options'] and not emergency
                  and ship_counts[coast] < min(5, (len(coast & sea_jobs) + 2) // 3)):
                action = 'builderShip'
            elif guard_ready and role == 'seaFactory':
                continue
            elif role in relief and not heavy:
                action = None
            elif role == 'seaFactory' and (heavy or advanced >= 3 or cash > 3000 or mines < 6):
                # 小岛只有少量矿，先留出机场与首架飞机的预算。
                if self.island and tick >= 5400 and not wing and cash < 2200 and counts['missileShip']:
                    continue
                if heavy and 'upgrade:110' in u['options']:
                    action='upgrade:110'
                elif heavy and counts['attackSubmarine']*2 < counts['heavyBattleship']:
                    action='attackSubmarine'
                elif heavy and counts['heavyMissileShip']*2<counts['heavyBattleship'] and 'heavyMissileShip' in u['options']:
                    action='heavyMissileShip'
                elif heavy:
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
            elif role == 'landFactory' and not self.rich and tick < 13500:
                # 陆路连通时持续补轻坦，攒够前排再出远程炮兵。
                if self.terrain and not self.terrain.reachable(self.route[0]):
                    action = 'hoverTank'
                elif counts['c_tank'] >= 2*(1 + counts['c_artillery']) and 'c_artillery' in u['options']:
                    action = 'c_artillery'
                else:
                    action = 'c_tank'
            elif role == 'landFactory' and rush_eng and emergency:
                action = None
            elif role == 'landFactory' and (rush_eng or mines > 7 or tick > 11000):
                if self.ports and len(engineers)<2*len(self.ports) and (tick<28000 or cash>18000):
                    action='upgrade:110' if 'upgrade:110' in u['options'] else 'combatEngineer'
                elif boom:
                    continue
                elif drop and counts['dropship'] and not counts['c_tank'] and not self.loaded:
                    action = 'c_tank'
                elif 'upgrade:110' in u['options']:
                    action = 'upgrade:110'
                elif self.rich and cash < army_floor and not emergency:
                    continue
                elif counts['seaFactory'] or crossing:
                    action = 'heavyHoverTank'
                elif counts['heavyTank'] > guard and counts['c_artillery']*4 < counts['heavyTank']:
                    action = 'c_artillery'
                else:
                    action = 'heavyTank'
            elif role == 'airFactory' and air_threats and (
                    not air_cover or len(wing) > air_cover * escort):
                action = recruit(u['options'], self.roster, air_threats, cash)
                if not action:
                    # 反空机型暂时买不起时保住资金，等待本次威胁的有效应对报价。
                    continue
            elif role == 'airFactory' and rush:
                # 先保证首队能反击空军，模组护航机也按实际可买集合挑选。
                action = None
                if len(wing) > air_cover * escort:
                    # 报价按账面余额提供；在途工程预扣后不足时留到下一轮，不再消耗护航款。
                    action = recruit(u['options'], self.roster, [aircraft], player['credits'])
                if not action:
                    action = 'lightGunship' if 'lightGunship' in u['options'] else 'c_helicopter'
            elif role == 'airFactory' and (heavy or advanced >= 3 or cash > 3000 or mines < 6):
                if 'upgrade:110' in u['options']:
                    action = 'upgrade:110'
                elif (advanced >= 4 and tick >= self.next_scout and not counts['spyDrone']
                      and 'spyDrone' in u['options']):
                    action = 'spyDrone'
                elif boom:
                    continue
                elif self.rich and cash<army_floor:continue
                elif (drop and tick >= self.next_drop and not counts['dropship'] and self.transport_factory is None
                      and len(wing) >= 2 and 'dropship' in u['options']):
                    action = 'dropship'
                elif heavy and counts['heavyInterceptor']*max(1.5,escort*.7) <= counts['bomber']:
                    action='heavyInterceptor'
                elif heavy:
                    action='bomber'
                elif counts['heavyInterceptor'] * escort < counts['gunShip'] + counts['bomber'] + bool(nearby):
                    action = 'heavyInterceptor'
                elif counts['bomber'] < counts['gunShip'] * bomb:
                    action = 'bomber'
                else:
                    action = 'gunShip'
            elif u['building'] and self.roster.get(role, {}).get('factory') and role != 'commandCenter':
                action = None
            else:
                continue
            # 保留升级、侦察和运输任务；作战产线按可见敌人和当前可买集合调整。
            if (u['building'] and self.roster.get(role, {}).get('factory') and
                    action not in ('builder', 'builderShip', 'combatEngineer', 'spyDrone', 'dropship', 'upgrade:110') and
                    not (drop and counts['dropship'] and action == 'c_tank') and
                    (action is None or emergency or self.roster.get(action, {}).get('replaced_by')
                     or self.rich and action not in u['options']
                     or not heavy and nearby and role != 'mechFactory' and action in u['options'])):
                counter = recruit(u['options'], self.roster,
                                  air_threats if role == 'airFactory' and air_threats else nearby or enemy or ['commandCenter'], cash,
                                  crossing=crossing and not nearby)
                if counter:
                    action = counter
            if action not in u['options'] or cash < u['options'][action]:
                continue
            if (save_mine and u is not shipyard and not air_site and action not in ('extractorT1', 'c_turret_t1', 'builder', 'builderShip')
                    and not (grow and action == 'extractorT2')):
                continue
            cost = u['options'][action]
            if (saving_for_ship and u is not shipyard and not reserve
                    and action not in ('builderShip', 'extractorT1', 'builder', 'upgrade:_0')):
                continue
            if (not self.air_gap and action in ('bomber', 'heavyInterceptor') and advanced >= 5
                    and not counts['c_turret_t3_gun'] and cash - cost < 6500):
                continue
            if action != 'builder' and u['id'] not in empty_silos and not emergency:
                saving = SILO_COST[reserve] if reserve and not counts[reserve] and action != reserve else 0
                if action not in ('spyDrone','c_turret_t3_gun','c_antiAirTurretT3', 'builderShip', 'extractorT1') and cash - cost < max(saving, sum(empty_silos.values())):
                    continue
            order = dict(team=player['team'], unit=u['id'], kind='produce', type=action)
            if role in ('builder', 'builderShip') or action == 'landFactory':
                if action == 'extractorT1':
                    if role == 'builderShip':
                        site = min(coastal, key=lambda q: (distance(q, point(u)) + .4*distance(q, self.home), q))
                        sea_jobs.remove(site)
                    else:
                        site = min(free, key=lambda q: (q != self.center_mine and local_mines > 0,
                                                        distance(q, point(u)) + .4*distance(q, self.home)))
                        free.remove(site)
                    self.tried[site] = tick + 2700
                    mines += 1
                else:
                    if action=='experimentalLandFactory':self.next_exp=tick+2700
                    if action == 'seaFactory':
                        self.next_dock = tick + 540
                    site = air_site or cover_site or self.site(state, occupied, action)
                    if site is None:
                        if action=='experimentalLandFactory':self.next_exp=tick+8000
                        if action == reserve:
                            # 后排无地时先恢复生产，避免整局持币等待。
                            reserve = None
                            self.next_silo = tick + 2400
                        continue
                    if self.terrain:
                        self.tried[site] = tick + 2400
                self.pending[u['id']] = action, site, cost
                occupied[site] = action
                order.update(kind='build', x=site[0], y=site[1])
            if action == 'dropship':
                self.transport_factory = u['id']
                self.next_drop = tick + 7200
            if action == 'spyDrone':
                self.next_scout = tick + 5400
            if action == 'builderShip':
                ship_counts[coast] += 1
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
            assigned = {o['unit'] for o in orders}
            # 升级中的矿井仍标识已占领的据点，不能因本轮已有生产命令而丢失。
            troops = [u for u in own if u['type'].startswith('extractor')
                      or u['id'] != self.passenger and u['id'] not in assigned]
            fortified = gun is not None and gun['progress'] >= 1
            orders.extend(self.maneuver(player['team'], troops, enemy, 4 * group if rush else wave, tick,
                                        fortified=fortified))
        return orders

    def special_orders(self, team, own, enemy, others=()):
        bases = [u for u in enemy if u['building']]
        # 只使用己方侦察到的建筑，保留短期反核覆盖记忆。
        known = {pos: role for pos, (role, _) in self.targets.items()}
        known.update((point(u), u['type']) for u in bases)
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
        shields = [q for q, (k, _) in self.history.items() if k == 'antiNukeLauncherC']
        hqs = [q for q, (k, _) in self.history.items() if k == 'commandCenter']
        # 原版满血总部在第一发后仍有 1500 HP，连续两发避免敌方在间隔中修复。
        first_strike = not self.rich and not self.strikes and hqs and not shields and stock >= 2
        factories = [q for q, (k, _) in self.history.items() if 'Factory' in k]
        # 小岛可能只容得下一座井，齐射阈值不能高于现有井的合计备弹上限。
        if (launchers and self.last > self.end and (self.rich or hqs or shields or factories)
                and (first_strike or stock >= min(self.burst, len(launchers) * 4))):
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
            newest=sorted(factories,key=lambda q:-self.history[q][1])
            options = hqs * 2 + shields + newest
            if self.rich:
                primary = self.route[0]
                head = hqs[0] if hqs else self.route[1] if len(self.route) > 1 else primary
                mid = tuple((x+y)/2 for x,y in zip(primary,head))
                options = [primary, head] + shields[:2]
                if self.shots >= 4:
                    options += [primary, head, mid] + newest[:6] + self.ports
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
        self.landing = None
        tank = min((u for u in own if u['type'] == 'c_tank' and distance(point(u), self.home) < 500),
                   key=lambda u: (u['id'] != self.passenger, distance(point(u), point(plane))), default=None)
        if not tank:
            self.passenger = None
            if distance(point(plane), self.home) > 300:
                yield dict(**command, kind='move', x=self.stage[0], y=self.stage[1])
            return
        # 回到乘员位置而非总部中心；乘员无法穿过建筑，重复登机指令也会打断寻路。
        waiting = self.passenger == tank['id'] and tank.get('busy') and self.last - self.board_tick < 1080
        self.passenger = tank['id']
        if distance(point(plane), point(tank)) > 100 or any(
                u['building'] and distance(point(plane), point(u)) < 50 for u in own):
            yield movement_order(team, plane['id'], 'move', point(tank), *self.bounds)
        elif not waiting:
            self.board_tick = self.last
            yield dict(team=team, unit=self.passenger, kind='board', target=plane['id'])

    def observe_targets(self, own, enemy, tick):
        # 视野外只记坐标，部队抵达或记忆过期后重新侦察。
        self.targets = {pos: info for pos, info in self.targets.items()
                        if tick - info[1] < 10800 and all(distance(point(u), pos) > 150 for u in own)}
        self.targets = {pos:info for pos,info in self.targets.items() if all(t+1700 > tick or info[1] > t+1700 or distance(q,pos)>210 for q,t in self.strikes.items())}
        for u in enemy:
            if u['building'] and (u['type'] in SILO_COST or distance(self.home, point(u)) > 500):
                self.targets[point(u)] = (u['type'], tick)

    def maneuver(self, team, own, enemy, wave, tick, *, fortified=False):
        army = []
        movement = {}
        repair = min((point(u) for u in own if u['type'] == 'repairbay' and u['progress'] >= 1
                      and distance(point(u), self.home) < BASE_RADIUS),
                     key=lambda pos: distance(pos, self.home), default=None)
        for u in own:
            row = self.roster.get(u['type'], {})
            if not u['combat'] or u.get('progress', 1) < 1 or u['type'] in ('spyDrone', 'dropship'):
                continue
            if row.get('builder'):
                # 前哨工程师和在建单位保留施工命令，空闲的武装工程单位可以参加战斗。
                if u['id'] in self.outpost or u['id'] in self.pending and u.get('busy'):
                    continue
                self.pending.pop(u['id'], None)
            movement[u['id']] = row.get('movement')
            # 空投到对岸的步兵和舰艇不能走回陆地维修站。
            if (repair and row.get('movement') != 'WATER' and
                    (row.get('movement') not in ('LAND', 'OVER_CLIFF') or not self.terrain
                     or self.terrain.reachable(point(u)))):
                u = dict(u, repair_site=repair)
            # 原版帧快照只含当前护盾量，图鉴提供是否有回充能力。
            if 'shield_regen' in row:
                u = dict(u, shield_regen=row['shield_regen'])
            army.append(u)
        wave=max(3,round(wave*.60))
        center_owned = self.center_mine is None or self.holds_center(own)
        aim = self.center_mine if not center_owned else self.route[self.index]
        # 陆路纵队沿可达路线推进，隔岸目标仍保留给海空兵力和战略武器。
        ground_push = (self.center_mine and self.terrain.reachable(aim)
                       and any(kind in ('LAND', 'OVER_CLIFF') for kind in movement.values()))
        goals = [q for q in self.targets if not ground_push or self.terrain.reachable(q)]
        if goals and center_owned:
            aim = min(goals, key=lambda pos: (not self.targets[pos][0].startswith('extractor'),
                      self.targets[pos][0] != 'commandCenter', distance(pos, aim)))
        elif (center_owned and (self.attack or aim == self.center_mine)
              and any(distance(point(u), aim) < 165 for u in army)):
            self.index = (self.index + 1) % len(self.route)
            aim = self.route[self.index]
        # 只把能上前线的兵力计入渡海波次，已经空投到对岸的坦克就地参战。
        crossing = self.terrain is not None and not self.terrain.reachable(aim)
        home_threat = min(
            (u for u in enemy if distance(self.home, point(u)) < 320
             and any(can_target(v, u) for v in army)),
            key=lambda u: distance(self.home, point(u)), default=None,
        )
        garrison = {u['id'] for u in army if crossing and movement[u['id']] in ('LAND', 'OVER_CLIFF')
                    and self.terrain.reachable(point(u))}
        air_strike = self.air_gap and not self.terrain.hover_near(aim, MINE_RADIUS)
        if air_strike:
            # 已经空投至对岸的部队就地作战。留守舰艇不能作为战机护航的领舰。
            garrison.update(u['id'] for u in army if not u.get('airborne')
                            and self.terrain.hover_near(point(u), MINE_RADIUS))
        mobile = len(army) - len(garrison)
        # 一名留守士兵与一名新兵不足以延续进攻。跨水留守部队已从 mobile 扣除。
        if self.attack and mobile < (3 if self.center_mine and not crossing else 2):
            self.attack = False
            self.push_deadline = tick + 14400
        if not army:
            self.attack = False
            return
        threshold_wave = wave * self.aggression
        center_threat = self.center_mine and any(
            distance(point(u), self.center_mine) < MINE_RADIUS for u in enemy
        )
        if self.rich:
            minimum = max(3, wave / 2) if crossing else 1
        else:
            minimum = 3
            if self.center_mine and not crossing:
                # 炮塔可以暂代驻军，首队到齐即可前出。遭遇争夺时仍按网络规模集结。
                if fortified and center_owned and not center_threat and self.first_push is None:
                    threshold_wave = minimum
                else:
                    factor = .75 if center_owned else 1.5
                    threshold_wave = max(4, min(12, round(threshold_wave * factor)))
            else:
                threshold_wave = max(3, min(6, round(threshold_wave * .75)))
            # 新兵出厂不算到位；逾期按可用兵力出击，避免狭窄海岸阻断集结。
            if not self.attack and tick < self.push_deadline:
                mobile = sum(u['id'] not in garrison and distance(point(u), self.rally) <= 360 for u in army)
        if mobile >= threshold_wave or tick >= self.push_deadline and mobile >= minimum:
            self.attack = True
        if self.end>tick-1000 and self.salvo:self.attack=False
        if self.attack:
            if self.first_push is None:
                self.first_push = tick
            if home_threat:
                # 主力先清近家威胁，Fronts 仍可保留小队袭击远端经济目标。
                aim = point(home_threat)
        else:
            aim = self.rally
        ships = [u for u in army if movement[u['id']] == 'WATER' and u['id'] not in garrison]
        lead = min(ships, key=lambda u: distance(point(u), aim), default=None)
        # 舰艇受海岸阻挡时，解除护航以免战机反复折返。
        if lead and (self.lead_position is None or distance(point(lead), self.lead_position) > 100):
            self.lead_position = point(lead)
            self.lead_tick = tick
        # 驻防、应急回防和舰队护航先于袭击；每个单位每轮至多一个任务。
        assigned = {uid: self.mine_front if self.attack and self.rich and uid % 2 else self.rally
                    for uid in garrison}
        if air_strike and self.nearby_now:
            # 守军就地拦截进入己方水域的敌人，避免攻击机群被远处的零星侦察兵反复牵回。
            for u in army:
                if u['id'] in garrison:
                    threat = min((v for v in self.nearby_now if can_target(u, v)),
                                 key=lambda v: distance(point(u), point(v)), default=None)
                    if threat:
                        assigned[u['id']] = point(threat)
        if ground_push and self.attack and center_owned and not home_threat and not goals and self.targets:
            offshore = min(self.targets, key=lambda q: distance(q, aim))
            for u in army:
                if (u.get('airborne') or movement[u['id']] in ('WATER', 'HOVER')) and can_target(u, {}):
                    assigned[u['id']] = offshore
        if self.center_mine and center_owned and (center_threat or self.attack and not fortified):
            center_guard = sorted(
                (u for u in army if not u.get('airborne') and u['id'] not in assigned
                 and can_target(u, {'type': 'extractorT1', 'building': True})),
                key=lambda u: distance(point(u), self.center_mine),
            )
            for u in center_guard[:min(3, max(1, len(army) // 4))]:
                assigned[u['id']] = self.center_mine
        if self.recall > 0 and self.nearby_now and self.attack and (not air_strike or home_threat):
            threat = min(self.nearby_now, key=lambda v: distance(point(v), self.home))
            fighters = sorted((u for u in army if u['id'] not in assigned and can_target(u, threat)),
                              key=lambda u: distance(point(u), self.home))
            for u in fighters[:int(len(army) * self.recall)]:
                assigned[u['id']] = point(threat)
        at_front = {'sea': [], 'air': [], 'land': []}
        free = []
        for u in army:
            uid = u['id']
            airborne = u.get('airborne')
            if self.attack and uid not in assigned and distance(point(u), self.home) > 650:
                branch = 'sea' if movement[uid] == 'WATER' else 'air' if airborne else 'land'
                at_front[branch].append(point(u))
            if (self.attack and airborne and lead and tick - self.lead_tick < 1080
                    and distance(point(lead), aim) > 500 and distance(point(u), aim) > distance(point(lead), aim)
                    and distance(point(u), point(lead)) > 300):
                assigned.setdefault(uid, point(lead))
            if uid in assigned:
                yield movement_order(team, uid, 'attack', assigned[uid], *self.bounds)
            else:
                free.append(u)
        raid_aim = aim
        if center_owned:
            raid_aim = min((q for q in goals if self.targets[q][0].startswith('extractor')),
                           key=lambda q: distance(q, aim), default=aim)
        # 抢矿时连袭击队也只处理前哨和基地附近的威胁，避免可见远端建筑引走主力。
        targets = enemy if self.attack and center_owned else self.nearby_now
        if air_strike and self.attack and not home_threat:
            targets = [u for u in targets if distance(point(u), aim) < 650]
        if ground_push:
            targets = [u for u in targets if not u['building'] or self.terrain.reachable(point(u))]
        yield from self.fronts.orders(team, free, targets, self.home, aim, tick, *self.bounds,
                                      raid_aim=raid_aim, attack=self.attack)
        self.front.update(branch for branch, positions in at_front.items() if positions)
        # 只有同一艘前出舰艇附近同时有陆军和空军才计为协同。
        if any(all(any(distance(ship, pos) <= 360 for pos in at_front[branch])
                   for branch in ('air', 'land')) for ship in at_front['sea']):
            self.joint_ticks += 1
