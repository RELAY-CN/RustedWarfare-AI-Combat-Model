"""覆盖发布权重、训练梯度、非法标签和多席位调度。"""
import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest

from battle import SCENARIOS, play
from commander import ACTIONS, ROLES, teacher
from network import DEFAULT_WEIGHTS as WEIGHTS, SIZES, forward, gradients, load, train


def test_policy_masks_and_gradient():
    policy = load(WEIGHTS)
    with np.load(WEIGHTS) as archive:
        params = [archive[f'p{i}'].astype(float) for i in range(6)]
    assert 11441 == sum(p.size for p in params)
    x = np.zeros((1, SIZES[0]))
    x[0, 0] = 1
    x[0, -len(ACTIONS):][:2] = 1
    labels = np.array([1])
    _, grads = gradients(x, labels, params)
    # 数值差分检查每一层的最大梯度，避免抽中失活的 ReLU。
    for param, grad in zip(params, grads):
        index = np.unravel_index(np.abs(grad).argmax(), grad.shape)
        value = param[index]
        param[index] = value + 1e-5
        high = gradients(x, labels, params)[0]
        param[index] = value - 1e-5
        low = gradients(x, labels, params)[0]
        param[index] = value
        assert pytest.approx((high - low) / 2e-5, abs=1e-6) == grad[index]
    assert np.isneginf(forward(x, params)[2][0, 2:]).all()
    for index, action in enumerate(ACTIONS):
        mask = [i == index for i in range(len(ACTIONS))]
        assert action == policy([0] * (SIZES[0] - len(mask)) + mask, mask)
    with pytest.raises(ValueError):
        policy(x[0], [False] * len(ACTIONS))


def test_training_rejects_bad_labels_without_overwriting(tmp_path):
    data = tmp_path / 'games.jsonl'
    output = tmp_path / 'model.npz'
    x = [1] * SIZES[0]
    data.write_text(json.dumps({'samples': [[x, 0]]}))
    train(data, output, 1)
    saved = output.read_bytes()
    for label in (-1, len(ACTIONS), 0.1):
        data.write_text(json.dumps({'samples': [[x, label]]}))
        with pytest.raises(ValueError):
            train(data, output, 1)
        assert saved == output.read_bytes()


def test_teacher_respects_builder_options():
    mask = [a in ('wait', 'c_turret_t1') for a in ACTIONS]
    state = [float(role == 'builder') for role in ROLES] + [1] * 19
    assert mask[ACTIONS.index(teacher(state + mask, mask))]


@pytest.mark.parametrize('mode', SCENARIOS)
def test_seats(mode):
    enemies, seats = map(int, mode.split('v'))
    players = []
    for seat in range(seats):
        unit = dict(id=seat, side='own', type='commandCenter', x=seat*100, y=200,
                    combat=False, building=True, options={'builder': 500})
        players.append(dict(team=seat, credits=4000, units=[unit]))

    class Arena:
        async def call(self, method, **args):
            if method == 'maps':
                return [{'id': 'SKIRMISH:' + SCENARIOS[mode]}]
            if method == 'start':
                assert (3, seats + enemies - 1, seats - 1) == (
                    args['difficulty'], args['ai_count'], args['allied_ai_count'])
                return
            assert method == 'map-model-act'
            if args['ticks']:
                assert list(range(seats)) == [o['team'] for o in args['orders']]
                assert all(o['unit'] == o['team'] for o in args['orders'])
            return dict(tick=args['ticks'], players=players, outcome='playing', resources=[],
                        width=1000, height=1000, accepted=len(args['orders']),
                        opponents={i + seats: 3 for i in range(enemies)})

    args = SimpleNamespace(live=False, collect=None, ticks=1, difficulty=3, weights=WEIGHTS, verbose=False)
    asyncio.run(play(Arena(), mode, SCENARIOS[mode], args, teacher))


def test_scripted_maps_use_native_seats_and_record_the_survival_wave(monkeypatch, capsys):
    import battle
    from evolve import score

    maps = [dict(mode='challenge', id='CHALLENGE:maps/challenge/Tower.tmx'),
            dict(mode='survival', id='CHALLENGE:maps/survival/Tower.tmx'),
            dict(mode='survival', id='CHALLENGE:maps/survival/Tower_(Classic).tmx'),
            dict(mode='campaign', id='CAMPAIGN:maps/normal/Mission.tmx'),
            dict(mode='skirmish', id='SKIRMISH:maps/skirmish/Tower.tmx')]
    started = []

    class Arena:
        async def call(self, method, **params):
            if method == 'maps':
                return maps
            if method == 'start':
                started.append(params['scenario_id'])
                self.skirmish = started[-1].startswith('SKIRMISH:')
                expected = {'ai_count': 1, 'allied_ai_count': 0} if self.skirmish else {}
                assert dict(scenario_id=started[-1], difficulty=3, **expected) == params
                return
            if method == 'units':
                assert '/survival/' in started[-1]
                assert dict(scope='own', offset=0, limit=1) == params
                return dict(tick=120, wave=7)
            assert 'map-model-act' == method
            players = [dict(team=0, credits=400, units=[])]
            if not self.skirmish:
                players.append(dict(team=3, credits=0, units=[]))
            return dict(tick=params['ticks'], players=players, outcome='playing', resources=[],
                        width=1000, height=1000, accepted=0, opponents={1: 3})

        async def close(self):
            pass

    monkeypatch.setattr(battle, 'GameConnection', Arena)
    args = SimpleNamespace(live=False, collect=None, ticks=120, difficulty=3, weights=WEIGHTS,
                           map=None, verbose=False, modes=['challenge', 'survival', 'campaign', 'skirmish'])
    asyncio.run(battle.main(args))
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [m['id'] for m in maps] == started == [r['scenario'] for r in reports]
    assert [None, 7, 7, None, None] == [r.get('wave') for r in reports]
    assert '1v1' == reports[-1]['mode']
    assert score(reports[1]) > score(dict(reports[1], wave=6, tick=100000))
    assert score(reports[1]) > score(dict(reports[1], tick=110))
    with pytest.raises(ValueError, match='唯一匹配'):
        asyncio.run(play(Arena(), 'survival', 'Tower', args, teacher))
    assert 5 == len(started)


def test_live_never_steps(monkeypatch):
    class Live:
        tick = 5000

        async def call(self, method, **kwargs):
            if method == 'joinLive':
                return
            assert 'map-model-act' == method
            assert 0 == kwargs['ticks']
            self.tick += 60
            return dict(tick=self.tick, outcome='playing', accepted=0, players=[], opponents={})

    async def no_sleep(seconds):
        assert 1 == seconds

    monkeypatch.setattr(asyncio, 'sleep', no_sleep)
    live = Live()
    args = SimpleNamespace(live=True, collect=None, ticks=120, weights=WEIGHTS)
    asyncio.run(play(live, 'live', None, args, teacher))
    assert 5180 == live.tick


def test_tactical_weights_and_seats():
    from tactical import SIZE, Squadron
    from evolve import score

    with pytest.raises(ValueError):
        Squadron(np.full(SIZE, np.nan))
    weights = np.zeros(SIZE)
    first = Squadron(weights)
    weights2 = weights.copy()
    weights2[-7] = -2
    second = Squadron(weights2)
    assert first.plan(np.zeros(7))[0] > second.plan(np.zeros(7))[0]
    unit = dict(id=7, side='own', type='builder', x=200, y=100,
                building=False, options={'extractorT1': 700})
    state = dict(tick=0, width=2000, height=2000, resources=[[230, 100]])
    player = dict(team=4, credits=700, units=[unit])
    assert [dict(team=4, unit=7, kind='build', type='extractorT1', x=230, y=100)] == first.orders(state, player, None)
    assert not second.pending and not second.tried
    assert score(dict(result='victory', damage=0, building_damage=0)) > score(
        dict(result='timeout', damage=1e9, building_damage=1e9))


def test_joint_push_and_escort():
    from tactical import Squadron, SIZE
    squad = Squadron(np.zeros(SIZE))
    squad.home = (100, 100)
    squad.bounds = (2000, 2000)
    squad.route = [(100, 1900)]
    army = [dict(id=i, type=role, x=100, y=900) for i, role in
            enumerate(('battleShip', 'heavyHoverTank', 'gunShip'))]
    army[2]['x'] = 1100
    orders = list(squad.maneuver(4, army, [], 30, 21600))
    assert 0 == squad.joint_ticks
    assert 21600 == squad.first_push
    assert [1900, 1900, 900] == [order['y'] for order in orders]
    army[2]['x'] = 200
    orders = list(squad.maneuver(4, army, [], 30, 21960))
    assert 1 == squad.joint_ticks
    assert all(order['team'] == 4 and order['y'] == 1900 for order in orders)
    army[2]['x'] = 1100
    orders = list(squad.maneuver(4, army, [], 30, 22680))
    assert 1900 == orders[2]['y']
    assert 1 == squad.joint_ticks


def test_attack_deadline_and_reinforcements():
    from tactical import Squadron, SIZE
    squad = Squadron(np.zeros(SIZE))
    squad.home = (100, 100)
    squad.bounds = (2000, 2000)
    squad.stage = (200, 200)
    squad.route = [(100, 1900)]
    army = [dict(id=1, type='hoverTank', x=100, y=100)]
    assert 200 == list(squad.maneuver(0, army, [], 34, 14040))[0]['y']
    assert 1900 == list(squad.maneuver(0, army, [], 34, 14400))[0]['y']
    assert [] == list(squad.maneuver(0, [], [], 34, 14760))
    assert 1900 == list(squad.maneuver(0, army, [], 34, 15120))[0]['y']
    assert 14400 == squad.first_push


def test_coastal_start_reserves_air_support_and_targets_opposite_shore():
    from tactical import Squadron, SIZE
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=4000, height=3200, tick=6480, resources=[[3410, 610], [530, 1570]])
    units = [dict(id=i, type=role, x=3430, y=1570, side='own', building=i < 2, options=options)
             for i, (role, options) in enumerate([
                 ('commandCenter', {}), ('seaFactory', {'battleShip': 1500}),
                 ('builder', {'airFactory': 1000, 'extractorT1': 700}), ('missileShip', {})])]
    orders = squad.orders(state, dict(team=0, credits=2600, units=units), None)
    assert (570, 1630) == squad.route[0]
    assert ['airFactory'] == [o['type'] for o in orders if 'type' in o]


def test_terrain_building_and_network():
    from tactical import SIZE, Squadron, Terrain, expand
    state = dict(width=1200, height=600, tick=0, resources=[[100, 100], [1100, 100]],
                 terrain=dict(cols=60, rows=30, cells=('b'*20 + 'c'*20 + 'b'*20)*30))
    squad = Squadron(np.zeros(SIZE))
    squad.deploy(state, [dict(type='commandCenter', x=130, y=130)])
    assert {(100, 100)} == squad.terrain.mines
    factory = dict(id=1, type='landFactory', x=130, y=130, side='own', building=True,
                   options={'c_tank': 350, 'hoverTank': 450})
    orders = squad.orders(dict(state, tick=7200), dict(team=0, credits=450, units=[factory]), None)
    assert ['hoverTank'] == [o['type'] for o in orders]
    assert 400 < squad.site(state, {}, 'seaFactory')[0] < 800
    assert squad.site(state, {}, 'airFactory')[0] < 400
    assert all(x > 800 for x, y in squad.terrain.fields)
    dry = Terrain(dict(state, terrain=dict(cols=60, rows=30, cells='b'*1800)), squad.home)
    assert not dry.docks
    old = np.random.default_rng(10).normal(size=263)
    updated = expand(old)
    assert SIZE == updated.size
    np.testing.assert_allclose(Squadron(old).plan(np.ones(7)), Squadron(updated).plan(np.ones(7)))
    updated[84:120] = 1
    trained = Squadron(updated)
    before = trained.plan(np.zeros(7))
    trained.terrain = squad.terrain
    assert not np.allclose(before, trained.plan(np.zeros(7)))


def test_transport_and_launch_observations():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    squad.home = (100, 100)
    squad.route = [(1700, 100)]
    squad.terrain = SimpleNamespace(fields=[(1400, 100)])
    plane = dict(type='dropship', id=1, cargo=0, x=100, y=100)
    tank = dict(type='c_tank', id=2, x=110, y=100)
    assert 'board' == next(squad.special_orders(0, [plane, tank], []))['kind']
    plane['cargo'] = 1
    assert 'move' == next(squad.special_orders(0, [plane], []))['kind']
    plane['x'] = 1400
    assert 'unload' == next(squad.special_orders(0, [plane], []))['kind']
    assert 0 == squad.confirmed['landed']
    plane['cargo'] = 0
    tank['x'] = 1360
    assert 'move' == next(squad.special_orders(0, [plane, tank], []))['kind']
    assert 1 == squad.confirmed['landed']
    silo = dict(type='nukeLauncherC', id=3, ammo=1, canLaunch=True, x=100, y=120)
    base = dict(type='commandCenter', building=True, x=1600, y=120)
    shield = dict(base, type='antiNukeLauncherC')
    assert [] == list(squad.special_orders(0, [silo], [base, shield]))
    assert 'launch' == next(squad.special_orders(0, [silo], [base]))['kind']
    silo.update(ammo=0, canLaunch=False)
    assert [] == list(squad.special_orders(0, [silo], [base]))
    assert 1 == squad.confirmed['nukeLauncherC_spent']


@pytest.mark.parametrize('bias,factory,unit', [(-2, 'landFactory', 'c_tank'), (2, 'airFactory', 'lightGunship')])
def test_opening_produces_before_tech(bias, factory, unit):
    from tactical import SIZE, Squadron
    weights = np.zeros(SIZE)
    weights[-1] = bias
    squad = Squadron(weights)
    state = dict(width=2000, height=2000, resources=[[300, 200]], tick=1800)
    builder = dict(id=1, type='builder', x=100, y=100, side='own', building=False,
                   options={'extractorT1': 700, 'airFactory': 1000, 'landFactory': 700})
    player = dict(team=0, credits=4000, units=[builder])
    assert factory == squad.orders(state, player, None)[0]['type']
    player['units'] = [dict(builder, type=factory, building=True, options={unit: 500})]
    assert unit == squad.orders(state, player, None)[0]['type']


def test_scouting_retains_only_positions_until_revisited():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    squad.deploy(dict(width=2000, height=2000, resources=[]), [dict(type='commandCenter', x=100, y=100)])
    plane = dict(id=1, type='gunShip', x=1600, y=1600)
    mine = dict(id=8, type='extractorT2', building=True, x=1700, y=1600, hp=700)
    plane.update(side='own', building=False)
    mine.update(side='enemy')
    state = dict(tick=18000, resources=[])
    player = dict(team=0, credits=0, units=[plane, mine])
    assert 8 == squad.orders(state, player, None)[0]['target']
    plane['x'] = 300
    state['tick'] = 18360
    player['units'].pop()
    assert dict(team=0, unit=1, kind='attack', x=1700, y=1600) == squad.orders(state, player, None)[0]
    plane['x'] = 1700
    state['tick'] = 18720
    assert 1900 == squad.orders(state, player, None)[0]['x']


def test_rich_opening_develops_mines_before_factory():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=2000, height=2000, tick=2160, terrain=dict(rows=100, cols=100, cells='b'*10000),
                 resources=[[100 + 50*i, 200] for i in range(10)])
    builder = dict(id=1, type='builder', side='own', x=100, y=100, building=False,
                   options={'extractorT1': 700, 'airFactory': 1000})
    orders = squad.orders(state, dict(team=0, credits=4000, units=[builder]), None)
    assert 'extractorT1' == orders[0]['type']


def test_sparse_mines_scout_diagonally_and_avoid_builder_spam():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=2400, height=2400, tick=3600, resources=[[310, 2150], [390, 590], [2150, 310]])
    base = dict(id=1, type='commandCenter', side='own', x=550, y=2110, building=True, options={'builder': 500})
    units = [base, dict(base, id=2, type='builder', options={}), dict(base, id=3, type='builder', options={})]
    assert [] == squad.orders(state, dict(team=0, credits=1500, units=units), None)
    assert (1850, 290) == squad.route[0]


def test_avoid_rebuilding_under_fire_and_limit_light_raids():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=2400, height=2400, tick=7200, resources=[[1110, 1110]])
    builder = dict(id=1, type='builder', side='own', x=550, y=2110, building=False,
                   options={'extractorT1': 700, 'c_antiAirTurret': 600})
    factory = dict(builder, id=2, type='airFactory', building=True, options={'lightGunship': 250})
    enemy = dict(builder, id=3, type='hoverTank', side='enemy', x=1150, y=1150, hp=100)
    player = dict(team=0, credits=1100, units=[builder, factory, enemy])
    assert ['c_antiAirTurret'] == [o['type'] for o in squad.orders(state, player, None)]
    player['units'].pop()
    state['tick'] += 180
    assert 'extractorT1' not in [o['type'] for o in squad.orders(state, player, None)]
    state['tick'] += 3600
    assert 'extractorT1' == squad.orders(state, player, None)[0]['type']


def test_rich_map_regroups_after_first_wave():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    squad.deploy(dict(width=2000, height=2000, resources=[[110 + 50*i, 200] for i in range(10)]),
                 [dict(type='commandCenter', x=100, y=100)])
    army = [dict(id=i, type='gunShip', x=200, y=200) for i in range(15)]
    assert 1900 == next(squad.maneuver(0, army, [], 15, 18000))['x']
    assert squad.stage[0] == next(squad.maneuver(0, army[:2], [], 15, 18360))['x']
    assert 1900 == next(squad.maneuver(0, army[:2], [], 15, 36000))['x']


@pytest.mark.parametrize('destroyed', [True, False])
def test_transport_queue_is_shared_by_air_factories(destroyed):
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=1800, height=1800, tick=21600, resources=[],
                 terrain=dict(cols=90, rows=90, cells='b'*8100))
    roles = ['commandCenter', 'landFactory', 'airFactory', 'airFactory'] + ['gunShip']*6 + ['extractorT3']*4
    own = [dict(id=i, type=role, x=100, y=100, side='own', building=role!='gunShip', progress=1,
                options={'dropship': 800, 'gunShip': 800} if role == 'airFactory' else {})
           for i, role in enumerate(roles)]
    player = dict(team=0, credits=8000, units=own)
    assert 1 == sum(o.get('type') == 'dropship' for o in squad.orders(state, player, None))
    own[2]['queued'] = 1
    state['tick'] += 180
    assert 0 == sum(o.get('type') == 'dropship' for o in squad.orders(state, player, None))
    state['tick'] += 7200
    assert 0 == sum(o.get('type') == 'dropship' for o in squad.orders(state, player, None))
    if destroyed:
        own.pop(2)
    else:
        own[2]['queued'] = 0
    state['tick'] += 180
    assert 1 == sum(o.get('type') == 'dropship' for o in squad.orders(state, player, None))


def test_scout_guides_strike_and_respects_known_shield():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    squad.home = (100, 100)
    squad.route = [(100, 100), (1700, 1700)]
    squad.terrain = SimpleNamespace(fields=[])
    drone = dict(type='spyDrone', id=1, x=100, y=100)
    silo = dict(type='nukeLauncherC', id=2, ammo=1, canLaunch=True, x=100, y=100)
    base = dict(type='commandCenter', id=3, building=True, x=1700, y=1600, hp=4000)
    shield = dict(base, type='antiNukeLauncherC', id=4, x=1100)
    assert 1700 == next(squad.special_orders(0, [drone, silo], []))['x']
    assert 0 == squad.index
    squad.observe_targets([], [base, shield], 18000)
    assert [] == list(squad.special_orders(0, [silo], [base]))
    squad.observe_targets([], [base, shield], 28800)
    squad.observe_targets([], [base], 29160)
    assert [] == list(squad.special_orders(0, [silo], []))
    squad.observe_targets([dict(drone, x=1100, y=1600)], [base], 29520)
    assert [] == list(squad.special_orders(0, [silo], [], [dict(drone, x=1700, y=1600)]))
    assert 'launch' == next(squad.special_orders(0, [silo], []))['kind']


def test_rich_expansion_preserves_upgrade_budget():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=2000, height=2000, tick=25200, resources=[[100 + 50*i, 200] for i in range(12)])
    roles = ['commandCenter', 'builder', 'landFactory'] + ['extractorT3']*7 + ['extractorT2']*5 + ['airFactory']*6
    own = [dict(id=i, type=role, x=100, y=100, side='own', progress=1, building=role!='builder',
                options={'airFactory': 1000, 'landFactory': 700, 'seaFactory': 1000} if role=='builder' else {})
           for i, role in enumerate(roles)]
    for unit, (x, y) in zip(own[3:15], state['resources']):
        unit.update(x=x, y=y)
    own += [dict(own[0], id=100+i, type=role) for i, role in enumerate(
        ['c_antiAirTurretT2']*4 + ['c_turret_t1_artillery']*2 + ['repairbay']*2 + ['laserDefence']*2)]
    assert [] == squad.orders(state, dict(team=0, credits=3100, units=own), None)
    own[3 + 7]['options'] = {'extractorT3': 3000}
    orders = squad.orders(state, dict(team=0, credits=6200, units=own), None)
    assert ['extractorT3'] == [o['type'] for o in orders]


def test_crossing_counts_only_mobile_attackers_and_leaves_a_garrison():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=2000, height=1600, tick=0,
                 resources=[[100 + 40*i, 200] for i in range(10)] + [[1800, 1400]],
                 terrain=dict(cols=100, rows=80, cells=('b'*30 + 'c'*40 + 'b'*30)*80))
    squad.deploy(state, [dict(type='commandCenter', x=100, y=100)])
    assert squad.rich and squad.terrain.reachable((500, 200))
    assert not squad.terrain.reachable((1800, 1400))
    army = [dict(id=i, type='heavyTank', x=130, y=100) for i in range(15)]
    army += [dict(id=16, type='gunShip', x=150, y=100)]
    orders = list(squad.maneuver(0, army, [], 12, 32400))
    assert squad.first_push is None
    assert all(o['x'] < 600 for o in orders)
    army += [dict(id=i, type='heavyHoverTank', x=150, y=100) for i in range(17, 28)]
    orders = list(squad.maneuver(0, army, [], 12, 32760))
    assert 32760 == squad.first_push
    assert all(o['x'] < 600 for o in orders[:15])
    assert all(o['x'] > 1400 for o in orders[15:])
    landed = dict(id=28, type='c_tank', x=1550, y=1300)
    assert list(squad.maneuver(0, army + [landed], [], 12, 33120))[-1]['x'] > 1400


def test_silo_saving_survives_a_coastal_contact_and_pays_for_ammunition():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=2000, height=2000, tick=32400, resources=[[100 + 40*i, 200] for i in range(10)],
                 terrain=dict(cols=100, rows=100, cells='b'*10000))
    roles = ['commandCenter', 'builder', 'airFactory'] + ['extractorT3']*10
    units = [dict(id=i, type=role, side='own', building=role!='builder', progress=1, x=100, y=100)
             for i, role in enumerate(roles)]
    for u, (x, y) in zip(units[3:], state['resources']):
        u.update(x=x, y=y)
    units[1]['options'] = {'fabricatorT1': 2200}
    units[2]['options'] = {'gunShip': 800, 'heavyInterceptor': 1200}
    units += [dict(id=50, type='battleShip', side='enemy', x=800, y=100, building=False, hp=1000),
              dict(id=51, type='extractorT2', side='enemy', x=1900, y=1900, building=True, hp=1000)]
    player = dict(team=0, credits=44700, units=units)
    assert [] == squad.orders(state, player, None)
    units[1]['options']['nukeLauncherC'] = 45000
    player['credits'] = 45100
    sites = squad.terrain.sites
    squad.terrain.sites = [(510, 100)]
    assert ['heavyInterceptor'] == [o['type'] for o in squad.orders(state, player, None)]
    squad.terrain.sites = sites
    state['tick'] += 2520
    orders = squad.orders(state, player, None)
    assert ['nukeLauncherC'] == [o['type'] for o in orders]
    units[1]['busy'] = True
    assert [] == squad.orders(state, player, None)
    silo = dict(units[0], id=52, type='nukeLauncherC', ammo=0, options={'upgrade:_0': 11000})
    units.append(dict(silo, x=orders[0]['x'], y=orders[0]['y']))
    player['credits'] = 11000
    assert ['upgrade:_0'] == [o['type'] for o in squad.orders(state, player, None)]


def test_evolution_prioritizes_real_building_damage_over_stationary_rendezvous():
    from evolve import score
    report = dict(result='defeat', damage=500, building_damage=0, joint_steps=100)
    assert score(dict(report, building_damage=500, joint_steps=0)) > score(report)


def test_nearby_launcher_is_remembered_and_silos_save_independently():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=2000, height=2000, tick=32400, resources=[])
    base = dict(id=1, type='commandCenter', side='own', x=100, y=100, building=True)
    units = [base, dict(base, id=2, type='nukeLauncherC', ammo=0),
             dict(base, id=3, type='antiNukeLauncherC', ammo=0, options={'upgrade:_0': 4000}),
             dict(base, id=4, type='airFactory', options={'heavyInterceptor': 1200}),
             dict(base, id=5, type='nukeLauncherC', side='enemy', hp=1000, x=510)]
    orders = squad.orders(state, dict(team=0, credits=8000, units=units), None)
    assert ['upgrade:_0'] == [order['type'] for order in orders]
    assert ('nukeLauncherC', 32400) == squad.targets[(510, 100)]


def test_land_factory_replaces_lost_builders_when_headquarters_falls():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=2000, height=2000, tick=90000, resources=[])
    factory = dict(id=1, type='landFactory', x=200, y=200, side='own', building=True,
                   options={'builder': 500, 'heavyTank': 800})
    player = dict(team=0, credits=5000, units=[factory, dict(factory, id=2), dict(factory, id=3)])
    orders = squad.orders(state, player, None)
    assert ['builder', 'builder', 'heavyTank'] == [o['type'] for o in orders]
    player['units'].append(dict(factory, id=4, type='commandCenter', options={}))
    assert ['heavyTank'] * 3 == [o['type'] for o in squad.orders(state, player, None)]


def test_ready_silo_launch_takes_precedence_over_restocking():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=2000, height=2000, tick=90000, resources=[],
                 terrain=dict(cols=100, rows=100, cells='b'*10000))
    silo = dict(id=1, type='nukeLauncherC', side='own', x=100, y=100, building=True,
                ammo=1, canLaunch=True, options={'upgrade:_0': 11000})
    target = dict(id=2, type='commandCenter', side='enemy', x=1800, y=1800, building=True, hp=4000)
    player = dict(team=0, credits=11000, units=[silo, target])
    assert [dict(team=0, unit=1, kind='launch', x=1800, y=1800)] == squad.orders(state, player, None)
    state['tick'] += 360
    target['type'] = 'antiNukeLauncherC'
    assert [dict(team=0, unit=1, kind='produce', type='upgrade:_0')] == squad.orders(state, player, None)


def test_land_route_to_side_mines_overrides_water_fraction():
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=2000, height=2000, tick=0, resources=[[300, 900], [300, 1100], [1500, 300]],
                 terrain=dict(cols=100, rows=100, cells=('b'*35 + 'c'*65)*100))
    builder = dict(id=1, type='builder', x=300, y=100, side='own', building=False, options={'extractorT1': 700})
    orders = squad.orders(state, dict(team=0, credits=4000, units=[builder]), None)
    assert [(300, 900)] == [(o['x'], o['y']) for o in orders]


@pytest.mark.parametrize('tick,tanks,expected', [(1980, 0, 'c_tank'), (6300, 2, 'c_artillery'), (10800, 1, 'c_tank')])
def test_connected_factory_keeps_producing_across_opening(tick, tanks, expected):
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=2000, height=2000, tick=tick, resources=[],
                 terrain=dict(cols=100, rows=100, cells=('c'*25 + 'b'*50 + 'c'*25)*100))
    factory = dict(id=1, type='landFactory', x=990, y=1700, side='own', building=True,
                   options={'c_tank': 350, 'hoverTank': 450, 'c_artillery': 900})
    units = [factory] + [dict(factory, id=i+2, type='c_tank', building=False, options={}) for i in range(tanks)]
    orders = squad.orders(state, dict(team=0, credits=1200, units=units), None)
    assert [expected] == [o['type'] for o in orders if 'type' in o]


@pytest.mark.parametrize('home', [(170, 350), (1830, 1650)])
def test_compact_factories_keep_exits_clear_and_protect_future_silos(home):
    from tactical import SIZE, Squadron
    squad = Squadron(np.zeros(SIZE))
    state = dict(width=2000, height=2000, tick=0, resources=[],
                 terrain=dict(cols=100, rows=100, cells='b'*10000))
    squad.deploy(state, [dict(type='commandCenter', x=home[0], y=home[1])])
    occupied = {home: 'commandCenter'}
    for role in ['landFactory']*3 + ['airFactory']*5 + ['fabricatorT1']*4 + ['nukeLauncherC', 'antiNukeLauncherC']:
        q = squad.site(state, occupied, role)
        assert q and q not in occupied
        occupied[q] = role
    for (x, y), role in occupied.items():
        if role == 'landFactory':
            assert not any(abs(x-i) < 60 and 0 < j-y < 120 for i, j in occupied)
        if role.endswith('LauncherC') or role == 'fabricatorT1':
            assert (x-home[0])*(1000-home[0]) + (y-home[1])*(1000-home[1]) < 0
    factories = [p for p, role in occupied.items() if role.endswith('Factory')]
    assert sum(min(np.linalg.norm(np.subtract(p, q)) for q in factories if q != p) <= 80 for p in factories) >= 6
