"""战术网络必须通过实际对局入口取得图鉴、分兵并尊重联网时钟。"""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from battle import play
from fronts import Fronts
from tactical_flex import SIZE, Squadron, decode


def unit(uid, role, **changes):
    data = dict(id=uid, type=role, x=150, y=200, hp=300, progress=1, side='own',
                combat=True, building=False, speed=1, can_attack=True, targets={'ground': True})
    return data | changes


def test_flex_rejects_wrong_network():
    with pytest.raises(ValueError):
        decode(np.zeros(299))


def test_seed_initializes_every_projection_and_training_preserves_center():
    from evolve import initial_weights, perturb
    from network import DEFAULT_SEED
    from tactical_flex import SHAPES

    center = initial_weights(DEFAULT_SEED, SHAPES)
    assert 3158 == center.size
    np.testing.assert_array_equal(center, initial_weights(2637517675, SHAPES))
    other = initial_weights(17, SHAPES)
    for x, y in zip(decode(center)[::2], decode(other)[::2]):
        assert np.any(x != y) and np.any(x)
    candidate = perturb(center, SHAPES, np.random.default_rng(1), 0, ['wave', 'defense'])
    assert [center.size - 14, center.size - 6] == np.flatnonzero(candidate != center).tolist()
    np.testing.assert_array_equal(center, initial_weights(DEFAULT_SEED, SHAPES))


def test_forward_mine_gets_ground_and_air_cover_before_builder_returns_home():
    state = dict(width=2400, height=2400, tick=3960, resources=[[1110, 1110]],
                 terrain=dict(rows=120, cols=120, cells='3' * 14400))
    units = [unit(1, 'commandCenter', x=550, y=2110, building=True, combat=False),
             unit(2, 'extractorT1', x=1110, y=1110, building=True, combat=False),
             unit(3, 'builder', x=1144, y=1184, combat=False,
                  options={'airFactory': 1000, 'c_turret_t1': 500, 'c_antiAirTurret': 600})]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        for expected in ('c_turret_t1', 'c_antiAirTurret'):
            order, = squad.orders(state, dict(team=0, credits=2300, units=units), None)
            assert expected == order['type']
            assert 80 <= np.hypot(order['x'] - 1110, order['y'] - 1110) <= 165
            units.append(unit(len(units) + 1, expected, x=order['x'], y=order['y'],
                              building=True, combat=False))
            state['tick'] += 1080


def test_sparse_opening_rallies_and_regroups_instead_of_feeding_single_units():
    hq = unit(1, 'commandCenter', building=True, combat=False)
    army = [unit(uid, 'c_tank') for uid in range(2, 7)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.deploy(dict(width=2200, height=2200, resources=[]), [hq])
        squad.aggression, squad.recall, squad.nearby_now = 1, 0, []
        for tick, size, attacking in [(5400, 2, False), (6120, 5, True), (7200, 1, False)]:
            list(squad.maneuver(0, army[:size], [], 8, tick))
            assert attacking is squad.attack


def test_newly_built_aircraft_must_reach_forward_mine_before_first_push():
    hq = unit(1, 'commandCenter', x=550, y=2110, building=True, combat=False)
    wing = [unit(i, 'lightGunship', x=x, y=y, airborne=True) for i, (x, y) in
            enumerate([(1216, 1349), (1084, 1562), (649, 2197)], 2)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.deploy(dict(width=2400, height=2400, resources=[]), [hq])
        squad.rally = (1270, 1290)
        squad.aggression, squad.recall, squad.nearby_now = .82, 0, []
        orders = list(squad.maneuver(0, wing, [], 8, 4320))
        assert {squad.rally} == {(o['x'], o['y']) for o in orders}
        assert squad.first_push is None
        wing[-1].update(x=1200, y=1350)
        list(squad.maneuver(0, wing, [], 8, 5400))
        assert 5400 == squad.first_push


def test_rush_adds_air_cover_from_available_catalog_options():
    units = [unit(1, 'commandCenter', building=True, combat=False),
             unit(2, 'airFactory', building=True, combat=False, options={'lightGunship': 250, 'modEscort': 600}),
             unit(3, 'lightGunship', airborne=True)]
    roster = {'airFactory': dict(factory=True), 'lightGunship': dict(movement='AIR', speed=1, max_hp=50,
              targets={'ground': True}, weapons=[dict(can_attack=True, damage=10, delay_ticks=40)]),
              'modEscort': dict(movement='AIR', speed=2, max_hp=250,
              targets={'air': True}, weapons=[dict(can_attack=True, damage=25, delay_ticks=40)])}
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster=roster, fronts=fronts)
        orders = squad.orders(dict(width=2400, height=2400, resources=[], tick=3060),
                              dict(team=0, credits=1219, units=units), None)
        assert ['modEscort'] == [o['type'] for o in orders if o['kind'] == 'produce']
        units.append(unit(4, 'builder', combat=False, busy=True))
        squad.pending[4] = 'extractorT1', (1200, 1200), 700
        orders = squad.orders(dict(width=2400, height=2400, resources=[], tick=3240),
                              dict(team=0, credits=1219, units=units), None)
        assert not any(o['kind'] == 'produce' for o in orders)


def test_builders_share_outpost_reservations_but_not_enemy_cover():
    state = dict(width=2400, height=2400, tick=3960, resources=[[1110, 1110]],
                 terrain=dict(rows=120, cols=120, cells='3' * 14400))
    builders = [unit(i, 'builder', x=1100, y=1190, combat=False,
                     options={'c_turret_t1': 500, 'c_antiAirTurret': 600}) for i in (4, 5)]
    units = [unit(1, 'commandCenter', building=True, combat=False),
             unit(2, 'extractorT1', x=1110, y=1110, building=True, combat=False),
             unit(3, 'c_turret_t1', side='enemy', x=1230, y=1110, building=True, combat=False)]
    roster = {'extractorT1': dict(range=None), 'c_turret_t1': dict(range=155)}
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster=roster, fronts=fronts)
        player = dict(team=0, credits=450, units=units + builders)
        assert [] == squad.orders(state, player, None)
        assert not squad.tried
        orders = squad.orders(state, player | dict(credits=1100), None)
        assert ['c_turret_t1', 'c_antiAirTurret'] == [o['type'] for o in orders]
        assert 2 == len(squad.tried)
        assert np.hypot(orders[0]['x']-1110, orders[0]['y']-1110) <= 155


@pytest.mark.parametrize('coast,expected', [(False, 'airFactory'), (True, 'seaFactory')])
def test_first_factory_survives_late_return_from_mine(coast, expected):
    row = '3'*60 + ('4' if coast else '3')*100
    state = dict(width=3200, height=2000, resources=[], tick=6840,
                 terrain=dict(rows=100, cols=160, cells=row*100))
    units = [unit(1, 'commandCenter', x=850, building=True, combat=False),
             unit(2, 'builder', x=900, combat=False, options={'airFactory': 1000, 'seaFactory': 1000}),
             unit(3, 'c_antiAirTurret', x=700, combat=False, building=True,
                  options={'c_antiAirTurretT2': 1200})]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        order, = squad.orders(state, dict(team=0, credits=1600, units=units), None)
        assert expected == order['type']


@pytest.mark.parametrize('credits,expected', [(3383, ['airFactory', 'extractorT2']), (3000, ['airFactory'])])
def test_local_builder_opens_production_before_both_builders_leave_for_side_mines(credits, expected):
    state = dict(width=2400, height=2400, resources=[[310, 2150], [1110, 1110], [1270, 1290]], tick=1260)
    units = [unit(1, 'commandCenter', x=550, y=2110, building=True, combat=False),
             unit(2, 'extractorT1', x=310, y=2150, building=True, combat=False, options={'extractorT2': 1400}),
             unit(3, 'builder', x=390, y=2110, combat=False, options={'extractorT1': 700, 'airFactory': 1000}),
             unit(4, 'builder', x=960, y=1500, busy=True, combat=False)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.pending[4] = 'extractorT1', (1270, 1290), 700
        orders = squad.orders(state, dict(team=0, credits=credits, units=units), None)
        assert expected == [o['type'] for o in orders]


def test_save_for_upgrade_instead_of_buying_a_light_gunship_every_cycle():
    roster = {'airFactory': dict(factory=True),
              'lightGunship': dict(speed=1, movement='AIR', max_hp=50, can_attack=True,
                                   weapons=[dict(can_attack=True, damage=10, delay_ticks=40)])}
    units = [unit(1, 'commandCenter', building=True, combat=False),
             unit(2, 'airFactory', building=True, combat=False, options={'lightGunship': 250}),
             unit(3, 'extractorT2', building=True, combat=False)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster=roster, fronts=fronts)
        state = dict(tick=14400, resources=[], width=2400, height=2400)
        assert [] == squad.orders(state, dict(team=0, credits=450, units=units), None)
        units[1]['options']['upgrade:110'] = 1500
        order, = squad.orders(state, dict(team=0, credits=1500, units=units), None)
        assert 'upgrade:110' == order['type']


def test_mine_artillery_outranges_siege_and_does_not_starve_home_upgrade():
    units = [unit(1, 'commandCenter', building=True, combat=False),
             unit(2, 'extractorT2', building=True, combat=False),
             unit(3, 'c_turret_t1', x=1080, building=True, combat=False,
                  options={'c_turret_t2_gun': 1000, 'c_turret_t1_artillery': 1600}),
             unit(4, 'landFactory', building=True, combat=False, options={'c_tank': 350})]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        state = dict(tick=6120, resources=[], width=2400, height=2400)
        player = dict(team=0, credits=1800, units=units)
        assert 'c_turret_t1_artillery' == squad.orders(state, player, None)[0]['type']
        units[2].update(type='c_turret_t1_artillery', options={})
        state['tick'] = 9900
        player['credits'] = 3800
        assert [] == squad.orders(state, player, None)
        units[1]['options'] = {'extractorT3': 4000}
        player['credits'] = 4000
        order, = squad.orders(state, player, None)
        assert 'extractorT3' == order['type']


def test_first_upgrade_reserves_for_safe_mine_but_releases_for_emergencies():
    units = [unit(1, 'commandCenter', building=True, combat=False),
             unit(2, 'builder', combat=False, options={'landFactory': 700}),
             unit(3, 'extractorT2', building=True, combat=False, x=980),
             unit(4, 'extractorT2', building=True, combat=False, x=300),
             unit(5, 'airFactory', building=True, combat=False, options={'upgrade:110': 1500})]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        state = dict(tick=9000, resources=[], width=2400, height=2400)
        player = dict(team=0, credits=1600, units=units)
        assert [] == squad.orders(state, player, None)
        threatened = player | dict(units=units + [unit(6, 'hoverTank', side='enemy', x=200)])
        assert squad.orders(state, threatened, None)
        player['credits'] = 4000
        assert squad.orders(state, player, None)  # 模组可能根本不提供三级矿。
        for mine in units[2:4]:
            mine['options'] = {'extractorT3': 4000}
        assert [dict(team=0, unit=4, kind='produce', type='extractorT3')] == squad.orders(state, player, None)


def test_outpost_under_siege_gets_reinforcements_before_flak_upgrade():
    state = dict(width=2400, height=2400, tick=13860, resources=[[1110, 1110]],
                 terrain=dict(rows=120, cols=120, cells='3' * 14400))
    units = [unit(1, 'commandCenter', x=550, y=2110, building=True, combat=False),
             unit(2, 'extractorT1', x=1110, y=1110, building=True, combat=False),
             unit(3, 'c_antiAirTurret', x=1140, y=1200, building=True, combat=False,
                  options={'c_antiAirTurretT2': 1200}),
             unit(4, 'landFactory', x=730, y=2110, building=True, combat=False, options={'c_tank': 350}),
             unit(5, 'c_artillery', x=1136, y=824, side='enemy', range=290)]
    roster = {'landFactory': dict(factory=True), 'c_tank': dict(movement='LAND', speed=1, max_hp=210,
              targets={'ground': True}, weapons=[dict(can_attack=True, damage=25, delay_ticks=30)])}
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster=roster, fronts=fronts)
        orders = squad.orders(state, dict(team=0, credits=1337, units=units), None)
        assert ['c_tank'] == [o['type'] for o in orders]


def test_early_relief_cannot_starve_first_upgrade_and_resumes_during_construction():
    state = dict(width=2400, height=2400, tick=7380, resources=[])
    units = [unit(1, 'commandCenter', building=True, combat=False),
             unit(2, 'extractorT2', building=True, combat=False),
             unit(3, 'extractorT2', x=800, building=True, combat=False),
             unit(4, 'airFactory', building=True, combat=False, options={'lightGunship': 250}),
             unit(5, 'c_artillery', x=850, side='enemy', range=290)]
    roster = {'airFactory': dict(factory=True), 'lightGunship': dict(movement='AIR', speed=1, max_hp=50,
              targets={'ground': True}, weapons=[dict(can_attack=True, damage=10, delay_ticks=40)])}
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster=roster, fronts=fronts)
        player = dict(team=0, credits=735, units=units)
        assert 'lightGunship' == squad.orders(state, player, None)[0]['type']
        state['tick'] = 9000
        assert [] == squad.orders(state, player, None)
        units[1].update(queued=1, busy=True)
        assert 'lightGunship' == squad.orders(state, player | dict(credits=2000), None)[0]['type']


def test_standard_factory_uses_an_available_mod_replacement():
    state = dict(width=2400, height=2400, tick=5400, resources=[])
    units = [unit(1, 'commandCenter', building=True, combat=False),
             unit(2, 'landFactory', building=True, combat=False, options={'modTank': 450})]
    roster = {'landFactory': dict(factory=True), 'c_tank': dict(replaced_by='modTank'),
              'modTank': dict(movement='LAND', speed=1, max_hp=210, targets={'ground': True},
                              weapons=[dict(can_attack=True, damage=25, delay_ticks=30)])}
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster=roster, fronts=fronts)
        order, = squad.orders(state, dict(team=0, credits=500, units=units), None)
        assert 'modTank' == order['type']


def test_live_mod_factory_and_two_fronts(monkeypatch):
    fighter = dict(type='modFighter', movement='HOVER', speed=2, max_hp=420,
                   can_attack=True, targets={'ground': True},
                   weapons=[dict(can_attack=True, damage=60, delay_ticks=20)])
    roster = [fighter, dict(type='modPlant', building=True, factory=True)]
    units = [unit(1, 'commandCenter', building=True, combat=False),
             unit(2, 'modPlant', building=True, combat=False, options={'modFighter': 500}),
             unit(3, 'extractorT1', side='enemy', building=True, combat=False, x=1700),
             unit(4, 'c_tank', side='enemy', x=400)]
    units.extend(unit(i, 'modFighter', speed=i) for i in range(10, 16))
    player = dict(team=7, credits=1000, units=units)

    class Live:
        tick = 20000

        async def call(self, method, **args):
            if method == 'joinLive':
                return
            if method == 'catalog':
                return {'units': roster, 'total': len(roster)}
            assert 'map-model-act' == method and 0 == args['ticks']
            if self.tick > 20000:
                assert 7 == len(args['orders'])
                orders = {o['unit']: o for o in args['orders']}
                assert {7} == {o['team'] for o in orders.values()}
                assert 'modFighter' == orders[2]['type']
                assert {1700} == {orders[i]['x'] for i in (14, 15)}
                assert {400} == {orders[i]['x'] for i in (10, 11, 12, 13)}
            self.tick += 60
            return dict(tick=self.tick, outcome='playing', accepted=len(args['orders']),
                        opponents={}, players=[player], resources=[], width=2000, height=2000)

    async def no_sleep(_):
        pass

    monkeypatch.setattr(asyncio, 'sleep', no_sleep)
    args = SimpleNamespace(live=True, collect=None, ticks=60, weights=Path('candidate.npy'), tactics='flex')
    report = asyncio.run(play(Live(), 'live', None, args, np.zeros(SIZE)))
    assert {'raid': 2, 'main': 4} == report['front_orders']
    assert 2 == report['catalog_size']
    assert [7] == report['teams']
