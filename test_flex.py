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


def test_survival_protects_headquarters_instead_of_leaving_for_a_remote_mine():
    state = dict(width=2700, height=2500, tick=0, mode='survival',
                 resources=[[2430, 1650], [1230, 1430]],
                 terrain=dict(rows=125, cols=135, cells='3' * (125 * 135)))
    units = [unit(1, 'commandCenter', x=2430, y=1470, building=True, combat=False, options={'builder': 500}),
             unit(2, 'builder', x=2430, y=1530, combat=False,
                  options={'extractorT1': 700, 'c_antiAirTurret': 600, 'landFactory': 700})]
    player = dict(team=0, units=units, credits=2100)
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        mine, = squad.orders(state, player, None)
        assert ('extractorT1', 2430, 1650) == (mine['type'], mine['x'], mine['y'])
        units.append(unit(3, 'extractorT1', x=2430, y=1650, combat=False, building=True))
        state['tick'] = 1260
        flak, = squad.orders(state, player, None)
        assert 'c_antiAirTurret' == flak['type']
        assert np.hypot(flak['x'] - 2430, flak['y'] - 1470) < 200
        units.extend(unit(i, 'heavyTank', x=2320, y=1500) for i in range(4, 16))
        units[1]['busy'] = True
        state['tick'] = 21600
        orders = squad.orders(state, player, None)
        assert not squad.attack and squad.first_push is None
        rally = [o for o in orders if o['kind'] == 'attack']
        assert 12 == len(rally)
        assert all(np.hypot(o['x'] - 2430, o['y'] - 1470) < 200 for o in rally)
        units.append(unit(22, 'hoverTank', side='enemy', x=2100, y=1430))
        state['tick'] += 360
        orders = squad.orders(state, player, None)
        assert {(2100, 1430)} == {(o['x'], o['y']) for o in orders if o['kind'] == 'attack'}


def test_mobile_builder_opens_a_factory_before_returning_to_combat():
    state = dict(tick=0, width=2200, height=2200, resources=[],
                 terrain=dict(rows=110, cols=110, cells='3' * 12100))
    spider = unit(1, 'experimentalSpider', x=900, y=900, options={'landFactory': 700, 'repairbay': 1500})
    enemy = unit(9, 'heavyTank', x=1220, y=900, side='enemy')
    player = dict(team=0, credits=75000, units=[spider, enemy])
    roster = {'experimentalSpider': dict(builder=True, factory=True, movement='OVER_CLIFF')}
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster=roster, fronts=fronts)
        order, = squad.orders(state, player, None)
        assert ('build', 'landFactory', 1) == (order['kind'], order['type'], order['unit'])
        spider['busy'] = True
        state['tick'] += 360
        assert [] == squad.orders(state, player, None)
        spider['busy'] = False
        player['units'].append(unit(2, 'landFactory', x=order['x'], y=order['y'], building=True,
                                    combat=False, options={'builder': 500}))
        state['tick'] += 1800
        orders = {o['unit']: o for o in squad.orders(state, player, None)}
        assert 'builder' == orders[2]['type']
        assert ('attack', 1220, 900) == (orders[1]['kind'], orders[1]['x'], orders[1]['y'])


def test_training_revision_names_only_clean_source_in_china_time(tmp_path, monkeypatch):
    from datetime import datetime, timedelta
    import subprocess
    import evolve

    source = tmp_path / 'evolve.py'
    monkeypatch.setattr(evolve, '__file__', str(source))
    assert 'version' not in evolve.training_revision()
    subprocess.run(['git', 'init', '-q'], cwd=tmp_path, check=True)
    subprocess.run(['git', '-c', 'user.name=Test', '-c', 'user.email=test@example.org',
                    'commit', '--no-gpg-sign', '--allow-empty', '-qm', 'initial'], cwd=tmp_path, check=True)
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=tmp_path, text=True).strip()
    info = evolve.training_revision()
    started = datetime.fromisoformat(info['started_at'])
    assert timedelta(hours=8) == started.utcoffset()
    assert commit == info['commit']
    assert f'{started:%Y-%m-%d_%H:%M:%S}_{commit[:7]}' == info['version']
    source.write_text('# local', encoding='utf8')
    assert 'version' not in evolve.training_revision()


def test_seed_initializes_every_projection_and_training_preserves_center():
    from evolve import initial_weights, perturb
    from network import DEFAULT_SEED
    from tactical_flex import SHAPES

    center = initial_weights(DEFAULT_SEED, SHAPES)
    assert 16046 == center.size == SIZE
    np.testing.assert_array_equal(center, initial_weights(2637517675, SHAPES))
    other = initial_weights(17, SHAPES)
    for x, y in zip(decode(center)[::2], decode(other)[::2]):
        assert np.any(x != y) and np.any(x)
    candidate = perturb(center, SHAPES, np.random.default_rng(1), 0, ['wave', 'defense'])
    assert [center.size - 14, center.size - 6] == np.flatnonzero(candidate != center).tolist()
    np.testing.assert_array_equal(center, initial_weights(DEFAULT_SEED, SHAPES))


def test_previous_flex_weights_replay_and_resume_with_their_original_layout():
    from hashlib import sha256
    from io import BytesIO
    from evolve import initial_weights, perturb
    from tactical_flex import LEGACY_SHAPES, weight_shapes

    seed = 2637517675
    center = initial_weights(seed, LEGACY_SHAPES)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    for _ in range(3):
        candidate = perturb(center, weight_shapes(center), rng, 0, None)
    assert 3158 == candidate.size
    archive = BytesIO()
    np.save(archive, candidate, allow_pickle=False)
    assert 'db3f880372c467917275748f664904273d6d9a270b60972de019ff8457c474c6' == sha256(archive.getvalue()).hexdigest()
    with Fronts() as fronts:
        squad = Squadron(candidate, roster={}, fronts=fronts)
        state = dict(width=2200, height=2200, tick=0, resources=[])
        hq = unit(1, 'commandCenter', building=True, combat=False, options={'builder': 500})
        order, = squad.orders(state, dict(team=0, credits=4000, units=[hq]), None)
        assert 'builder' == order['type']
        assert (27, 48) == squad.params[0].shape


def test_flex_distinguishes_high_incomes_and_mobile_front_composition():
    from evolve import initial_weights
    from tactical_flex import SHAPES

    hq = unit(1, 'commandCenter', building=True, combat=False)
    squadron = [unit(2, 'mechGun'), unit(3, 'mechGun')]
    with Fronts() as fronts:
        def decision(income, army):
            squad = Squadron(initial_weights(2637517675, SHAPES), roster={}, fronts=fronts)
            state = dict(width=2200, height=2200, tick=24000, resources=[])
            squad.orders(state, dict(team=0, credits=2000, units=[hq, *army], income=income), None)
            assert (40, 128) == squad.params[0].shape
            return squad.smoothed
        baseline = decision(180, squadron)
        assert not np.allclose(baseline, decision(500, squadron))
        escort = unit(3, 'modAAMech', targets={'air': True}, max_shield=500, shield=200)
        assert not np.allclose(baseline, decision(180, [squadron[0], escort]))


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


def test_home_threat_redirects_main_attack_and_preserves_economy_raid():
    state = dict(width=2200, height=2200, resources=[])
    hq = unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False)
    threat = unit(20, 'heavyTank', x=990, y=1400, side='enemy')
    distant = unit(21, 'extractorT1', x=1590, y=1050, side='enemy', building=True)
    army = [unit(uid, 'c_tank', x=990 + uid, y=1670) for uid in range(2, 8)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.deploy(state, [hq])
        squad.attack = True
        squad.aggression = .82
        squad.recall = 0
        squad.nearby_now = [threat]
        orders = list(squad.maneuver(0, army, [threat, distant], 6, 7200))
    assert squad.attack
    assert {(threat['x'], threat['y'])} == {
        (order['x'], order['y']) for order in orders if order['unit'] in {4, 5, 6, 7}
    }
    assert {(distant['x'], distant['y'])} == {
        (order['x'], order['y']) for order in orders if order['unit'] in {2, 3}
    }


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


def test_first_expansion_claims_and_stages_on_the_reachable_midfield_mine():
    resources = [[1010, 270], [1590, 1050], [470, 1070], [1070, 1790]]
    state = dict(width=2200, height=2200, tick=720, resources=resources,
                 terrain=dict(rows=110, cols=110, cells='3' * 12100))
    units = [unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False),
             unit(2, 'extractorT1', x=1070, y=1790, building=True, combat=False),
             unit(3, 'builder', x=980, y=1600, combat=False,
                  options={'extractorT1': 700, 'airFactory': 1000}),
             unit(4, 'builder', x=1000, y=1650, combat=False,
                  options={'extractorT1': 700})]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        orders = squad.orders(state, dict(team=0, credits=2500, units=units), None)
    assert (1590, 1050) == squad.center_mine
    assert (1590, 1050) == squad.route[0]
    assert [(1590, 1050), (470, 1070)] == squad.route[:2]
    assert (1590, 1050) == squad.rally
    assert (1590.0, 1050.0) in {(o['x'], o['y']) for o in orders if o.get('type') == 'extractorT1'}


@pytest.mark.parametrize('bridge,expected', [(True, (1230, 1210)), (False, (2350, 1250))])
def test_two_sides_sends_the_second_builder_to_reachable_center_beyond_local_radius(bridge, expected):
    # Two Sides 的两处中矿都在基地 1150 以外，断桥时只能开采同岸的矿。
    row = '3' * 75 + ('3' if bridge else '4') + '3' * 44
    state = dict(width=2400, height=2400, tick=720,
                 resources=[[1230, 1050], [1230, 1210], [2350, 1250], [1510, 2170], [2270, 2210]],
                 terrain=dict(rows=120, cols=120, cells=row * 120))
    units = [unit(1, 'commandCenter', x=2130, y=2170, building=True, combat=False),
             unit(2, 'extractorT1', x=2270, y=2210, building=True, combat=False),
             unit(3, 'builder', x=2130, y=2250, combat=False, options={'extractorT1': 700})]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        order, = squad.orders(state, dict(team=0, credits=3124, units=units), None)
        assert expected == (order['x'], order['y']) == squad.route[0] == squad.rally
        if bridge:
            assert (1230, 1050) == squad.route[1]


@pytest.mark.parametrize(('tick', 'factory', 'expected'), [
    (3240, False, 'landFactory'),
    (9000, True, 'airFactory'),
])
def test_high_water_land_connected_map_opens_ground_then_air_factory(tick, factory, expected):
    cells = bytearray([4] * (110 * 110))
    for y in range(20, 92):
        for x in range(45, 87):
            cells[y * 110 + x] = 3
    terrain = dict(rows=110, cols=110, cells=''.join(format(cell, 'x') for cell in cells))
    resources = [[1010, 270], [1590, 1050], [470, 1070], [1070, 1790]]
    state = dict(width=2200, height=2200, tick=tick, resources=resources, terrain=terrain)
    units = [unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False),
             unit(2, 'extractorT1', x=1070, y=1790, building=True, combat=False),
             unit(3, 'builder', x=980, y=1600, combat=False,
                  options={'airFactory': 1000, 'landFactory': 700, 'seaFactory': 1000})]
    if factory:
        units.extend((unit(4, 'extractorT1', x=1590, y=1050, building=True, combat=False),
                      unit(5, 'landFactory', x=1090, y=1670, building=True, combat=False,
                           options={'c_tank': 350})))
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.strategy = lambda *args: (6, 3, 1.5, 2, 3, 1, .8, 1, 1, 1, 1, 4, 10, 1)
        orders = squad.orders(state, dict(team=0, credits=2500, units=units), None)
    assert squad.terrain.water > .5
    assert squad.terrain.docks
    assert squad.terrain.reachable(squad.center_mine)
    assert not squad.island
    assert expected == next(o['type'] for o in orders if o['kind'] == 'build')
    assert 'landFactory' == squad.opening[0]


def test_mech_factory_holds_the_ground_line_and_fields_mobile_anti_air():
    state = dict(width=2200, height=2200, tick=1260, resources=[[1590, 1050], [1070, 1790]],
                 terrain=dict(rows=110, cols=110, cells='3' * 12100))
    units = [unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False),
             unit(2, 'extractorT1', x=1070, y=1790, building=True, combat=False),
             unit(3, 'extractorT1', x=1590, y=1050, building=True, combat=False),
             unit(4, 'builder', x=980, y=1600, combat=False,
                  options={'landFactory': 700, 'mechFactory': 1000})]
    roster = {'mechFactory': dict(factory=True), 'mechMissile': dict(targets={'air': True}),
              'mechGun': dict(targets={'ground': True})}
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster=roster, fronts=fronts)
        player = dict(team=0, credits=2500, units=units)
        order, = squad.orders(state, player, None)
        assert 'mechFactory' == order['type']
        units.append(unit(5, order['type'], x=order['x'], y=order['y'], combat=False, building=True,
                          options={'mechGun': 600, 'mechMissile': 900, 'mechArtillery': 1400}))
        for tick, expected in [(2520, 'mechGun'), (3420, 'mechGun'), (4320, 'mechMissile'), (8100, 'mechArtillery')]:
            state['tick'] = tick
            production, = [o for o in squad.orders(state, player, None) if o['kind'] == 'produce']
            assert expected == production['type']
            units.append(unit(len(units) + 1, expected, x=990, y=1600))


def test_established_outpost_extends_mining_range_without_sending_workers_across_water():
    state = dict(width=4000, height=2400, tick=9000,
                 resources=[[250, 550], [1150, 550], [1350, 550], [1550, 550], [3550, 550]],
                 terrain=dict(rows=120, cols=200, cells='3' * 4000 + ('3' * 63 + '4' * 7 + '3' * 130) * 100))
    units = [unit(1, 'commandCenter', x=250, y=400, building=True, combat=False),
             unit(2, 'extractorT1', x=250, y=550, building=True, combat=False),
             unit(3, 'extractorT1', x=1150, y=550, building=True, combat=False),
             unit(4, 'builder', x=1150, y=650, combat=False, options={'extractorT1': 700}),
             unit(5, 'landFactory', x=350, y=400, combat=False, building=True)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        order, = squad.orders(state, dict(team=0, credits=2000, units=units), None)
        assert (1550, 550) == (order['x'], order['y'])
        units[2]['progress'] = .5
        squad.tried.clear()
        assert [] == squad.orders(state, dict(team=0, credits=2000, units=units), None)


def test_builder_ships_claim_distinct_coastal_mines_in_their_own_sea():
    # 中岛隔开两个海盆。右侧海岸和岛屿内陆都超出左侧工程船的施工范围。
    row = '3' * 20 + '4' * 35 + '3' * 40 + '4' * 35 + '3' * 20
    state = dict(width=3000, height=1800, tick=0, terrain=dict(rows=90, cols=150, cells=row * 90),
                 resources=[[150, 950], [1150, 550], [1170, 1250], [1510, 900], [1850, 870]])
    units = [unit(1, 'commandCenter', x=170, y=800, combat=False, building=True),
             unit(2, 'seaFactory', x=530, y=920, combat=False, building=True,
                  options={'builderShip': 500, 'missileShip': 900}),
             unit(3, 'extractorT1', x=150, y=950, combat=False, building=True)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        player = dict(team=0, credits=3000, units=units)
        ship, = squad.orders(state, player, None)
        assert 'builderShip' == ship['type']
        units[1]['queued'] = 1
        units.extend(unit(i, 'builderShip', x=690, y=920, combat=False, options={'extractorT1': 700})
                     for i in (4, 5, 6))
        state['tick'] = 2160
        orders = squad.orders(state, player, None)
        assert ['build', 'build'] == [o['kind'] for o in orders]
        assert {(1150, 550), (1170, 1250)} == {(o['x'], o['y']) for o in orders}
        for u in units[3:5]:
            u['busy'] = True
        state['tick'] = 5400
        assert [] == squad.orders(state, player, None)
        units.append(unit(7, 'seaFactory', x=2130, y=920, combat=False, building=True,
                          options={'builderShip': 500, 'missileShip': 900}))
        order, = squad.orders(state, player, None)
        assert (7, 'builderShip') == (order['unit'], order['type'])
        units.pop()
        units[-1]['x'] = 2100
        order, = squad.orders(state, player, None)
        assert (1850, 870) == (order['x'], order['y'])


def test_shipyard_skips_claimed_or_threatened_coasts():
    row = '3' * 20 + '4' * 40 + '3' * 20
    state = dict(width=1600, height=1200, tick=3600, terrain=dict(rows=60, cols=80, cells=row * 60),
                 resources=[[1300, 250], [1300, 950]])
    units = [unit(1, 'commandCenter', x=200, y=600, combat=False, building=True),
             unit(2, 'seaFactory', x=540, y=620, combat=False, building=True,
                  options={'builderShip': 500, 'missileShip': 900}),
             unit(3, 'extractorT1', x=1300, y=250, combat=False, side='other', building=True),
             unit(4, 'battleShip', x=1120, y=980, side='enemy')]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        player = dict(team=0, credits=1500, units=units)
        assert 'missileShip' == squad.orders(state, player, None)[0]['type']
        units.pop()
        state['tick'] += 1800
        assert 'missileShip' == squad.orders(state, player, None)[0]['type']
        state['tick'] += 1800
        assert 'builderShip' == squad.orders(state, player, None)[0]['type']


def test_shipyard_prefers_deep_water_then_rebuilds_after_a_confirmed_site():
    row = '3' * 20 + '4' * 60
    state = dict(width=1600, height=1200, tick=3600, terrain=dict(rows=60, cols=80, cells=row * 60),
                 resources=[])
    hq = unit(1, 'commandCenter', x=270, y=400, combat=False, building=True)
    builder = unit(2, 'builder', x=370, y=500, combat=False, options={'seaFactory': 1000})
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.deploy(state, [hq])
        squad.route = [(430, 900)]
        squad.dock_attempt = 29
        player = dict(team=0, credits=2000, units=[hq, builder])
        order, = squad.orders(state, player, None)
        assert order['x'] >= 490
        dock = unit(3, 'seaFactory', x=order['x'], y=order['y'], combat=False, building=True)
        squad.orders(dict(state, tick=5400), player | dict(units=[hq, builder, dock]), None)
        rebuilt, = squad.orders(dict(state, tick=7200), player, None)
        assert (dock['x'], dock['y']) == (rebuilt['x'], rebuilt['y'])


def test_profitable_islands_use_coastal_airfields_and_heavy_fleets():
    row = '3' * 20 + '4' * 55 + '3' * 35
    state = dict(width=2200, height=2200, tick=36000, terrain=dict(rows=110, cols=110, cells=row * 110),
                 resources=[[1590, 950], [1610, 1550]])
    units = [unit(1, 'commandCenter', x=200, y=600, combat=False, building=True),
             unit(2, 'seaFactory', x=540, y=620, combat=False, building=True,
                  options={'battleShip': 1500, 'missileShip': 900, 'heavyBattleship': 6000}),
             unit(3, 'extractorT3', x=1590, y=950, combat=False, building=True),
             unit(4, 'builderShip', x=1390, y=950, combat=False, options={'airFactory': 1000}),
             unit(5, 'airFactory', x=230, y=830, building=True, combat=False,
                  options={'lightGunship': 250, 'c_interceptor': 600, 'bomber': 4000, 'heavyInterceptor': 1200}),
             unit(6, 'heavyInterceptor', airborne=True, targets={'air': True}),
             unit(7, 'extractorT3', x=1610, y=1550, combat=False, building=True),
             unit(8, 'heavyInterceptor', x=1000, y=900, airborne=True, side='enemy', targets={'air': True})]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        player = dict(team=0, credits=18000, income=420, units=units)
        orders = {o['unit']: o for o in squad.orders(state, player, None)}
        assert 'airFactory' == orders[4]['type']
        assert 1500 < orders[4]['x'] < 1730
        assert 80 <= np.hypot(orders[4]['x'] - 1590, orders[4]['y'] - 950) <= 240
        assert 'bomber' == orders[5]['type']
        assert 'heavyBattleship' == orders[2]['type']
        units[-1]['x'] = 1300
        assert all(o['unit'] != 4 for o in squad.orders(state, player, None))


@pytest.mark.parametrize('gap', [True, False])
def test_hover_barrier_keeps_a_local_guard_and_frees_funds_for_aircraft(gap):
    # c 为悬浮可过的水面，0 为横断水域的不可通行带，b 为可建造陆地。
    row = 'b' * 20 + 'c' * 40 + ('0' if gap else 'c') * 5 + 'c' * 65 + 'b' * 20
    state = dict(width=3000, height=1400, tick=21600, resources=[],
                 terrain=dict(rows=70, cols=150, cells=row * 70))
    units = [unit(1, 'commandCenter', x=250, y=700, building=True, combat=False),
             unit(2, 'seaFactory', x=530, y=700, building=True, combat=False, options={'heavyBattleship': 6000}),
             unit(3, 'landFactory', x=250, y=450, building=True, combat=False, options={'heavyHoverTank': 1000}),
             unit(4, 'airFactory', x=250, y=900, building=True, combat=False, options={'bomber': 4000}),
             unit(5, 'heavyInterceptor', x=260, y=900, airborne=True, targets={'air': True})]
    units.extend(unit(i, 'heavyHoverTank', x=510, y=410+i) for i in range(10, 21))
    roster = {'heavyHoverTank': dict(movement='HOVER'), 'heavyBattleship': dict(movement='WATER')}
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster=roster, fronts=fronts)
        orders = squad.orders(state, dict(team=0, units=units, credits=19000, income=420), None)
        production = {o['type'] for o in orders if o['kind'] == 'produce'}
        assert ({'bomber'} if gap else {'bomber', 'heavyBattleship', 'heavyHoverTank'}) == production
        assert gap == (squad.first_push is None)
        if gap:
            units.extend(unit(i, 'bomber', airborne=True, x=270, y=820) for i in range(21, 28))
            probe = unit(50, 'hoverTank', x=810, y=550, side='enemy')
            squad.nearby_now = [probe]
            orders = list(squad.maneuver(0, units, [probe], 6, 30000))
            assert squad.attack
            assert [810] * 11 == [o['x'] for o in orders if 10 <= o['unit'] <= 20]
            assert 7 == sum(o['x'] > 2000 for o in orders if o['unit'] >= 21)


@pytest.mark.parametrize('credits,queued,expected', [
    (1900, 0, []), (2000, 0, ['upgrade:110']), (5900, 0, []),
    (6000, 0, ['heavyBattleship']), (2000, 1, ['extractorT2']),
])
def test_first_heavy_ship_gets_a_budget_before_coastal_upgrades(credits, queued, expected):
    row = '3' * 20 + '4' * 60 + '3' * 20
    state = dict(width=2000, height=1600, tick=21600,
                 resources=[[130, 610], [1670, 190], [1670, 590], [1670, 990]],
                 terrain=dict(rows=80, cols=100, cells=row * 80))
    offers = {'missileShip': 900, 'builderShip': 500}
    if credits == 2000:
        offers['upgrade:110'] = 2000
    if credits >= 6000:
        offers['heavyBattleship'] = 6000
    units = [unit(1, 'commandCenter', x=170, y=800, building=True, combat=False),
             unit(2, 'builder', x=230, y=860, combat=False, options={'c_turret_t1': 500}),
             unit(3, 'airFactory', x=170, y=990, building=True, combat=False),
             unit(4, 'seaFactory', x=510, y=810, building=True, combat=False, options=offers, queued=queued),
             unit(5, 'extractorT1', x=130, y=610, building=True, combat=False, options={'extractorT2': 1400})]
    units.extend(unit(i, 'extractorT2', x=1670, y=y, building=True, combat=False)
                 for i, y in enumerate((190, 590, 990), 6))
    roster = {'heavyBattleship': {'price': {'credits': 6000}}}
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster=roster, fronts=fronts)
        player = dict(team=0, credits=credits, income=390, units=units)
        orders = squad.orders(state, player, None)
    assert expected == [o['type'] for o in orders if o['kind'] == 'produce']


def test_early_outpost_production_keeps_funds_for_the_first_engineer():
    state = dict(width=2000, height=2000, tick=3060, resources=[])
    hq = unit(1, 'commandCenter', building=True, combat=False)
    factory = unit(2, 'landFactory', building=True, combat=False, options={'scout': 700})
    roster = {'landFactory': dict(factory=True), 'scout': dict(movement='HOVER', speed=1, max_hp=350,
              targets={'ground': True}, weapons=[dict(can_attack=True, damage=17, delay_ticks=50)])}
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster=roster, fronts=fronts)
        squad.deploy(state, [hq])
        squad.ports = [(1800, 200), (200, 1800)]
        squad.rich = True
        player = dict(team=0, units=[hq, factory], credits=789)
        assert [] == squad.orders(state, player, None)
        for action, cost in [('upgrade:110', 2000), ('combatEngineer', 3500)]:
            factory['options'] = {action: cost, 'scout': 700}
            order, = squad.orders(state, player | dict(credits=cost), None)
            assert action == order['type']
        player['units'].append(unit(3, 'heavyTank', side='enemy', x=190))
        assert ['scout'] == [o['type'] for o in squad.orders(state, player, None)]


def test_rich_outposts_keep_the_first_silo_budget_until_the_main_base_is_threatened():
    state = dict(width=2000, height=2000, tick=45000, resources=[],
                 terrain=dict(rows=100, cols=100, cells='b' * 10000))
    hq = unit(1, 'commandCenter', x=270, y=350, combat=False, building=True)
    worker = unit(2, 'builder', x=370, y=300, combat=False, options={'c_turret_t1': 500})
    shipyard = unit(3, 'seaFactory', x=650, y=550, combat=False, building=True,
                    options={'heavyBattleship': 6000})
    units = [hq, worker, shipyard, unit(4, 'airFactory', combat=False, building=True)]
    units.extend(unit(10+i, 'extractorT3', x=300+i*40, y=110, combat=False, building=True) for i in range(9))
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.deploy(state, units)
        squad.ports = [(1800, 200), (200, 1800)]
        squad.rich = True
        squad.mine_front = (550, 110)
        player = dict(team=0, credits=12000, income=380, units=units)
        assert [] == squad.orders(state, player, None)
        worker['options']['nukeLauncherC'] = 45000
        order, = squad.orders(state, player | dict(credits=45000), None)
        assert 'nukeLauncherC' == order['type']
        del worker['options']['nukeLauncherC']
        units.append(unit(5, 'heavyTank', side='enemy', x=270, y=470))
        assert 'heavyBattleship' in [o.get('type') for o in squad.orders(state, player, None)]


def test_exposed_engineer_defends_the_first_mine_and_ignores_enemy_cover():
    state = dict(width=2000, height=2000, tick=14760, resources=[[1570, 190], [1450, 150]],
                 terrain=dict(rows=100, cols=100, cells='b' * 10000))
    engineer = unit(1, 'combatEngineer', x=1500, y=250,
                    options={'extractorT1': 700, 'c_antiAirTurret': 600, 'c_turret_t2_gun': 1500})
    hq = unit(2, 'commandCenter', x=170, y=350, combat=False, building=True)
    units = [engineer, hq, unit(3, 'extractorT1', x=1450, y=150, building=True, combat=False),
             unit(4, 'c_turret_t2_gun', x=1510, y=310, building=True, combat=False),
             unit(5, 'c_antiAirTurret', x=1750, y=170, building=True, combat=False, side='enemy'),
             unit(6, 'c_helicopter', x=1760, y=260, side='enemy', airborne=True)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={'combatEngineer': dict(builder=True)}, fronts=fronts)
        squad.deploy(state, [hq])
        squad.ports = [(1570, 150)]
        order, = squad.orders(state, dict(team=0, units=units, credits=1600), None)
        assert 'c_antiAirTurret' == order['type']
        assert np.hypot(order['x']-1450, order['y']-150) <= 250


def test_single_full_silo_fires_at_scouted_production_instead_of_the_owned_midfield():
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.last = 72000
        squad.route = [(1200, 900), (1000, 1100)]
        squad.center_mine = squad.route[0]
        silo = unit(1, 'nukeLauncherC', x=200, y=300, building=True, combat=False, ammo=4, canLaunch=True)
        mine = unit(2, 'extractorT2', x=1200, y=900, building=True, combat=False)
        factory = unit(3, 'airFactory', x=2100, y=1900, building=True, combat=False, side='enemy')
        ally = unit(4, 'c_tank', x=2000, y=1850, side='other')
        assert [] == list(squad.special_orders(0, [silo, mine], [factory], [ally]))
        assert [dict(team=0, unit=1, kind='launch', x=2100, y=1900)] == list(
            squad.special_orders(0, [silo, mine], [factory]))


def test_island_funds_first_silo_before_hidden_quote_then_strikes_a_scouted_base():
    state = dict(width=3200, height=2400, tick=36000, resources=[],
                 terrain=dict(rows=120, cols=160, cells=('3' * 40 + '4' * 80 + '3' * 40) * 120))
    units = [unit(1, 'commandCenter', x=390, y=1190, building=True, combat=False),
             unit(2, 'builder', x=410, y=1320, combat=False, options={'airFactory': 1000}),
             unit(3, 'airFactory', x=550, y=1190, building=True, combat=False, options={'heavyInterceptor': 1200}),
             unit(4, 'commandCenter', x=2850, y=1210, side='enemy', building=True, combat=False)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        player = dict(team=0, credits=44000, units=units, income=450)
        assert [] == squad.orders(state, player, None)
        units[1]['options']['nukeLauncherC'] = 45000
        player['credits'] = 45000
        order, = squad.orders(state, player, None)
        assert 'nukeLauncherC' == order['type']
        assert squad.depth((order['x'], order['y'])) < 100
        silo = unit(5, 'nukeLauncherC', x=order['x'], y=order['y'], building=True,
                    combat=False, ammo=1, canLaunch=True)
        squad.last += 6000
        assert [] == list(squad.special_orders(0, [silo], []))
        factory = unit(6, 'airFactory', x=2600, y=500, building=True, combat=False, side='enemy')
        for ammo in (2, 1):
            squad.last += 360
            silo['ammo'] = ammo
            assert [dict(team=0, unit=5, kind='launch', x=2850, y=1210)] == list(
                squad.special_orders(0, [silo], [factory]))


def test_full_silo_without_a_scouted_target_keeps_the_attack_active():
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.last = 90000
        squad.route = [(1500, 1500)]
        silo = unit(1, 'nukeLauncherC', building=True, combat=False, ammo=4, canLaunch=True)
        assert [] == list(squad.special_orders(0, [silo], []))
        assert 0 == squad.salvo


def test_dropship_returns_to_clear_ground_and_waits_for_the_reserved_passenger():
    state = dict(width=1800, height=1800, tick=18000, resources=[],
                 terrain=dict(rows=90, cols=90, cells='3' * 8100))
    hq = unit(1, 'commandCenter', x=400, y=1400, building=True, combat=False)
    plane = unit(2, 'dropship', x=1500, y=400, cargo=0, airborne=True, combat=False)
    tank = unit(3, 'c_tank', x=640, y=1500)
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.deploy(state, [hq])
        move, = squad.special_orders(0, [hq, plane, tank], [])
        assert (640, 1500) == (move['x'], move['y'])
        plane.update(x=640, y=1500, airborne=False)
        order, = squad.special_orders(0, [hq, plane, tank], [])
        assert 'board' == order['kind']
        tank['busy'] = True
        assert [] == list(squad.special_orders(0, [hq, plane, tank], []))
        assert tank['id'] == squad.passenger


def test_far_bank_mine_requires_a_friendly_screen_before_expansion():
    state = dict(width=2200, height=2200, tick=10800, resources=[[1590, 1050], [1010, 270]],
                 terrain=dict(rows=110, cols=110, cells='3' * 12100))
    units = [unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False),
             unit(2, 'extractorT1', x=1590, y=1050, building=True, combat=False),
             unit(3, 'builder', x=1590, y=1010, combat=False, options={'extractorT1': 700}),
             unit(4, 'landFactory', x=890, y=1670, combat=False, building=True)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        player = dict(team=0, credits=2500, units=units)
        assert [] == squad.orders(state, player, None)
        units.append(unit(5, 'heavyTank', x=1030, y=300))
        state['tick'] += 180
        order, = squad.orders(state, player, None)
        assert (1010, 270) == (order['x'], order['y'])


def test_safe_expansion_upgrades_a_mine_before_spending_on_an_idle_air_factory():
    state = dict(width=3000, height=3000, tick=14040, resources=[[1200, 1200]],
                 terrain=dict(rows=150, cols=150, cells='3' * 22500))
    units = [unit(1, 'commandCenter', x=500, y=500, combat=False, building=True),
             unit(2, 'extractorT1', x=600, y=600, combat=False, building=True, options={'extractorT2': 1400}),
             unit(3, 'airFactory', x=350, y=500, combat=False, building=True, options={'upgrade:110': 1500})]
    units.extend(unit(i, 'extractorT1', x=700+i*100, y=1100, combat=False, building=True) for i in range(4, 9))
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        order, = squad.orders(state, dict(team=0, credits=1600, units=units), None)
    assert 'extractorT2' == order['type']


@pytest.mark.parametrize('income,cash,expected', [(69, 1800, 0), (150, 1800, 1), (350, 3500, 2)])
def test_ground_capacity_scales_with_income_and_counts_pending_sites(income, cash, expected):
    state = dict(width=2400, height=2400, tick=13500, resources=[[1200, 1200]],
                 terrain=dict(rows=120, cols=120, cells='3' * 14400))
    units = [unit(1, 'commandCenter', x=500, y=500, combat=False, building=True),
             unit(2, 'mechFactory', x=600, y=500, combat=False, building=True),
             unit(3, 'extractorT1', x=1200, y=1200, combat=False, building=True)]
    units.extend(unit(i, 'builder', x=550, y=540, combat=False, options={'mechFactory': 1000})
                 for i in (4, 5, 6))
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.strategy = lambda *args: (9, 4, 3, 8, 11, 3, .6, .82, 1, 1, 1, 4, 10, 1)
        player = dict(team=0, credits=cash, income=income, units=units)
        orders = squad.orders(state, player, None)
        assert ['mechFactory'] * expected == [o['type'] for o in orders]
        assert expected == len({(o['x'], o['y']) for o in orders})
        for builder in units[3:]:
            builder['busy'] = builder['id'] in squad.pending
        state['tick'] += 180
        assert [] == squad.orders(state, player, None)


def test_depleted_column_regroups_before_the_next_sortie():
    state = dict(width=2200, height=2200, resources=[[1590, 1050]],
                 terrain=dict(rows=110, cols=110, cells='3' * 12100))
    hq = unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False)
    mine = unit(2, 'extractorT1', x=1590, y=1050, building=True, combat=False)
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.deploy(state, [hq])
        squad.rally = squad.center_mine
        squad.attack = True
        squad.aggression, squad.recall, squad.nearby_now = 1, 0, []
        survivors = [unit(3, 'mechGun', x=1100, y=500), unit(4, 'mechGun', x=1590, y=1050)]
        orders = list(squad.maneuver(0, [mine, *survivors], [], 9, 12600))
        assert not squad.attack
        assert {squad.rally} == {(o['x'], o['y']) for o in orders}


@pytest.mark.parametrize('credits,expected', [(2500, 'airFactory'), (800, 'c_turret_t1')])
def test_island_completes_first_air_factory_without_starving_midfield_defense(credits, expected):
    cells = bytearray([4] * (110 * 110))
    for y in range(20, 92):
        for x in range(20, 66):
            cells[y * 110 + x] = 3
    terrain = dict(rows=110, cols=110, cells=''.join(format(cell, 'x') for cell in cells))
    resources = [[1150, 1050], [310, 1690], [750, 1800]]
    state = dict(width=2200, height=2200, tick=9000, resources=resources, terrain=terrain)
    units = [unit(1, 'commandCenter', x=550, y=1670, building=True, combat=False),
             unit(2, 'extractorT1', x=310, y=1690, building=True, combat=False),
             unit(3, 'extractorT2', x=1150, y=1050, building=True, combat=False),
             unit(4, 'landFactory', x=650, y=1670, building=True, combat=False),
             unit(5, 'builder', x=1150, y=1050, combat=False,
                  options={'airFactory': 1000, 'c_turret_t1': 500, 'extractorT1': 700})]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        orders = squad.orders(state, dict(team=0, credits=credits, units=units), None)
    assert squad.island
    assert squad.terrain.reachable((1150, 1050))
    assert [expected] == [o['type'] for o in orders if o['kind'] == 'build']


@pytest.mark.parametrize('credits,expected', [(4000, ['c_interceptor']), (500, [])])
def test_air_factory_answers_visible_air_threat_instead_of_building_ground_only_gunships(credits, expected):
    state = dict(width=2200, height=2200, tick=15000,
                 resources=[[1070, 1790], [1590, 1050], [470, 1070]],
                 terrain=dict(rows=110, cols=110, cells='3' * 12100))
    roster = {
        'airFactory': {'factory': True},
        'c_interceptor': {'movement': 'AIR', 'speed': 2.4, 'can_attack': True,
                          'targets': {'air': True}, 'max_hp': 250, 'credits': 600,
                          'weapons': [{'can_attack': True, 'damage': 25, 'range': 170}]},
        'heavyInterceptor': {'movement': 'AIR', 'speed': 2.5, 'airborne': True,
                             'can_attack': True, 'targets': {'air': True},
                             'max_hp': 150, 'max_shield': 450,
                             'weapons': [{'can_attack': True, 'damage': 12, 'range': 170}]},
        'lightGunship': {'movement': 'AIR', 'speed': 1.1, 'can_attack': True,
                         'targets': {'ground': True}, 'max_hp': 50, 'credits': 250,
                         'weapons': [{'can_attack': True, 'damage': 10, 'range': 120}]},
        'gunShip': {'movement': 'AIR', 'speed': 1.5, 'can_attack': True,
                    'targets': {'ground': True}, 'max_hp': 100, 'credits': 400,
                    'weapons': [{'can_attack': True, 'damage': 20, 'range': 170}]},
    }
    units = [unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False),
             unit(2, 'landFactory', x=1090, y=1670, building=True, combat=False),
             unit(3, 'airFactory', x=1170, y=1670, building=True, combat=False,
                  options={'c_interceptor': 600, 'lightGunship': 250, 'gunShip': 400}),
             unit(4, 'lightGunship', airborne=True, targets={'ground': True, 'air': False}),
             unit(5, 'heavyInterceptor', x=1170, y=1300, side='enemy', airborne=True,
                  targets={'air': True})]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster=roster, fronts=fronts)
        orders = squad.orders(state, dict(team=0, credits=credits, units=units), None)
    assert expected == [o['type'] for o in orders if o.get('unit') == 3 and o['kind'] == 'produce']


def test_destroyed_land_factory_is_rebuilt_before_reclaiming_another_mine():
    state = dict(width=2200, height=2200, tick=32400,
                 resources=[[1010, 270], [1590, 1050], [470, 1070], [1070, 1790]],
                 terrain=dict(rows=110, cols=110, cells='3' * 12100))
    units = [unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False),
             unit(2, 'extractorT2', x=1070, y=1790, building=True, combat=False),
             unit(3, 'airFactory', x=1170, y=1670, building=True, combat=False),
             unit(4, 'builder', x=990, y=1620, combat=False,
                  options={'landFactory': 700, 'extractorT1': 700})]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={'airFactory': {'factory': True}}, fronts=fronts)
        orders = squad.orders(state, dict(team=0, credits=1500, units=units), None)
    assert ['landFactory'] == [o['type'] for o in orders if o.get('unit') == 4 and o['kind'] == 'build']


def test_unclaimed_midfield_mine_precedes_visible_enemy_buildings():
    resources = [[1010, 270], [1590, 1050], [470, 1070], [1070, 1790]]
    state = dict(width=2200, height=2200, tick=720, resources=resources,
                 terrain=dict(rows=110, cols=110, cells='3' * 12100))
    hq = unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False)
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.deploy(state, [hq])
        squad.targets[(1800, 300)] = ('commandCenter', 720)
        squad.attack = True
        squad.aggression = .82
        squad.recall = 0
        squad.nearby_now = []
        squad.rally = squad.center_mine
        army = [unit(i, 'tank', x=990 + i, y=1670, combat=True) for i in range(2, 8)]
        distant = unit(20, 'commandCenter', x=1800, y=300, side='enemy', building=True, combat=False)
        for tick in (7200, 7560):
            orders = list(squad.maneuver(0, army, [distant], 6, tick))
            assert {squad.center_mine} == {(o['x'], o['y']) for o in orders}
            army[0].update(x=1590, y=1050)
        assert 0 == squad.index


def test_forward_defense_covers_midfield_before_side_mine():
    resources = [[1010, 270], [1590, 1050], [470, 1070], [1070, 1790]]
    state = dict(width=2200, height=2200, tick=9000, resources=resources,
                 terrain=dict(rows=110, cols=110, cells='3' * 12100))
    builder = unit(2, 'builder', x=1590, y=1050, combat=False,
                   options={'c_turret_t1': 500})
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={'c_turret_t1': dict(range=155)}, fronts=fronts)
        squad.deploy(state, [unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False)])
        action, site = squad.mine_defense(state, builder, [(470, 1070), squad.center_mine], {}, set())
    assert 'c_turret_t1' == action
    assert np.hypot(site[0] - squad.center_mine[0], site[1] - squad.center_mine[1]) <= 155


def test_midfield_adds_second_ground_turret_after_air_cover():
    resources = [[1010, 270], [1590, 1050], [470, 1070], [1070, 1790]]
    state = dict(width=2200, height=2200, tick=9000, resources=resources,
                 terrain=dict(rows=110, cols=110, cells='3' * 12100))
    builder = unit(2, 'builder', x=1590, y=1050, combat=False,
                   options={'c_turret_t1': 500})
    occupied = {(1560, 960): 'c_turret_t1', (1500, 1080): 'c_antiAirTurret'}
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={'c_turret_t1': dict(range=155)}, fronts=fronts)
        squad.deploy(state, [unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False)])
        action, site = squad.mine_defense(state, builder, [(470, 1070), squad.center_mine], occupied, set())
    assert 'c_turret_t1' == action
    assert np.hypot(site[0] - squad.center_mine[0], site[1] - squad.center_mine[1]) <= 155


def test_bridgehead_combines_a_gun_and_artillery_under_one_repair_bay():
    state = dict(width=2400, height=2400, tick=10440, resources=[[1230, 1210]],
                 terrain=dict(rows=120, cols=120, cells='3' * 14400))
    upgrade = {'c_turret_t2_gun': 1000, 'c_turret_t1_artillery': 1600}
    units = [unit(1, 'commandCenter', x=2130, y=2170, building=True, combat=False),
             unit(2, 'extractorT1', x=1230, y=1210, building=True, combat=False),
             unit(3, 'c_turret_t1', x=1150, y=1210, building=True, combat=False, options=upgrade),
             unit(4, 'c_turret_t1', x=1150, y=1090, building=True, combat=False, options=upgrade),
             unit(5, 'c_antiAirTurret', x=1330, y=1210, building=True, combat=False),
             unit(6, 'builder', x=1200, y=1200, combat=False, options={'repairbay': 1500}),
             unit(7, 'landFactory', x=2030, y=2170, combat=False, building=True)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        player = dict(team=0, credits=4500, units=units)
        orders = {o['unit']: o for o in squad.orders(state, player, None)}
        assert 'c_turret_t2_gun' == orders[3]['type']
        assert 'c_turret_t1_artillery' == orders[4]['type']
        assert 'repairbay' == orders[6]['type']
        assert np.hypot(orders[6]['x'] - 1230, orders[6]['y'] - 1210) < 230
        units.append(unit(8, 'repairbay', x=orders[6]['x'], y=orders[6]['y'], building=True, combat=False))
        assert not any(o['unit'] == 6 for o in squad.orders(state, player, None))


def test_attack_keeps_a_ground_guard_at_the_captured_midfield():
    resources = [[1010, 270], [1590, 1050], [470, 1070], [1070, 1790]]
    state = dict(width=2200, height=2200, resources=resources,
                 terrain=dict(rows=110, cols=110, cells='3' * 12100))
    hq = unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False)
    center = unit(2, 'extractorT1', x=1590, y=1050, building=True, combat=False)
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.deploy(state, [hq])
        squad.attack = True
        squad.index = 1
        squad.aggression = .82
        squad.recall = 0
        squad.nearby_now = []
        army = [unit(i, 'tank', x=990 + i, y=1670) for i in range(3, 12)]
        orders = list(squad.maneuver(0, [center, *army], [], 6, 7200))
    assert 2 == sum((o['x'], o['y']) == squad.center_mine for o in orders)
    assert any((o['x'], o['y']) != squad.center_mine for o in orders)


def test_paused_attack_keeps_a_guard_at_the_captured_midfield_under_pressure():
    resources = [[1010, 270], [1590, 1050], [470, 1070], [1070, 1790]]
    state = dict(width=2200, height=2200, resources=resources,
                 terrain=dict(rows=110, cols=110, cells='3' * 12100))
    hq = unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False)
    center = unit(2, 'extractorT1', x=1590, y=1050, building=True, combat=False)
    navy = unit(20, 'battleShip', x=1600, y=1100, side='enemy')
    side_threat = unit(21, 'c_tank', x=667, y=953, side='enemy')
    army = [unit(3, 'c_tank', x=1580, y=1050), unit(4, 'c_tank', x=1590, y=1060)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.deploy(state, [hq])
        squad.rally = squad.center_mine
        squad.attack = False
        squad.aggression = .82
        squad.recall = 0
        squad.nearby_now = [navy, side_threat]
        orders = list(squad.maneuver(0, [center, *army], [navy, side_threat], 6, 7200))
    assert 1 == sum((o['x'], o['y']) == squad.center_mine for o in orders)


@pytest.mark.parametrize('attacking', [False, True])
def test_crossing_keeps_ground_garrison_at_the_captured_mine(attacking):
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={'c_tank': {'movement': 'LAND'}}, fronts=fronts)
        squad.home = (100, 100)
        squad.bounds = (1200, 1200)
        squad.terrain = SimpleNamespace(reachable=lambda q: q[0] < 500, fields=[])
        squad.route = [(1000, 1000)]
        squad.center_mine = (300, 300)
        squad.stage = (200, 200)
        squad.rally = squad.center_mine
        squad.attack = attacking
        squad.push_deadline = 10000
        squad.aggression = 1
        squad.recall = 0
        squad.nearby_now = []
        mine = unit(1, 'extractorT1', x=300, y=300, building=True, combat=False)
        tank = unit(2, 'c_tank', x=200, y=200)
        wing = [unit(i, 'gunShip', x=300, y=300, airborne=True) for i in (3, 4)] if attacking else []
        orders = list(squad.maneuver(0, [mine, tank, *wing], [], 6, 7200))
    assert attacking == squad.attack
    assert [squad.rally] == [(o['x'], o['y']) for o in orders if o['unit'] == 2]
    assert all((o['x'], o['y']) == (1000, 1000) for o in orders if o['unit'] != 2)


def test_inaccessible_shipyard_does_not_pin_a_ready_ground_column_at_home():
    state = dict(width=3200, height=2000, resources=[[1310, 1000]],
                 terrain=dict(rows=100, cols=160, cells=('3' * 130 + '4' * 30) * 100))
    hq = unit(1, 'commandCenter', x=900, y=1600, building=True, combat=False)
    mine = unit(2, 'extractorT1', x=1310, y=1000, building=True, combat=False)
    army = [unit(i, 'mechGun', x=1300 + i, y=1010) for i in range(3, 11)]
    army.append(unit(11, 'gunShip', x=1300, y=1010, airborne=True))
    yard = unit(90, 'seaFactory', x=2900, y=350, side='enemy', building=True, combat=False)
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={'mechGun': {'movement': 'LAND'}}, fronts=fronts)
        squad.deploy(state, [hq])
        squad.rally = squad.center_mine
        squad.index = 1
        squad.aggression, squad.recall, squad.nearby_now = 1, 0, []
        squad.observe_targets([mine, *army], [yard], 43200)
        orders = list(squad.maneuver(0, [mine, *army], [yard], 6, 43200))
        assert squad.attack
        assert (2300, 400) in {(o['x'], o['y']) for o in orders}
        assert all(o['x'] < 2600 for o in orders if o['unit'] != 11)
        assert [(2900, 350)] == [(o['x'], o['y']) for o in orders if o['unit'] == 11]
        assert (2900, 350) in squad.targets


@pytest.mark.parametrize(('distance_from_mine', 'expected'), [(300, ['c_tank']), (400, [])])
def test_frontline_mine_threat_releases_upgrade_reserve_only_in_range(distance_from_mine, expected):
    resources = [[1010, 270], [1590, 1050], [470, 1070], [1070, 1790]]
    state = dict(width=2400, height=2400, tick=9000, resources=resources,
                 terrain=dict(rows=120, cols=120, cells='3' * 14400))
    hq = unit(1, 'commandCenter', x=990, y=1670, building=True, combat=False)
    mine = unit(2, 'extractorT2', x=1590, y=1050, building=True, combat=False)
    home_mine = unit(3, 'extractorT2', x=1070, y=1790, building=True, combat=False)
    factory = unit(4, 'landFactory', x=730, y=1670, building=True, combat=False,
                   options={'c_tank': 350})
    dx, dy = 600 / np.hypot(600, 620), -620 / np.hypot(600, 620)
    threat = unit(5, 'battleShip', x=1590 + distance_from_mine * dx,
                  y=1050 + distance_from_mine * dy, side='enemy')
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.strategy = lambda *args: (6, 3, 1.5, 2, 3, 1, .4, 1, 1, 1, 1, 4, 10, 1)
        orders = squad.orders(state, dict(team=0, credits=1600,
                                          units=[hq, mine, home_mine, factory, threat]), None)
    assert expected == [o['type'] for o in orders if o['unit'] == factory['id']]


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


@pytest.mark.parametrize('credits,expected', [(4025, []), (4700, ['extractorT3'])])
def test_visible_upgrade_quote_still_needs_to_cover_a_builder_in_transit(credits, expected):
    state = dict(width=2400, height=2400, tick=10980, resources=[[2010, 1770]])
    units = [unit(1, 'commandCenter', building=True, combat=False),
             unit(2, 'extractorT2', x=310, building=True, combat=False, options={'extractorT3': 4000}),
             unit(3, 'builder', x=850, combat=False, busy=True),
             unit(4, 'c_antiAirTurret', x=1150, building=True, combat=False, options={'c_antiAirTurretT2': 1200})]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.pending[3] = 'extractorT1', (2010, 1770), 700
        orders = squad.orders(state, dict(team=0, credits=credits, units=units), None)
    assert expected == [o['type'] for o in orders]


def test_captured_midfield_launches_a_formed_patrol_before_the_deadline():
    state = dict(width=2200, height=2200, resources=[[1110, 1110]],
                 terrain=dict(rows=110, cols=110, cells='3' * 12100))
    hq = unit(1, 'commandCenter', x=250, y=1800, building=True, combat=False)
    mine = unit(2, 'extractorT1', x=1110, y=1110, building=True, combat=False)
    army = [unit(i, 'mechGun', x=1100+i, y=1100) for i in range(3, 7)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.deploy(state, [hq])
        squad.rally = squad.center_mine
        squad.aggression, squad.recall, squad.nearby_now = 1, 0, []
        list(squad.maneuver(0, [mine, *army[:3]], [], 9, 9000))
        assert squad.first_push is None
        orders = list(squad.maneuver(0, [mine, *army], [], 9, 9360))
        assert 9360 == squad.first_push
        assert 3 == sum((o['x'], o['y']) != squad.center_mine for o in orders)


@pytest.mark.parametrize('tower,progress,depart', [
    ('c_turret_t2_gun', 1, True), ('c_turret_t1', .9, False), ('c_antiAirTurret', 1, False),
])
def test_patrol_leaves_a_working_ground_turret_to_hold_the_bridge(tower, progress, depart):
    state = dict(width=2400, height=2400, tick=9720, resources=[[1270, 1290]],
                 terrain=dict(rows=120, cols=120, cells='3' * 14400))
    units = [unit(1, 'commandCenter', x=550, y=2110, building=True, combat=False),
             unit(2, 'extractorT1', x=1270, y=1290, building=True, combat=False),
             unit(3, tower, x=1270, y=1210, building=True, combat=False, progress=progress)]
    units.extend(unit(i, 'mechGun', x=1250 + i, y=1290) for i in range(4, 7))
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        orders = squad.orders(state, dict(team=0, credits=0, units=units), None)
        assert depart == squad.attack
        assert 3 == len(orders)
        assert all(depart == ((o['x'], o['y']) != squad.center_mine) for o in orders)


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


@pytest.mark.parametrize('target', [(-4.8059196, -0.0055089407), (1999.999999, 2001)])
def test_recalled_units_stay_inside_the_map_when_enemy_is_pushed_out(target):
    # 实机可见单位有时越过地图边缘，宿主却会因一条越界回防命令拒收整批。
    x, y = target
    sx, sy = (100, 100) if x < 0 else (1900, 1900)
    hq = unit(1, 'commandCenter', x=sx, y=sy, building=True, combat=False)
    threat = unit(2, 'c_laserTank', side='enemy', x=x, y=y)
    troops = [unit(i, 'c_tank', x=sx, y=sy) for i in range(10, 18)]
    with Fronts() as fronts:
        squad = Squadron(np.zeros(SIZE), roster={}, fronts=fronts)
        squad.deploy(dict(width=2000, height=2000, resources=[]), [hq])
        squad.aggression, squad.recall, squad.nearby_now = 1, .5, [threat]
        orders = list(squad.maneuver(0, troops, [threat], 6, 107640))
    assert {u['id'] for u in troops} == {o['unit'] for o in orders}
    assert all(0 <= np.float32(o[k]) < 2000 for o in orders for k in ('x', 'y'))
    assert 1 == len({(o['x'], o['y']) for o in orders})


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


@pytest.mark.parametrize('tactics,parameters', [('flex', SIZE), ('port', 299), ('main', 299), ('main', None)])
def test_allies_split_mines_and_release_only_abandoned_work(tactics, parameters):
    from commander import teacher

    step = 180 if parameters else 300
    center = (1100, 1100)
    side = (900, 1100)
    players = []
    for team in (0, 2, 4):
        units = [unit(team + 10, 'commandCenter', x=1050, y=1900, building=True, combat=False),
                 unit(team + 20, 'extractorT1', x=1000, y=1850, building=True, combat=False),
                 unit(team + 30, 'builder', x=1050, y=1900, combat=False, options={'extractorT1': 700})]
        players.append(dict(team=team, credits=2000, units=units))

    class Game:
        tick = 720

        async def call(self, method, **params):
            if method == 'maps':
                return [{'id': 'SKIRMISH:Crossing'}]
            if method == 'start':
                return
            if method == 'catalog':
                return {'units': [], 'total': 0}
            orders = params['orders']
            jobs = [(o['team'], o['x'], o['y']) for o in orders]
            if not params['ticks']:
                assert not jobs
            elif self.tick == 720:
                assert [(0, *center), (2, *side)] == jobs
                players[0]['units'][-1]['busy'] = True
                players[1]['units'].pop()
            elif self.tick == 720 + step:
                # 第一队仍在途，第二队的工程车阵亡，第三队接手侧矿。
                assert [(4, *side)] == jobs
                players[0]['units'].pop()
                players[0]['units'].append(unit(80, 'extractorT1', x=1100, y=1100, building=True, combat=False))
                players[1]['units'].append(unit(81, 'builder', combat=False, options={'extractorT1': 700}))
            elif self.tick == 720 + 2 * step:
                # 第三队已空闲，侧矿可重新派工。中矿已动工，只有第一队观测到了它。
                assert [(2, *side)] == jobs
                players[1]['units'][-1]['busy'] = True
                players[0]['units'].pop()
            elif self.tick == 720 + 3 * step:
                assert [(4, *center)] == jobs
            self.tick += params['ticks']
            return dict(tick=self.tick, outcome='playing', accepted=len(orders), players=players,
                        opponents={1: 3, 3: 3, 5: 3}, width=2200, height=2200, resources=[center, side],
                        terrain=dict(rows=110, cols=110, cells='3' * 12100))

    args = SimpleNamespace(live=False, collect=None, ticks=4 * step, difficulty=3, verbose=False,
                           weights=Path('candidate.npy' if parameters else 'policy.npz'), tactics=tactics)
    policy = np.zeros(parameters) if parameters else teacher
    report = asyncio.run(play(Game(), '3v3', 'Crossing', args, policy))
    assert {0: 1, 2: 2, 4: 2} == report['issued']
