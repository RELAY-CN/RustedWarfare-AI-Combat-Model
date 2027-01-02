import struct

import pytest

from fronts import MAX_RETRIES, RETRY_TICKS, Fronts


def unit(uid, **kw):
    base = dict(
        id=uid,
        type="tank",
        x=100,
        y=100,
        hp=100,
        max_hp=100,
        shield=0,
        max_shield=0,
        speed=5,
        range=120,
        can_attack=True,
        targets={"ground": True, "air": False},
    )
    base.update(kw)
    return base


def test_context_close_and_empty_army():
    with Fronts(workers=2) as fronts:
        assert [] == fronts.orders(0, [], [], (0, 0), (500, 500), 0, 1000, 1000)
    with pytest.raises(RuntimeError):
        fronts.orders(0, [unit(1)], [], (0, 0), (500, 500), 0, 1000, 1000)


def test_split_raids_with_two_fast_units_and_hits_economy_building():
    army = [
        unit(1, speed=5),
        unit(2, speed=5),
        unit(3, speed=5),
        unit(4, speed=5),
        unit(5, speed=20),
        unit(6, speed=30),
    ]
    enemy = [
        {"id": 90, "type": "tank", "x": 400, "y": 100, "hp": 200, "can_attack": True, "range": 80},
        {"id": 91, "type": "extractorT1", "x": 800, "y": 800, "hp": 300, "building": True},
    ]
    with Fronts(workers=2) as fronts:
        orders = fronts.orders(0, army, enemy, (100, 100), (500, 500), 0, 1000, 1000)
    by_unit = {order["unit"]: order for order in orders}
    assert 6 == len(orders)
    assert 6 == len(by_unit)
    assert (800.0, 800.0) == (by_unit[5]["x"], by_unit[5]["y"])
    assert (800.0, 800.0) == (by_unit[6]["x"], by_unit[6]["y"])
    for uid in (1, 2, 3, 4):
        assert (400.0, 100.0) == (by_unit[uid]["x"], by_unit[uid]["y"])


def test_raid_prefers_soft_target_and_falls_back_to_raid_aim():
    army = [unit(i, speed=5 + i) for i in range(1, 7)]
    enemy = [
        {"id": 90, "type": "tank", "x": 200, "y": 200, "hp": 200, "can_attack": True},
        {"id": 91, "type": "builder", "x": 700, "y": 700, "hp": 50, "can_attack": False},
    ]
    with Fronts(workers=2) as fronts:
        orders = fronts.orders(0, army, enemy, (100, 100), (500, 500), 0, 1000, 1000)
    by_unit = {order["unit"]: order for order in orders}
    assert (700.0, 700.0) == (by_unit[6]["x"], by_unit[6]["y"])
    assert (700.0, 700.0) == (by_unit[5]["x"], by_unit[5]["y"])
    with Fronts(workers=2) as fronts:
        orders = fronts.orders(
            0, army, [], (100, 100), (500, 500), 0, 1000, 1000, raid_aim=(900, 50)
        )
    by_unit = {order["unit"]: order for order in orders}
    assert (900.0, 50.0) == (by_unit[6]["x"], by_unit[6]["y"])
    assert (900.0, 50.0) == (by_unit[5]["x"], by_unit[5]["y"])
    for uid in (1, 2, 3, 4):
        assert (500.0, 500.0) == (by_unit[uid]["x"], by_unit[uid]["y"])


def test_can_target_filters_air_and_main_focuses_nearest():
    ground_only = unit(1, x=100, y=100)
    enemy = [
        {"id": 90, "type": "helicopter", "x": 150, "y": 100, "hp": 80, "airborne": True},
        {"id": 91, "type": "tank", "x": 600, "y": 100, "hp": 200, "can_attack": True},
    ]
    with Fronts(workers=2) as fronts:
        orders = fronts.orders(0, [ground_only], enemy, (100, 100), (500, 500), 0, 1000, 1000)
    assert (600.0, 100.0) == (orders[0]["x"], orders[0]["y"])
    army = [unit(i, x=100 + i * 10, y=100) for i in range(1, 5)]
    enemy = [
        {"id": 90, "type": "tank", "x": 350, "y": 100, "hp": 200, "can_attack": True},
        {"id": 91, "type": "tank", "x": 900, "y": 900, "hp": 200, "can_attack": True},
    ]
    with Fronts(workers=2) as fronts:
        orders = fronts.orders(0, army, enemy, (100, 100), (500, 500), 0, 1000, 1000)
    assert {(350.0, 100.0)} == {(order["x"], order["y"]) for order in orders}


def test_range_kites_close_outranged_enemy_and_attacks_at_distance():
    enemy = [{"id": 90, "type": "tank", "x": 150, "y": 100, "hp": 200, "can_attack": True, "range": 50}]
    with Fronts(workers=2) as fronts:
        orders = fronts.orders(0, [unit(1, range=300)], enemy, (100, 100), (500, 500), 0, 1000, 1000)
    assert "move" == orders[0]["kind"]
    assert orders[0]["x"] < 100
    far = [{"id": 91, "type": "tank", "x": 500, "y": 100, "hp": 200, "can_attack": True, "range": 50}]
    with Fronts(workers=2) as fronts:
        orders = fronts.orders(0, [unit(1, range=300)], far, (100, 100), (500, 500), 0, 1000, 1000)
    assert "attack" == orders[0]["kind"]
    assert (500.0, 100.0) == (orders[0]["x"], orders[0]["y"])


def test_interceptor_covers_strike_wing_until_air_contact():
    escort = unit(232, airborne=True, speed=2.4, targets={'air': True}, range=170)
    wing = [unit(i, airborne=True, speed=1.1, x=100 if i < 2 else 10) for i in range(5)]
    with Fronts() as fronts:
        def order(enemy):
            orders = fronts.orders(0, [escort, *wing], enemy, (0, 0), (900, 100), 0, 1000, 1000,
                                   raid_aim=(800, 400))
            return next(o for o in orders if o['unit'] == 232)
        first = order([])
        assert (270, 100) == (first['x'], first['y'])
        assert 550 == order([unit(90, airborne=True, x=550)])['x']


def test_small_range_advantage_moves_beyond_enemy_reach():
    with Fronts() as fronts:
        order, = fronts.orders(0, [unit(1, x=350, range=170)], [unit(2, x=500, range=165)],
                               (0, 0), (900, 100), 0, 1000, 1000)
    assert 'move' == order['kind']
    assert 165 < 500 - order['x'] < 170


def test_low_shield_retreats_recovers_and_dead_state_is_removed():
    enemy = [{"id": 90, "type": "tank", "x": 800, "y": 100, "hp": 200, "can_attack": True}]
    with Fronts(workers=2) as fronts:
        low = unit(1, x=500, y=500, max_shield=100, shield=20)
        first = fronts.orders(0, [low], enemy, (50, 50), (900, 900), 0, 1000, 1000)
        assert "move" == first[0]["kind"]
        assert (50.0, 50.0) == (first[0]["x"], first[0]["y"])
        healed = dict(low, shield=80)
        second = fronts.orders(0, [healed], enemy, (50, 50), (900, 900), 300, 1000, 1000)
        assert "attack" == second[0]["kind"]
        # 另一队伍的同 id 单位互不影响。
        other = fronts.orders(1, [unit(1, x=500, y=500, max_shield=100, shield=80)], enemy,
                              (50, 50), (900, 900), 300, 1000, 1000)
        assert "attack" == other[0]["kind"]
        # 单位阵亡后清理状态；重新出现且护盾中等时不应沿用旧撤退标记。
        assert [] == fronts.orders(0, [], enemy, (50, 50), (900, 900), 600, 1000, 1000)
        reborn = unit(1, x=500, y=500, max_shield=100, shield=50)
        third = fronts.orders(0, [reborn], enemy, (50, 50), (900, 900), 900, 1000, 1000)
        assert "attack" == third[0]["kind"]


def test_damaged_units_return_only_while_recovery_is_possible():
    army = [unit(1, hp=24), unit(2, hp=25, hp_regen=.1)]
    with Fronts() as fronts:
        def commands(tick, repair=None):
            units = [dict(u, repair_site=repair) for u in army]
            orders = fronts.orders(0, units, [], (50, 50), (900, 900), tick, 1000, 1000)
            return [(o['kind'], o['x'], o['y']) for o in sorted(orders, key=lambda o: o['unit'])]

        assert [('attack', 900, 900), ('move', 50, 50)] == commands(0)
        assert [('move', 120, 150)] * 2 == commands(360, (120, 150))
        army[0]['hp'] = 45
        army[1]['hp'] = 70
        assert [('move', 120, 150), ('attack', 900, 900)] == commands(720, (120, 150))
        assert [('attack', 900, 900)] * 2 == commands(1080)


def test_coordinates_stay_inside_map_and_orders_are_not_duplicated():
    army = [unit(i, x=100, y=100, speed=5 + i) for i in range(1, 7)]
    enemy = [{"id": 90, "type": "extractorT1", "x": 2000, "y": 2000, "hp": 300, "building": True}]
    with Fronts(workers=2) as fronts:
        orders = fronts.orders(0, army, enemy, (-50, 5000), (5000, -20), 0, 1000, 800)
        assert 6 == len(orders)
        assert len({order["unit"] for order in orders}) == len(orders)
        for order in orders:
            assert 0 <= order["x"] < 1000
            assert 0 <= order["y"] < 800
            # Java 单精度转换后仍须严格小于地图边界。
            assert struct.unpack("<f", struct.pack("<f", order["x"]))[0] < 1000
            assert struct.unpack("<f", struct.pack("<f", order["y"]))[0] < 800
        # 同一快照重复调用不再派单，目标变化后恢复派单。
        assert [] == fronts.orders(0, army, enemy, (-50, 5000), (5000, -20), 0, 1000, 800)
        moved = [dict(enemy[0], x=500, y=400)]
        changed = fronts.orders(0, army, moved, (-50, 5000), (5000, -20), 300, 1000, 800)
        assert 6 == len(changed)
    with Fronts(workers=2) as fronts:
        orders = fronts.orders(
            0, [unit(1), unit(1)], [], (0, 0), (5000, -20), 0, 1000, 800, raid_aim=(1000, 800)
        )
        assert 1 == len(orders)
        assert 0 <= orders[0]["x"] < 1000
        assert 0 <= orders[0]["y"] < 800
        assert struct.unpack("<f", struct.pack("<f", orders[0]["x"]))[0] < 1000
        assert struct.unpack("<f", struct.pack("<f", orders[0]["y"]))[0] < 800


def test_same_order_retries_with_bound():
    enemy = [{"id": 90, "type": "tank", "x": 500, "y": 100, "hp": 200, "can_attack": True}]
    with Fronts(workers=2) as fronts:
        army = [unit(1)]
        args = (0, army, enemy, (100, 100), (500, 500), 0, 1000, 1000)
        assert 1 == len(fronts.orders(*args))
        assert [] == fronts.orders(*args)
        tick = 0
        for _ in range(MAX_RETRIES):
            tick += RETRY_TICKS
            assert 1 == len(fronts.orders(*args[:5], tick, 1000, 1000))
            assert [] == fronts.orders(*args[:5], tick, 1000, 1000)
        tick += RETRY_TICKS
        assert [] == fronts.orders(*args[:5], tick, 1000, 1000)
        assert 1 == len(fronts.orders(*args[:5], tick + 1800, 1000, 1000))


def test_raid_skips_targets_unit_cannot_attack():
    army = [unit(i, speed=5) for i in range(1, 5)] + [
        unit(5, speed=20, targets={"ground": True, "air": False}),
        unit(6, speed=30, targets={"ground": True, "air": False}),
    ]
    enemy = [
        {"id": 90, "type": "builder", "x": 700, "y": 700, "hp": 50, "can_attack": False, "airborne": True},
        {"id": 91, "type": "tank", "x": 400, "y": 100, "hp": 200, "can_attack": True},
    ]
    with Fronts(workers=2) as fronts:
        orders = fronts.orders(0, army, enemy, (100, 100), (500, 500), 0, 1000, 1000)
    by_unit = {order["unit"]: order for order in orders}
    assert (400.0, 100.0) == (by_unit[5]["x"], by_unit[5]["y"])
    assert (400.0, 100.0) == (by_unit[6]["x"], by_unit[6]["y"])


def test_no_kite_when_outranged_enemy_cannot_retaliate():
    enemy = [{"id": 90, "type": "builder", "x": 150, "y": 100, "hp": 50, "can_attack": False, "range": 50}]
    with Fronts(workers=2) as fronts:
        orders = fronts.orders(0, [unit(1, range=300)], enemy, (100, 100), (500, 500), 0, 1000, 1000)
    assert "attack" == orders[0]["kind"]
    assert (150.0, 100.0) == (orders[0]["x"], orders[0]["y"])


def test_aircraft_does_not_kite_ground_only_guns_or_send_immobile_raiders():
    enemy = [unit(90, x=150, range=50), unit(91, type='extractorT1', x=800)]
    army = [unit(i, airborne=True, range=300, speed=0) for i in range(6)]
    with Fronts() as fronts:
        orders = fronts.orders(0, army, enemy, (100, 100), (500, 500), 0, 1000, 1000)
    assert [('attack', 150)] * 6 == [(o['kind'], o['x']) for o in orders]
