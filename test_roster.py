"""图鉴分页、目标兼容性与选兵规则的单元测试。"""
import asyncio

import pytest

from roster import can_target, load_roster, recruit


def weapon(damage=10, delay=1, range=100, **extra):
    row = {
        "index": 0,
        "can_attack": True,
        "damage": damage,
        "delay_ticks": delay,
        "warmup_ticks": 0,
        "range": range,
        "min_range": 0,
    }
    row.update(extra)
    return row


def unit(type_id, **extra):
    row = {
        "type": type_id,
        "name": type_id,
        "building": False,
        "factory": False,
        "builder": False,
        "can_attack": True,
        "speed": 10,
        "movement": "LAND",
        "airborne": False,
        "underwater": False,
        "max_hp": 100,
        "max_shield": 0,
        "armour": 0,
        "range": 100,
        "targets": {"air": False, "ground": True, "underwater": False},
        "weapons": [weapon()],
        "price": {"credits": 100},
        "credits": 100,
    }
    row.update(extra)
    return row


def test_load_roster_paginates_and_keeps_mod_types():
    rows = [unit("tank"), unit("mod:mech"), unit("mod:strider")]

    class Host:
        def __init__(self):
            self.calls = []

        async def call(self, method, **kwargs):
            self.calls.append((method, kwargs))
            offset = kwargs["offset"]
            return {
                "total": len(rows),
                "offset": offset,
                "units": rows[offset:offset + 2],
            }

    host = Host()
    roster = asyncio.run(load_roster(host))
    assert rows == [roster["tank"], roster["mod:mech"], roster["mod:strider"]]
    assert [("catalog", {"query": "", "against": "", "offset": 0, "limit": 100}),
            ("catalog", {"query": "", "against": "", "offset": 2, "limit": 100})] == host.calls


def test_load_roster_stops_on_empty_page_without_total():
    class Host:
        def __init__(self):
            self.offsets = []

        async def call(self, method, **kwargs):
            self.offsets.append(kwargs["offset"])
            if kwargs["offset"] == 0:
                return {"units": [unit("mod:only")]}
            return {"units": []}

    host = Host()
    roster = asyncio.run(load_roster(host))
    assert ["mod:only"] == list(roster)
    assert [0, 1] == host.offsets


def test_can_target_checks_domains_and_water_contact():
    ground = unit("ground")
    air = unit("air", airborne=True, movement="AIR")
    sub = unit("sub", underwater=True, movement="WATER")
    anti_air = unit("mod:aa", targets={"air": True, "ground": False, "underwater": False})
    depth = unit("mod:depth", targets={"air": False, "ground": False, "underwater": True})
    water_gun = unit("mod:shore", ground_requires_water=True)
    unarmed = unit("unarmed", can_attack=False)

    assert can_target(ground, ground)
    assert not can_target(ground, air)
    assert not can_target(ground, sub)
    assert can_target(anti_air, air)
    assert not can_target(anti_air, ground)
    assert can_target(depth, sub)
    assert not can_target(depth, ground)
    assert not can_target(unarmed, ground)
    assert not can_target(unit("mod:no_lock", targets=None, weapons=[
        weapon(can_target=False),
    ]), ground)
    assert not can_target(water_gun, ground)
    assert can_target(water_gun, dict(ground, touching_water=True))
    assert can_target(unit("mod:airgun", targets={"air": True}, ground_requires_water=True), air)


def test_can_target_uses_matchup_only_for_matching_target():
    preview = unit("mod:fighter", targets={
        "air": True, "ground": True, "underwater": False,
    }, matchup={"against": "mod:bomber", "can_target": False})
    bomber = unit("mod:bomber", airborne=True, movement="AIR")
    ground = unit("ground")
    assert not can_target(preview, bomber)
    assert can_target(preview, ground)
    preview["matchup"]["can_target"] = True
    assert can_target(preview, bomber)


def test_recruit_filters_to_legal_mobile_combat_units():
    enemy = unit("enemy")
    roster = {
        "good": unit("good"),
        "building": unit("building", building=True, speed=0, price={"credits": 1}),
        "static": unit("static", speed=0, movement="NONE", price={"credits": 1}),
        "builder": unit("builder", builder=True, price={"credits": 1}),
        "old": unit("old", replaced_by="good", price={"credits": 1}),
        "passive": unit("passive", can_attack=False, price={"credits": 1}),
        "blunt": unit("blunt", weapons=[weapon(damage=0)], price={"credits": 1}),
        "disabled": unit("disabled", weapons=[weapon(can_attack=False)], price={"credits": 1}),
    }
    options = {name: row["credits"] for name, row in roster.items()}
    options["unknown"] = 1
    assert "good" == recruit(options, roster, [enemy], 1000)
    assert "good" == recruit(["old", "building", "good"], roster, [enemy], 1000)


def test_recruit_enforces_affordability_and_option_prices():
    roster = {"tank": unit("tank", price={"credits": 350}, credits=350)}
    enemy = unit("enemy")
    assert recruit(["tank"], roster, [enemy], 349) is None
    assert "tank" == recruit(["tank"], roster, [enemy], 350)
    assert recruit({"tank": 400}, roster, [enemy], 399) is None
    assert "tank" == recruit({"tank": 300}, roster, [enemy], 300)
    assert "tank" == recruit({"tank": {"credits": 200}}, roster, [enemy], 200)
    assert recruit({"tank": 200}, roster, [enemy], 100) is None


def test_recruit_counter_air_and_sub_with_mod_types():
    ground = unit("ground")
    air = unit("air", airborne=True, movement="AIR", targets={
        "air": False, "ground": True, "underwater": False,
    })
    sub = unit("sub", underwater=True, movement="WATER", targets={
        "air": False, "ground": True, "underwater": False,
    })
    roster = {
        "ground": ground,
        "air": air,
        "sub": sub,
        "mod:flak": unit("mod:flak", weapons=[weapon(damage=30)], targets={
            "air": True, "ground": False, "underwater": False,
        }),
        "mod:depth": unit("mod:depth", weapons=[weapon(damage=30)], targets={
            "air": False, "ground": False, "underwater": True,
        }),
        "mod:mech": unit("mod:mech", weapons=[weapon(damage=10)], targets={
            "air": True, "ground": True, "underwater": True,
        }),
    }
    options = ["ground", "air", "sub", "mod:flak", "mod:depth", "mod:mech"]
    assert "mod:flak" == recruit(options, roster, [air], 500)
    assert "mod:depth" == recruit(options, roster, [sub], 500)
    # 未给出完整数值的敌军状态用图鉴行补齐。
    assert "mod:flak" == recruit(options, roster, [{"type": "air"}], 500)


def test_recruit_weapon_health_shield_armour_and_price_tradeoffs():
    enemy = unit("enemy")
    roster = {
        "weak": unit("weak"),
        "strong": unit("strong", weapons=[weapon(damage=20)]),
        "armoured": unit("armoured", armour=5),
        "shielded": unit("shielded", max_shield=200),
        "tough": unit("tough", max_hp=200),
        "cheap": unit("cheap", price={"credits": 50}, credits=50),
        "dear": unit("dear", price={"credits": 200}, credits=200),
    }
    assert "strong" == recruit(["weak", "strong"], roster, [enemy], 500)
    assert "armoured" == recruit(["weak", "armoured"], roster, [enemy], 500)
    assert "shielded" == recruit(["weak", "shielded"], roster, [enemy], 500)
    assert "tough" == recruit(["weak", "tough"], roster, [enemy], 500)
    assert "cheap" == recruit(["dear", "cheap"], roster, [enemy], 500)


def test_recruit_prefers_longer_range_and_cost_efficiency():
    enemy = unit("enemy", range=100, weapons=[weapon(range=100)])
    roster = {
        "short": unit("short", range=100, weapons=[weapon(range=100)]),
        "long": unit("long", range=200, weapons=[weapon(range=200)]),
    }
    assert "long" == recruit(["short", "long"], roster, [enemy], 500)
    roster["short"]["price"] = {"credits": 10}
    roster["long"]["price"] = {"credits": 10}
    assert "long" == recruit(["short", "long"], roster, [enemy], 500)
    # 价格只在同等战力下改变性价比。
    roster["long"]["price"] = {"credits": 1000}
    assert "short" == recruit(["short", "long"], roster, [enemy], 2000)


def test_recruit_coverage_and_target_armour_blocks_damage():
    ground = unit("ground")
    air = unit("air", airborne=True, movement="AIR", targets={
        "air": False, "ground": True, "underwater": False,
    })
    heavy = unit("heavy", armour=20)
    roster = {
        "ground_only": unit("ground_only"),
        "versatile": unit("versatile", targets={
            "air": True, "ground": True, "underwater": False,
        }),
    }
    assert "versatile" == recruit(["ground_only", "versatile"], roster, [ground, air], 500)
    assert recruit(["ground_only"], roster, [heavy], 500) is None


def test_recruit_crossing_filters_land_units_and_supports_mod_movement():
    enemy = unit("enemy")
    roster = {
        "tank": unit("tank", price={"credits": 1}, weapons=[weapon(damage=1000, range=1000)]),
        "hover": unit("hover", movement="HOVER", price={"credits": 100},
                       weapons=[weapon(damage=1, range=50)]),
    }
    assert "tank" == recruit(["tank", "hover"], roster, [enemy], 500)
    assert "hover" == recruit(["tank", "hover"], roster, [enemy], 500, crossing=True)

    for movement, airborne, underwater in (
        ("AIR", True, False),
        ("HOVER", False, False),
        ("WATER", False, False),
        ("OVER_CLIFF_WATER", False, False),
        ("UNDERWATER", False, True),
    ):
        mod = unit("mod:cross", movement=movement, airborne=airborne, underwater=underwater,
                   price={"credits": 100}, weapons=[weapon(damage=1, range=50)])
        roster["mod:cross"] = mod
        assert "mod:cross" == recruit(["tank", "mod:cross"], roster, [enemy], 500, crossing=True)


def test_recruit_empty_or_impossible_returns_none():
    enemy = unit("enemy")
    air = unit("air", airborne=True, movement="AIR")
    roster = {
        "ground": unit("ground"),
        "air": air,
        "free": unit("free", price={"credits": 0}, credits=0),
    }
    assert recruit({}, roster, [enemy], 500) is None
    assert recruit(["ground"], roster, [], 500) is None
    assert recruit(["ground"], roster, [air], 500) is None
    assert recruit(["missing"], roster, [enemy], 500) is None
    assert recruit(["ground"], roster, [enemy], 0) is None
    assert "free" == recruit(["free"], roster, [enemy], 0)
