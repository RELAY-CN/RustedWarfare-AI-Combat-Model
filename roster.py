"""按图鉴选择合法的移动战斗单位，支持自定义与模组单位。"""
from collections.abc import Mapping
from math import inf, isfinite

__all__ = ["load_roster", "can_target", "recruit"]

PAGE_SIZE = 100
# 原版 ao 枚举的移动类型名称：NONE、LAND、BUILDING、AIR、WATER、HOVER、OVER_CLIFF、OVER_CLIFF_WATER。
_STATIC_MOVEMENT = {"NONE", "BUILDING"}
_CROSS_WATER_MOVEMENT = {"AIR", "WATER", "HOVER", "OVER_CLIFF_WATER"}


async def load_roster(host):
    """分页读取完整图鉴，以单位类型为键返回原始数据行。"""
    roster = {}
    offset = 0
    while True:
        page = await host.call(
            "catalog", query="", against="", offset=offset, limit=PAGE_SIZE
        )
        rows = page["units"]
        for row in rows:
            roster[row["type"]] = row
        offset += len(rows)
        total = page.get("total")
        if not rows and total is not None and offset < total:
            raise ValueError("图鉴分页提前中断")
        if not rows or (total is not None and offset >= total):
            break
    return roster


def _number(value, default=0.0):
    if value is None or isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if isfinite(number) else default


def _flag(value):
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _movement(value):
    # 图鉴的 movement 直接取原版枚举名，统一成大写即可与枚举常量比较。
    return str(value or "").strip().upper()


def _target_kind(target):
    if not isinstance(target, Mapping):
        return "ground"
    # 与 y.k 一致：先按目标当前升空、潜水状态分类，其余都按地面目标处理。
    if _flag(target.get("airborne", _movement(target.get("movement")) == "AIR")):
        return "air"
    if _flag(target.get("underwater")):
        return "underwater"
    return "ground"


def _usable_weapons(row):
    weapons = row.get("weapons")
    if not isinstance(weapons, (list, tuple)):
        return []
    usable = []
    for weapon in weapons:
        if not isinstance(weapon, Mapping):
            continue
        if not _flag(weapon.get("can_attack")):
            continue
        if _weapon_damage(weapon) <= 0:
            continue
        usable.append(weapon)
    return usable


def _weapon_damage(weapon):
    # 自定义武器 damage 已含弹药的直击与范围伤害；接口返回 0 时回退到弹药定义。
    damage = _number(weapon.get("damage"), 0.0)
    if damage <= 0:
        projectile = weapon.get("projectile")
        projectile = projectile if isinstance(projectile, Mapping) else {}
        damage = _number(projectile.get("direct_damage"), 0.0) + _number(
            projectile.get("area_damage"), 0.0
        )
    return max(0.0, damage)


def _weapon_range(weapon, row):
    value = _number(weapon.get("range"), None)
    if value is None:
        value = _number(row.get("range"), 0.0)
    return max(0.0, value)


def _row_range(row):
    value = _number(row.get("range"), None)
    if value is not None:
        return max(0.0, value)
    weapons = _usable_weapons(row)
    return max((_weapon_range(weapon, row) for weapon in weapons), default=0.0)


def can_target(unit, target):
    """按图鉴的可攻击类别与水面约束判断单位能否锁定目标。"""
    if not isinstance(unit, Mapping) or target is None:
        return False
    weapons = unit.get("weapons")
    weapons_present = isinstance(weapons, (list, tuple)) and bool(weapons)
    explicit_attack = unit.get("can_attack")
    if explicit_attack is not None and not _flag(explicit_attack):
        return False
    if explicit_attack is None and not weapons_present and not {"targets", "matchup"} & unit.keys():
        return False

    kind = _target_kind(target)
    allowed = None
    targets = unit.get("targets")
    if isinstance(targets, Mapping):
        allowed = _flag(targets.get(kind, False))
    elif isinstance(targets, (list, tuple, set, frozenset)):
        allowed = kind in {str(item).lower() for item in targets}

    matchup = unit.get("matchup")
    if isinstance(matchup, Mapping) and "can_target" in matchup:
        against = matchup.get("against")
        target_type = target if isinstance(target, str) else target.get("type")
        # 指定了预览目标时，只采用与该目标类型匹配的结果。
        if against is None or (target_type is not None and str(against) == str(target_type)):
            matched = _flag(matchup.get("can_target"))
            allowed = matched if allowed is None else (allowed and matched)

    if allowed is None:
        # 缺少类别表时以武器限制为准；只有 can_attack 标记的模组单位仍可锁定。
        if weapons_present:
            allowed = any(w.get("can_target", True) for w in _usable_weapons(unit))
        elif explicit_attack is not None:
            allowed = _flag(explicit_attack)
        else:
            allowed = False
    if not allowed:
        return False
    if kind == "ground" and _flag(unit.get("ground_requires_water")):
        return isinstance(target, Mapping) and _flag(target.get("touching_water"))
    return True


def _crosses_water(row):
    if _flag(row.get("airborne")) or _flag(row.get("underwater")):
        return True
    if _flag(row.get("amphibious")):
        return True
    return _movement(row.get("movement")) in _CROSS_WATER_MOVEMENT


def _mobile_combat(row):
    if any(_flag(row.get(key)) for key in ("building", "factory", "builder")):
        return False
    if row.get("replaced_by"):
        return False
    movement = _movement(row.get("movement"))
    if movement in _STATIC_MOVEMENT:
        return False
    speed = _number(row.get("speed"), None)
    if speed is not None:
        if speed <= 0:
            return False
    elif not movement:
        return False
    if not _flag(row.get("can_attack", bool(_usable_weapons(row)))):
        return False
    return bool(_usable_weapons(row))


def _price(value):
    if isinstance(value, Mapping):
        return _number(value.get("credits"), None)
    return _number(value, None)


def _row_price(row):
    price = _price(row.get("price"))
    if price is None:
        price = _price(row.get("credits"))
    return price


def _option_cost(value, row):
    if isinstance(value, Mapping):
        if "credits" in value:
            cost = _price(value.get("credits"))
            if cost is not None:
                return cost
        if "price" in value:
            cost = _price(value.get("price"))
            if cost is not None:
                return cost
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        return _number(value, None)
    elif isinstance(value, str):
        return _number(value, None)
    return _row_price(row)


def _weapon_rates(weapon, armour):
    damage = _weapon_damage(weapon)
    projectile = weapon.get("projectile")
    projectile = projectile if isinstance(projectile, Mapping) else {}
    penetration = _number(projectile.get("armour_ignore", weapon.get("armour_ignore")))
    hull_multiplier = _number(
        projectile.get("hull_multiplier", weapon.get("hull_multiplier")), 1.0
    )
    shield_multiplier = _number(
        projectile.get("shield_multiplier", weapon.get("shield_multiplier")), 1.0
    )
    reduction = max(0.0, _number(armour) - penetration)
    hull = max(0.0, damage * max(0.0, hull_multiplier) - reduction)
    shield = max(0.0, damage * max(0.0, shield_multiplier))
    delay = _number(weapon.get("delay_ticks"), 1.0)
    if delay <= 0:
        delay = 1.0
    return hull / delay, shield / delay


def _attack(attacker, target):
    """返回对目标机体、护盾的每 tick 伤害及最远射程。"""
    if not can_target(attacker, target):
        return 0.0, 0.0, _row_range(attacker)
    armour = target.get("armour") if isinstance(target, Mapping) else 0.0
    hull_dps = shield_dps = 0.0
    max_range = None
    for weapon in _usable_weapons(attacker):
        if weapon.get('can_target') is False and attacker.get('matchup', {}).get('against') == target.get('type'):
            continue
        hull, shield = _weapon_rates(weapon, armour)
        if target.get('building'):
            hull *= weapon.get('projectile', {}).get('building_multiplier', 1)
        hull_dps += hull
        shield_dps += shield
        distance = _weapon_range(weapon, attacker)
        max_range = distance if max_range is None else max(max_range, distance)
    if max_range is None:
        max_range = _row_range(attacker)
    return hull_dps, shield_dps, max_range


def _health(row):
    hull = _number(row.get("max_hp"), None)
    if hull is None:
        hull = _number(row.get("hp"), 0.0)
    shield = _number(row.get("max_shield"), None)
    if shield is None:
        shield = _number(row.get("shield"), 0.0)
    return max(0.0, hull), max(0.0, shield)


def _time_to_kill(hull_dps, shield_dps, target):
    hull, shield = _health(target)
    if hull <= 0 and shield <= 0:
        return 0.0
    total = 0.0
    if shield > 0:
        if shield_dps <= 0:
            return inf
        total += shield / shield_dps
    if hull > 0:
        if hull_dps <= 0:
            return inf
        total += hull / hull_dps
    return total


def _resolve_enemy(enemy, roster):
    if isinstance(enemy, Mapping):
        type_id = enemy.get("type")
        base = roster.get(type_id) if type_id is not None else None
        if isinstance(base, Mapping):
            resolved = dict(base)
            resolved.update(enemy)
            return resolved
        return dict(enemy)
    if isinstance(enemy, str):
        base = roster.get(enemy)
        return dict(base) if isinstance(base, Mapping) else {"type": enemy}
    return None


def _score_against(row, enemy):
    hull_dps, shield_dps, attack_range = _attack(row, enemy)
    # 只有目标类别而没有血量时，无法攻击也不能被算成瞬间击杀。
    if not hull_dps and not shield_dps:
        return 0.0
    own_kill_time = _time_to_kill(hull_dps, shield_dps, enemy)
    if own_kill_time == inf:
        return 0.0
    enemy_hull, enemy_shield, enemy_range = _attack(enemy, row)
    enemy_kill_time = _time_to_kill(enemy_hull, enemy_shield, row)
    if enemy_kill_time == inf:
        exchange = 6.0
    else:
        exchange = min(6.0, enemy_kill_time / max(own_kill_time, 1e-9))
    span = max(1.0, attack_range, enemy_range)
    edge = max(-1.0, min(1.0, (attack_range - enemy_range) / span))
    return exchange * (1.0 + 0.35 * edge)


def _option_items(options):
    if isinstance(options, Mapping):
        return list(options.items())
    if isinstance(options, str):
        return [(options, None)]
    if options is None:
        return []
    try:
        items = []
        for entry in options:
            if isinstance(entry, Mapping):
                name = entry.get("type", entry.get("id"))
                items.append((name, entry))
            else:
                items.append((entry, None))
        return items
    except TypeError:
        return []


def recruit(options, roster, enemies, credits, *, crossing=False):
    """从可生产选项中选出克制当前敌军且最划算的合法移动战斗单位。"""
    if not isinstance(roster, Mapping) or enemies is None:
        return None
    if isinstance(enemies, (str, Mapping)):
        enemies = [enemies]
    else:
        try:
            enemies = list(enemies)
        except TypeError:
            return None
    resolved = []
    for enemy in enemies:
        row = _resolve_enemy(enemy, roster)
        if row is not None:
            resolved.append(row)
    if not resolved:
        return None
    budget = _number(credits, 0.0)
    items = _option_items(options)
    if not items:
        return None

    best_name = None
    best_score = 0.0
    best_price = inf
    seen = set()
    for name, value in items:
        if not isinstance(name, str) or name in seen:
            continue
        seen.add(name)
        row = roster.get(name)
        if not isinstance(row, Mapping) or not _mobile_combat(row):
            continue
        if crossing and not _crosses_water(row):
            continue
        price = _option_cost(value, row)
        if price is None or price < 0 or price > budget + 1e-9:
            continue
        total = sum(_score_against(row, enemy) for enemy in resolved)
        if total <= 0:
            continue
        score = (total / len(resolved)) / max(1.0, price)
        if (
            best_name is None
            or score > best_score + 1e-12
            or (
                abs(score - best_score) <= 1e-12
                and (price < best_price or (price == best_price and name < best_name))
            )
        ):
            best_name, best_score, best_price = name, score, price
    return best_name
