"""并行规划正面推进与小队袭击，输出 map-model-act 命令。"""
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from math import hypot
import struct

from roster import can_target

__all__ = ["Fronts", "movement_order"]

LOW_SHIELD = 0.3
RECOVER_SHIELD = 0.6
RAID_MIN_ARMY = 6
RAID_MIN_UNITS = 2
RAID_SHARE = 4
KITE_BACK = 0.85
RETRY_TICKS = 20
MAX_RETRIES = 3
REFRESH_TICKS = 1800
ECONOMY_TOKENS = ("extractor", "resource", "mine", "oil", "economy")


def _number(value, default=0.0):
    if value is None or isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number


def _flag(value):
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _point(obj):
    if isinstance(obj, Mapping):
        return _number(obj.get("x")), _number(obj.get("y"))
    x, y = obj
    return _number(x), _number(y)


def _distance(a, b):
    return hypot(a[0] - b[0], a[1] - b[1])


def _float32_below(limit):
    """返回在 Java float（IEEE 754 单精度）下仍严格小于 limit 的最大坐标上界。"""
    top = float(limit)
    if top <= 0:
        return 0.0
    packed = struct.pack("<f", top)
    rounded = struct.unpack("<f", packed)[0]
    if rounded >= top:
        bits = struct.unpack("<I", packed)[0]
        rounded = struct.unpack("<f", struct.pack("<I", bits - 1))[0]
    return rounded


def _clamp(value, limit):
    """把坐标收进 [0, limit)，上界严格小于 limit 且经 float 转换不越界。"""
    upper = _float32_below(limit)
    if upper <= 0:
        return 0.0
    return min(max(float(value), 0.0), upper)


def movement_order(team, uid, kind, point, width, height):
    """将移动和攻击目标限制在宿主单精度坐标可接受的地图范围内。"""
    return dict(
        team=team,
        unit=uid,
        kind=kind,
        x=_clamp(point[0], width),
        y=_clamp(point[1], height),
    )


def _shield_ratio(unit):
    top = _number(unit.get("max_shield"))
    return 1.0 if top <= 0 else max(0.0, _number(unit.get("shield")) / top)


def _regenerable_shield(unit):
    """只有带护盾上限且未禁用回充的单位才触发撤退。"""
    if _number(unit.get("max_shield")) <= 0:
        return False
    regen = unit.get("shield_regen")
    if regen is None:
        regen = unit.get("regen_shield")
    return True if regen is None else _number(regen) > 0


def _unit_range(unit):
    value = _number(unit.get("range"))
    if value > 0:
        return value
    weapons = unit.get("weapons")
    if isinstance(weapons, (list, tuple)):
        return max(
            (_number(w.get("range")) for w in weapons if isinstance(w, Mapping)),
            default=0.0,
        )
    return 0.0


def _can_retaliate(target):
    explicit = target.get("can_attack")
    if explicit is not None:
        return _flag(explicit)
    weapons = target.get("weapons")
    if isinstance(weapons, (list, tuple)) and weapons:
        return any(
            _flag(w.get("can_attack", True))
            for w in weapons
            if isinstance(w, Mapping)
        )
    return False


def _is_economy(target):
    kind = str(target.get("type", "")).lower()
    return any(token in kind for token in ECONOMY_TOKENS)


def _raid_score(unit, enemy):
    """袭击按速度为主排序，兼顾射程、耐久与护盾状态。"""
    speed = _number(unit.get("speed"))
    if speed <= 0:
        return 0.0
    if enemy and not any(can_target(unit, target) for target in enemy):
        return 0.0
    hp = _number(unit.get("hp")) + _number(unit.get("shield"))
    reach = _unit_range(unit)
    air = 1.25 if _flag(unit.get("airborne")) else 1.0
    return (
        speed
        * air
        * (1 + reach / 400)
        * (1 + hp / 400)
        * (0.5 + 0.5 * _shield_ratio(unit))
    )


def _unique_units(army):
    """按 id 去重，缺少 id 的单位无法派单，直接忽略。"""
    seen = set()
    result = []
    for unit in army:
        if not isinstance(unit, Mapping):
            continue
        uid = unit.get("id")
        if uid is None or uid in seen:
            continue
        seen.add(uid)
        result.append(unit)
    return result


def _split(army, enemy):
    """队伍达到 6 个单位才拆出至少 2 名高速单位组成袭击小队。"""
    if len(army) < RAID_MIN_ARMY:
        return list(army), []
    # 没有接敌时袭击的是地面矿点，纯对空单位留在正面护航。
    targets = [v for v in enemy if _is_economy(v)] or enemy or ({'building': True},)
    ranked = sorted(((score, unit) for unit in army if (score := _raid_score(unit, targets)) > 0),
                    key=lambda pair: pair[0], reverse=True)
    if len(ranked) < RAID_MIN_UNITS:
        return list(army), []
    count = min(len(army) - 1, max(RAID_MIN_UNITS, len(army) // RAID_SHARE))
    squad = [unit for _, unit in ranked[:count]]
    ids = {unit.get("id") for unit in squad}
    return [unit for unit in army if unit.get("id") not in ids], squad


def _raid_priority(target):
    if _is_economy(target):
        rank = 0
    elif not _can_retaliate(target):
        rank = 1
    elif _flag(target.get("building")):
        rank = 2
    else:
        rank = 3
    return rank, _number(target.get("hp")) + _number(target.get("shield"))


def _raid_target(squad, enemy, aim, raid_aim):
    usable = [
        target
        for target in enemy
        if any(can_target(unit, target) for unit in squad)
    ]
    if usable:
        return min(
            usable,
            key=lambda target: (
                _raid_priority(target),
                min(
                    _distance(_point(unit), _point(target))
                    for unit in squad
                ),
            ),
        )
    if raid_aim is not None:
        return {"x": raid_aim[0], "y": raid_aim[1]}
    return {"x": aim[0], "y": aim[1]}


def _focus_target(units, enemy):
    """主力选择离队伍重心最近的可打目标作为集火点。"""
    if not units:
        return None
    usable = [
        target
        for target in enemy
        if any(can_target(unit, target) for unit in units)
    ]
    if not usable:
        return None
    points = [_point(unit) for unit in units]
    center = (
        sum(point[0] for point in points) / len(points),
        sum(point[1] for point in points) / len(points),
    )
    return min(
        usable,
        key=lambda target: (
            _distance(center, _point(target)),
            _number(target.get("hp")) + _number(target.get("shield")),
        ),
    )


def _nearest_target(unit, enemy):
    usable = [target for target in enemy if can_target(unit, target)]
    if not usable:
        return None
    here = _point(unit)
    return min(usable, key=lambda target: _distance(here, _point(target)))


def _engage(unit, target, width, height):
    """按射程决定进攻或在被贴脸时向后拉开距离。"""
    here = _point(unit)
    there = _point(target)
    distance = _distance(here, there)
    own_range = _unit_range(unit)
    enemy_range = _unit_range(target)
    if (
        own_range > 0
        and enemy_range > 0
        and own_range > enemy_range
        and can_target(target, unit)
        and 1e-9 < distance <= enemy_range
    ):
        scale = max(own_range * KITE_BACK, (own_range + enemy_range) / 2) / distance
        away = (
            there[0] + (here[0] - there[0]) * scale,
            there[1] + (here[1] - there[1]) * scale,
        )
        return "move", away
    return "attack", there


def _next_retreat(unit, entry):
    if not _regenerable_shield(unit):
        entry["retreating"] = False
        return False
    ratio = _shield_ratio(unit)
    if entry["retreating"]:
        if ratio >= RECOVER_SHIELD:
            entry["retreating"] = False
    elif ratio <= LOW_SHIELD:
        entry["retreating"] = True
    return entry["retreating"]


def _plan_front(units, snapshot, raid_aim):
    team = snapshot["team"]
    enemy = snapshot["enemy"]
    home = snapshot["home"]
    aim = snapshot["aim"]
    width = snapshot["width"]
    height = snapshot["height"]
    retreating = snapshot["retreating"]
    focus = _focus_target(units, enemy)
    wing = snapshot['wing']
    orders = []
    for unit in units:
        uid = unit.get("id")
        if uid is None:
            continue
        if retreating.get(uid):
            orders.append(movement_order(team, uid, "move", home, width, height))
            continue
        target = focus if focus is not None and can_target(unit, focus) else _nearest_target(unit, enemy)
        if target is None:
            point = aim
            if wing and unit.get('airborne') and not can_target(unit, {}) and can_target(unit, {'airborne': True}):
                # 截击机只领先最近的对地机一个射程，避免先飞到敌方防空区。
                anchor = min(wing, key=lambda p: _distance(_point(unit), p))
                fraction = min(1, _unit_range(unit) / max(1, _distance(anchor, aim)))
                point = tuple(a + (b - a) * fraction for a, b in zip(anchor, aim))
            orders.append(movement_order(team, uid, "attack", point, width, height))
            continue
        kind, point = _engage(unit, target, width, height)
        orders.append(movement_order(team, uid, kind, point, width, height))
    return orders


def _plan_raid(squad, snapshot, raid_aim):
    if not squad:
        return []
    team = snapshot["team"]
    enemy = snapshot["enemy"]
    home = snapshot["home"]
    aim = snapshot["aim"]
    width = snapshot["width"]
    height = snapshot["height"]
    retreating = snapshot["retreating"]
    orders = []
    for unit in squad:
        uid = unit.get("id")
        if uid is None:
            continue
        if retreating.get(uid):
            orders.append(movement_order(team, uid, "move", home, width, height))
            continue
        # 每个单位只追自己 can_target 能打的目标，避免集体追不可攻击对象。
        target = _raid_target((unit,), enemy, aim, raid_aim)
        kind, point = _engage(unit, target, width, height)
        orders.append(movement_order(team, uid, kind, point, width, height))
    return orders


class Fronts:
    """用线程池并行规划同一快照下的正面与袭击，close 释放线程。"""

    def __init__(self, workers=2):
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fronts")
        self._closed = False
        # 按 (team, id) 保存撤退状态与上次指令，用于护盾恢复和去重。
        self._state = {}
        self.issued = Counter()

    def close(self):
        if not self._closed:
            self._closed = True
            self._pool.shutdown(wait=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def orders(self, team, army, enemy, home, aim, tick, width, height, *, raid_aim=None, attack=True):
        """规划一轮指令；raid_aim 为已侦察到的敌后坐标，可为空。"""
        if self._closed:
            raise RuntimeError("Fronts 已关闭")
        army = _unique_units(army)
        alive = {unit["id"] for unit in army}
        # 清理本队已死亡单位的旧状态，避免复用 id 时继承撤退标记。
        for key in [k for k in self._state if k[0] == team and k[1] not in alive]:
            del self._state[key]
        if not army:
            return []
        enemy = tuple(target for target in enemy if isinstance(target, Mapping))
        home = _point(home)
        aim = _point(aim)
        if raid_aim is not None:
            raid_aim = _point(raid_aim)
        front, squad = _split(army, enemy) if attack else (army, [])
        raiders = {unit['id'] for unit in squad}
        retreating = {}
        for unit in army:
            uid = unit["id"]
            entry = self._state.setdefault(
                (team, uid),
                {"retreating": False, "last": None, "last_tick": None, "retries": 0},
            )
            retreating[uid] = _next_retreat(unit, entry)
        snapshot = {
            # 领机被选为袭击队员后，正面护航仍须看到它，不能掉头追后排。
            'wing': tuple(_point(u) for u in army if u.get('airborne') and not retreating[u['id']]
                          and can_target(u, {})),
            "team": team,
            "enemy": enemy,
            "home": home,
            "aim": aim,
            "tick": tick,
            "width": width,
            "height": height,
            "retreating": retreating,
        }
        futures = [
            self._pool.submit(_plan_front, front, snapshot, raid_aim),
            self._pool.submit(_plan_raid, squad, snapshot, raid_aim),
        ]
        raw = [order for future in futures for order in future.result()]
        orders = []
        seen = set()
        for order in raw:
            uid = order["unit"]
            if uid in seen:
                continue
            seen.add(uid)
            entry = self._state[(team, uid)]
            entry["retreating"] = retreating[uid]
            signature = (order["kind"], order["x"], order["y"])
            if entry["last"] == signature:
                # 短时间内限次，长期受阻或丢单的单位仍有机会恢复行动。
                interval = REFRESH_TICKS if entry['retries'] >= MAX_RETRIES else RETRY_TICKS
                if tick - entry['last_tick'] < interval:
                    continue
                entry["retries"] += 1
                entry["last_tick"] = tick
            else:
                entry["last"] = signature
                entry["last_tick"] = tick
                entry["retries"] = 0
            if retreating[uid]:
                self.issued['recover'] += 1
            elif order['kind'] == 'move':
                self.issued['kite'] += 1
            else:
                self.issued['raid' if uid in raiders else 'main'] += 1
            orders.append(order)
        return orders
