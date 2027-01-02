"""使用 Agent 的本机 RPC 在原版遭遇战中采集或评估。"""
import argparse
import asyncio
from collections import Counter
from contextlib import nullcontext
import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import perf_counter

from rw_ai_mcp.transport import GameConnection
from commander import ACTIONS, Commander, point, teacher
from fronts import Fronts
from network import DEFAULT_WEIGHTS, weight_path
from roster import load_roster

SCENARIOS = {'1v1': 'Fire Bridge', '2v2': 'Desert (4p)', '3v3': 'Crossing (6p)',
             '4v4': 'Interlocked (8p)', '5v5': 'Crossing Large (10p)', '9v1': 'Wetlands (10p)'}
SCRIPTED_MODES = ('survival', 'challenge', 'campaign')


def _mine_claims(players, commanders):
    # 先看所有席位，再逐席下单。新出现的矿井接替派工占位，矿毁后即可重占。
    built = {point(u) for p in players for u in p['units']
             if u['side'] == 'own' and u['type'].startswith('extractor')}
    claimed = built.copy()
    for player in players:
        own = {u['id']: u for u in player['units'] if u['side'] == 'own'}
        commander = commanders[player['team']]
        for uid, (action, site, _) in list(commander.pending.items()):
            if action != 'extractorT1':
                continue
            if uid not in own or site in built:
                # 工人阵亡或已动工，后续重建可立即换人。空闲且未动工则保留本席的失败冷却。
                commander.tried.pop(site, None)
                del commander.pending[uid]
            elif not own[uid].get('busy'):
                del commander.pending[uid]
            else:
                claimed.add(site)
    return built, claimed


def map_ids(maps, mode):
    """按宿主模式取出地图，生存与挑战共用 CHALLENGE 前缀。"""
    if mode in SCENARIOS:
        return [m['id'] for m in maps if m['id'].startswith('SKIRMISH:')]
    return [m['id'] for m in maps if m['mode'] == mode]


async def play(host, mode, name, args, policy, *, maps=None):
    tactical = not args.collect and args.weights.suffix == '.npy'
    tactics = getattr(args, 'tactics', 'main')
    if tactics != 'main' and not tactical:
        raise ValueError('port 和 flex 需要对应的 .npy 战术权重')
    # 先检查权重，避免错误参数也替换当前战局。每局共享线程池，只在主线程发 RPC。
    if tactical:
        if tactics == 'flex':
            import tactical_flex as model
        elif tactics == 'port':
            import tactical_port as model
        else:
            import tactical as model
        model.decode(policy)
    else:
        model = None
    scenario = 'live'
    if not args.live:
        if maps is None:
            maps = await host.call('maps')
        matches = [key for key in map_ids(maps, mode) if name in key]
        if len(matches) != 1:
            raise ValueError(f'地图名需要唯一匹配，当前候选为 {matches}')
        scenario = matches[0]
    with Fronts() if tactics != 'main' else nullcontext() as fronts:
        return await _match(host, mode, scenario, args, policy, model, fronts)


async def _match(host, mode, scenario, args, policy, model, fronts):
    if args.live:
        await host.call('joinLive')
    elif mode in SCRIPTED_MODES:
        # 脚本决定盟友、敌军和空席，不能套用遭遇战的预设人数。
        await host.call('start', scenario_id=scenario, difficulty=args.difficulty)
    else:
        enemies, seats = map(int, mode.split('v'))
        await host.call('start', scenario_id=scenario, difficulty=args.difficulty,
                        ai_count=enemies + seats - 1, allied_ai_count=seats - 1)
    tactical = model is not None
    state = await host.call('map-model-act', orders=[], ticks=0, terrain=tactical)
    if not args.live:
        if mode in SCENARIOS and (len(state['players']) != seats or len(state['opponents']) != enemies):
            raise RuntimeError('实机人数不符')
        if any(level != args.difficulty for level in state['opponents'].values()):
            raise RuntimeError('实机难度不符')
    if tactical:
        import numpy as np
        options = {}
        if fronts is not None:
            options = dict(roster=await load_roster(host), fronts=fronts)
        archive = BytesIO()
        np.save(archive, policy, allow_pickle=False)
        commanders = {p['team']: model.Squadron(policy, **options) for p in state['players']}
    else:
        commanders = {p['team']: Commander() for p in state['players']}
    issued = Counter()
    choices = Counter()
    samples = []
    elapsed = 0
    accepted = 0
    peak = 0
    start = state['tick']
    last_progress = perf_counter()

    def choose(features, mask):
        nonlocal elapsed
        before = perf_counter()
        action = policy(features, mask)
        elapsed += perf_counter() - before
        index = ACTIONS.index(action)
        if not mask[index]:
            raise ValueError(f'策略选择了不可用动作 {action}')
        choices[action] += 1
        if args.collect:
            samples.append((features, index))
        return action

    while state['outcome'] == 'playing' and state['tick']-start < args.ticks:
        state['mode'] = mode
        orders = []
        soldiers = 0
        if len(commanders) > 1:
            built, claimed = _mine_claims(state['players'], commanders)
            state = dict(state, allied_mines=built, mine_claims=claimed)
        for player in state['players']:
            soldiers += sum(u['side']=='own' and u['combat'] for u in player['units'])
            batch = commanders[player['team']].orders(state, player, choose)
            orders.extend(batch)
            if len(commanders) > 1:
                claimed.update(point(o) for o in batch if o['kind'] == 'build' and o['type'] == 'extractorT1')
        if tactical:
            choices.update(o.get('type', o['kind']) for o in orders)
        peak = max(peak, soldiers)
        # 大军团分批进入同一单机 tick，仅最后一批推进模拟。
        while len(orders) > 512:
            reply = await host.call('map-model-act', orders=orders[:512], ticks=0)
            accepted += reply['accepted']
            issued.update(o['team'] for o in orders[:512])
            orders = orders[512:]
        issued.update(o['team'] for o in orders)
        previous = state['tick']
        ticks = 0 if args.live else min(180 if tactical else 300, args.ticks - (previous - start))
        state = await host.call('map-model-act', orders=orders, ticks=ticks)
        accepted += state['accepted']
        if state['tick'] > previous:
            last_progress = perf_counter()
        elif state['outcome'] == 'playing' and (not args.live or perf_counter() - last_progress > 60):
            raise RuntimeError('游戏时钟停滞，请检查房间连接和对局状态')
        if args.live:
            await asyncio.sleep(1)
        elif args.verbose and state['tick'] % 3000 == 0:
            print(state['tick'], soldiers, [(p['team'], int(p['credits']), len(p['units'])) for p in state['players']], choices, flush=True)
    report = dict(mode=mode, scenario=scenario, opponents=state['opponents'], tick=state['tick'],
                  result=state['outcome'] if state['outcome']!='playing' else 'timeout',
                  policy='teacher' if args.collect else args.weights.name, issued=issued,
                  accepted=accepted, peak_army=peak, decisions=choices,
                  mean_us=round(elapsed*1e6/max(1,sum(choices.values())),2))
    if mode == 'survival':
        snapshot = await host.call('units', scope='own', offset=0, limit=1)
        if snapshot['tick'] != state['tick'] or 'wave' not in snapshot:
            raise RuntimeError('生存波次与终局帧不符')
        report['wave'] = snapshot['wave']
    if tactical:
        report.pop('mean_us')
        if fronts is not None:
            report.update(front_orders=fronts.issued, catalog_size=len(options['roster']))
        report.update(parameters=policy.size, sha256=sha256(archive.getvalue()).hexdigest(),
                      confirmed={seat: c.confirmed for seat, c in commanders.items()},
                      front={seat: c.front for seat, c in commanders.items()},
                      joint_steps=sum(c.joint_ticks for c in commanders.values()),
                      first_push={seat: c.first_push for seat, c in commanders.items()},
                      teams=list(commanders), damage=sum(c.damage for c in commanders.values()),
                      building_damage=sum(c.building_damage for c in commanders.values()))
    print(json.dumps(report), flush=True)
    if args.collect:
        with args.collect.open('a', encoding='utf8') as file:
            print(json.dumps(dict(report=report, samples=samples)), file=file)

    return report


async def main(args):
    if args.collect:
        policy = teacher
    elif args.weights.suffix == '.npy':
        import numpy as np
        policy = np.load(args.weights, allow_pickle=False)
    else:
        from network import load
        policy = load(args.weights)
    host = GameConnection()
    try:
        if args.live:
            await play(host, 'live', None, args, policy)
        else:
            maps = await host.call('maps')
            for mode in args.modes:
                name = args.map or SCENARIOS.get(mode)
                mode = '1v1' if mode == 'skirmish' else mode
                names = [name] if name else map_ids(maps, mode)
                if not names:
                    raise ValueError(f'宿主没有 {mode} 地图')
                for name in names:
                    await play(host, mode, name, args, policy, maps=maps)
    finally:
        await host.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument('--collect', type=Path)
    operation.add_argument('--live', action='store_true')
    parser.add_argument('--weights', type=weight_path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--modes', nargs='+', choices=(*SCENARIOS, 'skirmish', *SCRIPTED_MODES),
                        default=list(SCENARIOS), help='指定赛制，或按模式遍历全部地图（skirmish 使用 1v1）')
    parser.add_argument('--difficulty', type=int, choices=range(-2, 4), default=3)
    parser.add_argument('--map')
    parser.add_argument('--ticks', type=int, default=90000)
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--tactics', choices=('main', 'port', 'flex'), default='main')
    args = parser.parse_args()
    if args.ticks <= 0 or args.map and len(args.modes) != 1:
        parser.error('tick 上限必须为正，指定地图时请选择单一赛制')
    if args.collect and args.collect.suffix != '.jsonl':
        parser.error('采集使用 .jsonl 文件，避免把样本追加到权重或压缩包')
    if args.tactics != 'main' and (args.collect or args.weights.suffix != '.npy'):
        parser.error('port 和 flex 需要对应的 .npy 战术权重')
    asyncio.run(main(args))
