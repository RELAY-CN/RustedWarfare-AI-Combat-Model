"""在专用单机宿主上用交叉熵法训练战术网络。"""
import argparse
import asyncio
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from battle import GameConnection, play, SCENARIOS, SCRIPTED_MODES
from network import DEFAULT_SEED, model_path, weight_path
import tactical
import tactical_flex

KNOBS = tuple(tactical_flex.KNOBS)


def training_revision():
    """记录训练开始时的北京时间和源码提交，源码有本地修改时保留标记。"""
    started = datetime.now(timezone(timedelta(hours=8)))
    revision = {'started_at': started.isoformat(timespec='seconds')}
    root = Path(__file__).resolve().parent
    if not (root / '.git').exists():
        return revision
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=root, text=True).strip()
    dirty = subprocess.check_output(['git', 'status', '--porcelain', '--', '*.py'], cwd=root)
    revision.update(commit=commit, dirty=bool(dirty))
    if not dirty:
        revision['version'] = f'{started:%Y-%m-%d_%H:%M:%S}_{commit[:7]}'
    return revision


def initial_weights(seed, shapes):
    rng = np.random.default_rng(seed)
    # 用扇入缩放保持各隐藏层处在 tanh 的响应区间；最后一层也必须有随机投影。
    layers = [rng.normal(0, .55 / np.sqrt(shape[0]) if len(shape) == 2 else .05, shape).ravel()
              for shape in shapes]
    if shapes in (tactical_flex.SHAPES, tactical_flex.LEGACY_SHAPES):
        # 小波次主动推进，优先经济和防御；其余倍率从接近 1 起步。
        layers[-1] += [-1.1, -.8, -1.1, -.2, .45, -.65, -1.05, -.5, -.55, -.4, -.4, -.5, -.25, -.4]
    else:
        layers[-1] += [0, -.6, -.4, -.45, .1, 0, -1.4]
    return np.concatenate(layers)


def perturb(center, shapes, rng, generation, tune):
    candidate = center.copy()
    scale = max(.07, .20 * .94**generation)
    if tune:
        for name in tune:
            candidate[KNOBS.index(name) - len(KNOBS)] += rng.normal(0, 2 * scale)
        return candidate
    offset = 0
    for shape in shapes:
        size = int(np.prod(shape))
        sigma = scale / np.sqrt(shape[0]) if len(shape) == 2 else scale
        candidate[offset:offset + size] += rng.normal(0, sigma, size)
        offset += size
    return candidate


def score(report):
    if 'wave' in report:
        # 生存关没有可摧毁的敌方基地。同波次再按存活时间排序，尾数始终小于一波。
        return report['wave'] + report['tick'] / (report['tick'] + 600)
    # 以引擎胜负为第一目标，次级奖励偏向摧毁敌方产能。
    pressure = .15 * report['damage'] + 6 * report['building_damage']
    pressure += 30 * min(10, report.get('joint_steps', 0))
    return 10 * (report['result'] == 'victory') + pressure / (pressure + 100000)


async def train(args):
    model = tactical_flex if args.tactics == 'flex' else tactical
    rng = np.random.default_rng(np.random.SeedSequence(args.seed).spawn(1)[0])
    if args.resume:
        center = np.load(args.resume, allow_pickle=False)
        if model is tactical:
            center = tactical.expand(center)
    else:
        center = initial_weights(args.seed, model.SHAPES)
    model.decode(center)
    shapes = tactical_flex.weight_shapes(center) if model is tactical_flex else tactical.SHAPES
    metadata = dict(training_revision(), seed=args.seed, tactics=args.tactics, parameters=center.size,
                    tune=args.tune, modes=args.modes,
                    maps=args.map, ticks=args.ticks, generations=args.generations,
                    resume_sha256=sha256(args.resume.read_bytes()).hexdigest() if args.resume else None)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
    host = GameConnection()
    args.live = args.collect = args.verbose = False
    args.difficulty = 3
    try:
        for generation in range(args.generations):
            population = []
            mode = args.modes[generation % len(args.modes)]
            arena = args.map[generation % len(args.map)] if args.map else SCENARIOS[mode]
            for index in range(6):
                # 全代同一地图、赛制和难度，首局保留原中心作对照。
                candidate = perturb(center, shapes, rng, generation, args.tune) if index else center
                args.weights = args.output / f'{generation}-{index}.npy'
                np.save(args.weights, candidate)
                result = await play(host, mode, arena, args, candidate)
                if result['sha256'] != sha256(args.weights.read_bytes()).hexdigest():
                    raise RuntimeError('实战权重与保存的候选权重不一致')
                result.update(generation=generation, score=score(result))
                with (args.output / 'games.jsonl').open('a', encoding='utf8') as stream:
                    print(json.dumps(result), file=stream)
                population.append((result['score'], candidate))
            elite = sorted(population, key=lambda pair: -pair[0])[:2]
            center = np.mean([params for _, params in elite], axis=0)
            np.save(args.output / f'elite-{generation}.npy', center)
    finally:
        await host.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=model_path, help='训练目录，相对路径存放在 model/ 下')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--tactics', choices=('main', 'port', 'flex'), default='main')
    parser.add_argument('--tune', nargs='+', choices=KNOBS)
    parser.add_argument('--generations', type=int, default=20)
    parser.add_argument('--ticks', type=int, default=180000)
    parser.add_argument('--resume', type=weight_path)
    parser.add_argument('--map', action='append')
    parser.add_argument('--modes', nargs='+', choices=(*SCENARIOS, *SCRIPTED_MODES), default=['1v1'])
    args = parser.parse_args()
    if args.tune and args.tactics != 'flex':
        parser.error('--tune 只用于 flex 网络')
    if not args.map and any(mode in SCRIPTED_MODES for mode in args.modes):
        parser.error('生存、挑战和战役训练需用 --map 指定地图，可多次指定以逐代轮换')
    if min(args.ticks, args.generations) <= 0 or args.map and len(args.modes) != 1:
        parser.error('代数和 tick 必须为正，指定地图时请选择单一赛制')
    asyncio.run(train(args))
