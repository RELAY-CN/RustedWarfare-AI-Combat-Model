"""在专用单机宿主上用交叉熵法训练战术网络。"""
import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

from battle import GameConnection, play, SCENARIOS
from tactical import SIZE, decode, expand


def score(report):
    # 以引擎胜负为第一目标，次级奖励偏向摧毁敌方产能。
    pressure = .15 * report['damage'] + 6 * report['building_damage']
    pressure += 30 * min(10, report.get('joint_steps', 0))
    return 10 * (report['result'] == 'victory') + pressure / (pressure + 100000)


async def train(args):
    rng = np.random.default_rng(args.seed)
    center = rng.normal(0, .28, SIZE)
    center[-7:] = [0, -.6, -.4, -.45, .1, 0, -1.4]
    if args.resume:
        center = expand(np.load(args.resume, allow_pickle=False))
    decode(center)
    args.output.mkdir(parents=True, exist_ok=False)
    host = GameConnection()
    args.live = args.collect = args.verbose = False
    args.difficulty = 3
    try:
        for generation in range(args.generations):
            population = []
            mode = args.modes[generation % len(args.modes)]
            for index in range(6):
                # 每代保留原中心，扰动时略微收缩权重，避免长期接力使 tanh 饱和。
                noise = rng.normal(0, max(.07, .20 * .94**generation), SIZE)
                candidate = .97 * center + noise if index else center
                args.weights = args.output / f'{generation}-{index}.npy'
                np.save(args.weights, candidate)
                result = await play(host, mode, args.map or SCENARIOS[mode], args, candidate)
                with (args.output / 'games.jsonl').open('a', encoding='utf8') as stream:
                    print(json.dumps(result), file=stream)
                population.append((score(result), candidate))
                if result['result'] == 'victory':
                    return
            elite = sorted(population, key=lambda pair: -pair[0])[:2]
            center = np.mean([params for _, params in elite], axis=0)
            np.save(args.output / f'elite-{generation}.npy', center)
    finally:
        await host.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--generations', type=int, default=20)
    parser.add_argument('--ticks', type=int, default=180000)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--map')
    parser.add_argument('--modes', nargs='+', choices=SCENARIOS, default=['1v1'])
    args = parser.parse_args()
    if min(args.ticks, args.generations) <= 0 or args.map and len(args.modes) != 1:
        parser.error('代数和 tick 必须为正，指定地图时请选择单一赛制')
    asyncio.run(train(args))
