"""战术网络必须通过实际对局入口取得图鉴、分兵并尊重联网时钟。"""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from battle import play
from tactical_flex import SIZE, decode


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
