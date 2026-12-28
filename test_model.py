"""覆盖发布权重、训练梯度、非法标签和多席位调度。"""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from battle import SCENARIOS, play
from commander import ACTIONS, ROLES, teacher
from network import SIZES, forward, gradients, load, train


WEIGHTS = Path(__file__).with_name('policy.npz')


def test_policy_masks_and_gradient():
    policy = load(WEIGHTS)
    with np.load(WEIGHTS) as archive:
        params = [archive[f'p{i}'].astype(float) for i in range(6)]
    assert 11441 == sum(p.size for p in params)
    x = np.zeros((1, SIZES[0]))
    x[0, 0] = 1
    x[0, -len(ACTIONS):][:2] = 1
    labels = np.array([1])
    _, grads = gradients(x, labels, params)
    # 数值差分检查每一层的最大梯度，避免抽中失活的 ReLU。
    for param, grad in zip(params, grads):
        index = np.unravel_index(np.abs(grad).argmax(), grad.shape)
        value = param[index]
        param[index] = value + 1e-5
        high = gradients(x, labels, params)[0]
        param[index] = value - 1e-5
        low = gradients(x, labels, params)[0]
        param[index] = value
        assert pytest.approx((high - low) / 2e-5, abs=1e-6) == grad[index]
    assert np.isneginf(forward(x, params)[2][0, 2:]).all()
    for index, action in enumerate(ACTIONS):
        mask = [i == index for i in range(len(ACTIONS))]
        assert action == policy([0] * (SIZES[0] - len(mask)) + mask, mask)
    with pytest.raises(ValueError):
        policy(x[0], [False] * len(ACTIONS))


def test_training_rejects_bad_labels_without_overwriting(tmp_path):
    data = tmp_path / 'games.jsonl'
    output = tmp_path / 'model.npz'
    x = [1] * SIZES[0]
    data.write_text(json.dumps({'samples': [[x, 0]]}))
    train(data, output, 1)
    saved = output.read_bytes()
    for label in (-1, len(ACTIONS), 0.1):
        data.write_text(json.dumps({'samples': [[x, label]]}))
        with pytest.raises(ValueError):
            train(data, output, 1)
        assert saved == output.read_bytes()


def test_teacher_respects_builder_options():
    mask = [a in ('wait', 'c_turret_t1') for a in ACTIONS]
    state = [float(role == 'builder') for role in ROLES] + [1] * 19
    assert mask[ACTIONS.index(teacher(state + mask, mask))]


@pytest.mark.parametrize('mode', SCENARIOS)
def test_seats(mode):
    enemies, seats = map(int, mode.split('v'))
    players = []
    for seat in range(seats):
        unit = dict(id=seat, side='own', type='commandCenter', x=seat*100, y=200,
                    combat=False, building=True, options={'builder': 500})
        players.append(dict(team=seat, credits=4000, units=[unit]))

    class Arena:
        async def call(self, method, **args):
            if method == 'maps':
                return [{'id': 'SKIRMISH:' + SCENARIOS[mode]}]
            if method == 'start':
                assert (3, seats + enemies - 1, seats - 1) == (
                    args['difficulty'], args['ai_count'], args['allied_ai_count'])
                return
            assert method == 'map-model-act'
            if args['ticks']:
                assert list(range(seats)) == [o['team'] for o in args['orders']]
                assert all(o['unit'] == o['team'] for o in args['orders'])
            return dict(tick=args['ticks'], players=players, outcome='playing', resources=[],
                        width=1000, height=1000, accepted=len(args['orders']),
                        opponents={i + seats: 3 for i in range(enemies)})

    args = SimpleNamespace(live=False, collect=None, ticks=1, difficulty=3, weights=WEIGHTS, verbose=False)
    asyncio.run(play(Arena(), mode, SCENARIOS[mode], args, teacher))


def test_live_never_steps(monkeypatch):
    class Live:
        tick = 5000

        async def call(self, method, **kwargs):
            if method == 'joinLive':
                return
            assert 'map-model-act' == method
            assert 0 == kwargs['ticks']
            self.tick += 60
            return dict(tick=self.tick, outcome='playing', accepted=0, players=[], opponents={})

    async def no_sleep(seconds):
        assert 1 == seconds

    monkeypatch.setattr(asyncio, 'sleep', no_sleep)
    live = Live()
    args = SimpleNamespace(live=True, collect=None, ticks=120, weights=WEIGHTS)
    asyncio.run(play(live, 'live', None, args, teacher))
    assert 5180 == live.tick
