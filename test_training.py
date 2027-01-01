"""覆盖按整局留出、早停、测试隔离、五种子汇总、基线、分层和梯度裁剪。"""
import copy
import json

import numpy as np
import pytest

import network
from commander import ACTIONS
from network import (
    SIZES,
    clip_gradients,
    evaluate,
    evaluate_baselines,
    evaluate_protocol,
    legal_action_counts,
    load,
    mask_frequencies,
    split_games,
    train,
)


def make_sample(legal_indices, label, value=0.0):
    x = np.zeros(SIZES[0], dtype=np.float32)
    x[0] = value
    x[1] = len(legal_indices)
    x[2] = max(legal_indices)
    x[-len(ACTIONS):][list(legal_indices)] = 1
    return [x.tolist(), int(label)]


def make_game(game_id, base_legal, count=4):
    samples = []
    for i in range(count):
        legal_count = min(len(ACTIONS), base_legal + i % 3)
        start = (game_id * 3 + i) % len(ACTIONS)
        legal = [(start + j) % len(ACTIONS) for j in range(legal_count)]
        label = legal[-1] if game_id % 2 else legal[0]
        samples.append(make_sample(legal, label, value=game_id + i / 10))
    return {'id': game_id, 'samples': samples}


def write_games(path, games):
    path.write_text('\n'.join(json.dumps(game) for game in games) + '\n', encoding='utf8')


def game_x(game):
    return np.asarray([sample[0] for sample in game['samples']], dtype=np.float32)


def test_split_games_keeps_whole_games_fixed_and_stratified():
    games = [make_game(i, 2 + i % 4, count=4) for i in range(12)]
    first = split_games(games, split_seed=42, validation_fraction=.2, test_fraction=.2)
    second = split_games(games, split_seed=42, validation_fraction=.2, test_fraction=.2)

    assert first == second
    assert (8, 2, 2) == (len(first['train']), len(first['validation']), len(first['test']))
    all_ids = [game['id'] for split in first.values() for game in split]
    assert sorted(all_ids) == list(range(12))
    assert len(set(all_ids)) == len(all_ids)
    for split in first.values():
        assert all(len(game['samples']) == 4 for game in split)

    # 只有两局留出样本，容差按该规模下可达到的均衡程度设定；训练集样本多，要求更严。
    overall_legal = np.mean([legal_action_counts(game_x(game)).mean() for game in games])
    overall_freq = np.mean([mask_frequencies(game_x(game)) for game in games], axis=0)
    for name in ('train', 'validation', 'test'):
        xs = np.concatenate([game_x(game) for game in first[name]])
        assert abs(legal_action_counts(xs).mean() - overall_legal) < 1.25
        assert np.max(np.abs(mask_frequencies(xs) - overall_freq)) < .3
    # 训练、验证、测试各自覆盖多个合法动作数档位，避免整档只落入单一集合。
    for name in ('train', 'validation', 'test'):
        counts = {int(count) for game in first[name] for count in legal_action_counts(game_x(game))}
        assert len(counts) >= 2


def test_split_games_single_game_has_no_validation_or_test():
    games = [make_game(0, 3, count=3)]
    splits = split_games(games)
    assert len(splits['train']) == 1
    assert splits['validation'] == [] and splits['test'] == []


def test_clip_gradients_caps_global_norm_without_mutating_inputs():
    grads = [np.array([[3.0, 4.0]], dtype=np.float32), np.array([12.0], dtype=np.float32)]
    original = [grad.copy() for grad in grads]
    clipped = clip_gradients(grads, 5.0)
    norm = np.sqrt(sum(float((grad.astype(float) ** 2).sum()) for grad in clipped))
    assert pytest.approx(5.0, rel=1e-6) == norm
    assert [np.array_equal(before, after) for before, after in zip(original, grads)] == [True, True]
    # 梯度全局范数为 13，裁剪到 5 后每个分量按 5/13 缩放。
    assert pytest.approx(5.0 / 13.0, rel=1e-6) == float(clipped[1][0] / grads[1][0])
    unchanged = clip_gradients(grads, 100.0)
    assert all(np.allclose(before, after) for before, after in zip(grads, unchanged))


def test_training_uses_gradient_clipping(monkeypatch, tmp_path):
    data = tmp_path / 'games.jsonl'
    output = tmp_path / 'model.npz'
    write_games(data, [make_game(i, 3, count=3) for i in range(6)])
    calls = []
    real_clip = network.clip_gradients

    def spy(grads, max_norm):
        calls.append(max_norm)
        return real_clip(grads, max_norm)

    monkeypatch.setattr(network, 'clip_gradients', spy)
    report = train(data, output, 1, grad_clip=.5, verbose=False)
    assert report['fit']['clipped_steps'] >= 0
    assert calls and all(max_norm == .5 for max_norm in calls)


def test_train_early_stops_on_validation_without_improvement(monkeypatch, tmp_path):
    data = tmp_path / 'games.jsonl'
    output = tmp_path / 'model.npz'
    write_games(data, [make_game(i, 3, count=3) for i in range(6)])

    def frozen_gradients(x, labels, params):
        return 1.0, [np.zeros_like(param) for param in params]

    monkeypatch.setattr(network, 'gradients', frozen_gradients)
    report = train(data, output, 10, patience=2, verbose=False)
    assert report['fit']['early_stopped'] is True
    assert report['fit']['epochs_ran'] == 2
    assert report['fit']['best_epoch'] == 0
    assert report['fit']['selection_metric'] == 'validation_ce'
    assert report['fit']['best_validation_ce'] is not None
    assert report['validation'] is not None and report['test'] is not None


def test_test_labels_do_not_affect_selection_or_saved_weights(tmp_path):
    games = [make_game(i, 2 + i % 4, count=4) for i in range(8)]
    split = split_games(games, split_seed=7, validation_fraction=.25, test_fraction=.25)
    test_ids = {game['id'] for game in split['test']}
    changed = copy.deepcopy(games)
    for game in changed:
        if game['id'] not in test_ids:
            continue
        for sample in game['samples']:
            x = sample[0]
            legal = [i for i, bit in enumerate(x[-len(ACTIONS):]) if bit]
            # 只替换测试局标签，特征和掩码保持不变，确保整局切分不受影响。
            sample[1] = legal[-1] if sample[1] != legal[-1] else legal[0]

    first_data = tmp_path / 'first.jsonl'
    second_data = tmp_path / 'second.jsonl'
    first_out = tmp_path / 'first.npz'
    second_out = tmp_path / 'second.npz'
    write_games(first_data, games)
    write_games(second_data, changed)
    first = train(first_data, first_out, 3, split_seed=7, validation_fraction=.25,
                  test_fraction=.25, patience=2, verbose=False)
    second = train(second_data, second_out, 3, split_seed=7, validation_fraction=.25,
                   test_fraction=.25, patience=2, verbose=False)

    assert first['split'] == second['split']
    assert first['fit'] == second['fit']
    with np.load(first_out) as left, np.load(second_out) as right:
        for i in range(6):
            assert np.array_equal(left[f'p{i}'], right[f'p{i}'])


def test_single_game_can_train_but_does_not_claim_generalization(tmp_path):
    data = tmp_path / 'one.jsonl'
    output = tmp_path / 'model.npz'
    write_games(data, [make_game(0, 3, count=3)])
    report = train(data, output, 2, verbose=False)

    assert output.exists()
    assert report['generalization_available'] is False
    assert report['validation'] is None and report['test'] is None
    assert report['baselines'] is None
    assert report['split']['validation']['games'] == 0
    assert report['split']['test']['games'] == 0
    assert report['fit']['selection_metric'] == 'none'

    policy = load(output)
    sample = report and game_x(make_game(0, 3, count=1))[0]
    mask = [bool(bit) for bit in sample[-len(ACTIONS):]]
    assert policy(sample, mask) in [action for action, bit in zip(ACTIONS, mask) if bit]

    protocol = evaluate_protocol(data, 1, seeds=(0, 1), verbose=False)
    assert protocol['generalization_available'] is False
    assert protocol['summary']['test'] is None
    assert protocol['baselines'] is None
    assert len(protocol['seeds']) == 2


def test_baselines_report_uniform_legal_and_training_frequency():
    x = np.asarray([
        make_sample([0, 1], 0, value=0)[0],
        make_sample([0, 1, 2], 1, value=1)[0],
    ], dtype=np.float32)
    labels = np.array([0, 1])
    train_labels = np.array([0, 0, 0, 1])
    baselines = evaluate_baselines(x, labels, train_labels)
    uniform = baselines['uniform_legal']
    assert pytest.approx(float(np.log([2, 3]).mean()), rel=1e-12) == uniform['loss']
    assert pytest.approx(float(np.mean([1 / 2, 1 / 3])), rel=1e-12) == uniform['accuracy']
    assert uniform['accuracy_kind'] == 'expected_random_legal'
    frequency = baselines['frequency_legal']
    assert 0 <= frequency['loss'] < uniform['loss']
    assert 0 <= frequency['accuracy'] <= 1
    assert frequency['accuracy_kind'] == 'top1'


def test_evaluate_reports_metrics_by_legal_action_count():
    game = make_game(1, 2, count=4)
    x = game_x(game)
    labels = np.asarray([sample[1] for sample in game['samples']])
    params = []
    for i, (inputs, outputs) in enumerate(zip(SIZES, SIZES[1:])):
        params.append(np.zeros((inputs, outputs), dtype=np.float32))
        params.append(np.zeros(outputs, dtype=np.float32))
    metrics = evaluate(x, labels, params)
    assert metrics['samples'] == 4
    assert 0 <= metrics['accuracy'] <= 1
    assert set(metrics['by_legal_actions']) == {str(int(count)) for count in legal_action_counts(x)}
    assert sum(entry['samples'] for entry in metrics['by_legal_actions'].values()) == 4


def test_protocol_reports_five_seed_mean_std_on_fixed_split(tmp_path):
    data = tmp_path / 'games.jsonl'
    write_games(data, [make_game(i, 2 + i % 4, count=4) for i in range(8)])
    report = evaluate_protocol(data, 2, patience=1, verbose=False)

    assert report['generalization_available'] is True
    assert list(range(2637517675, 2637517680)) == report['protocol']['seeds']
    assert report['protocol']['test_used_for_selection'] is False
    assert len(report['seeds']) == 5
    assert report['summary']['count'] == 5
    assert report['summary']['std_ddof'] == 0
    losses = np.asarray([entry['test']['loss'] for entry in report['seeds']])
    accuracies = np.asarray([entry['test']['accuracy'] for entry in report['seeds']])
    assert pytest.approx(float(losses.mean()), rel=1e-12) == report['summary']['test']['loss']['mean']
    assert pytest.approx(float(losses.std()), rel=1e-12) == report['summary']['test']['loss']['std']
    assert pytest.approx(float(accuracies.mean()), rel=1e-12) == report['summary']['test']['accuracy']['mean']
    assert pytest.approx(float(accuracies.std()), rel=1e-12) == report['summary']['test']['accuracy']['std']
    assert {'uniform_legal', 'frequency_legal'} <= set(report['baselines'])
    # 每个种子的切分摘要必须完全一致，固定留出不能随训练种子变化。
    assert all(entry['split'] == report['split'] for entry in report['seeds'])


def test_cli_trains_and_evaluates_recorded_games_with_the_same_initial_seed(tmp_path, capsys):
    data = tmp_path / 'games.jsonl'
    output = tmp_path / 'model.npz'
    write_games(data, [{'samples': make_game(i, 3)['samples']} for i in range(8)])
    args = [str(data), '--epochs', '2', '--quiet']
    network.main([*args, '--output', str(output)])
    trained = json.loads(capsys.readouterr().out)
    network.main([*args, '--protocol'])
    report = json.loads(capsys.readouterr().out)
    assert 2637517675 == trained['seed'] == report['seeds'][0]['seed']
    assert trained['test'] == report['seeds'][0]['test']
    assert 5 == len(set(report['protocol']['seeds']))
    ids = [i for name in ('train', 'validation', 'test') for i in report['split'][name]['game_ids']]
    assert list(range(8)) == sorted(ids)
    network.main([*args, '--protocol', '--seed', '17'])
    assert list(range(17, 22)) == json.loads(capsys.readouterr().out)['protocol']['seeds']


def test_old_weights_still_load_with_existing_policy_api():
    policy = load(network.DEFAULT_WEIGHTS)
    sample = make_game(0, 2, count=1)['samples'][0][0]
    mask = [bool(bit) for bit in sample[-len(ACTIONS):]]
    assert policy(sample, mask) in [action for action, bit in zip(ACTIONS, mask) if bit]


def test_cli_keeps_relative_models_under_model_and_loads_existing_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(network, 'MODEL_DIR', tmp_path / 'model')
    data = tmp_path / 'games.jsonl'
    write_games(data, [{'samples': make_game(i, 3)['samples']} for i in range(8)])
    network.main([str(data), '--epochs', '1', '--quiet', '--output', 'runs/check.npz'])
    expected = tmp_path / 'model/runs/check.npz'
    assert expected == network.model_path('model/runs/check.npz') == network.weight_path('runs/check.npz')
    assert callable(load(expected))
    assert not (tmp_path / 'runs/check.npz').exists()
    assert expected == network.model_path(expected)
    assert data == network.weight_path(data.name).resolve()
