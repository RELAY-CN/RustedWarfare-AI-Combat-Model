"""小型掩码策略。NumPy CPU 训练和推理共用前向传播。"""
import argparse
import gzip
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from commander import ACTIONS, ROLES

MODEL_DIR = Path(__file__).resolve().parent / 'model'
DEFAULT_WEIGHTS = MODEL_DIR / 'policy.npz'
SIZES = (len(ROLES) + 19 + len(ACTIONS), 96, 64, len(ACTIONS))
DEFAULT_SEED = 2637517675
DEFAULT_SPLIT_SEED = 42
DEFAULT_VALIDATION_FRACTION = .2
DEFAULT_TEST_FRACTION = .2
DEFAULT_PATIENCE = 10
DEFAULT_GRAD_CLIP = 5.0
DEFAULT_BATCH_SIZE = 128
DEFAULT_LEARNING_RATE = .003
PROTOCOL_RUNS = 5
DEFAULT_SEEDS = range(DEFAULT_SEED, DEFAULT_SEED + PROTOCOL_RUNS)


def model_path(value):
    """将相对模型名定位到仓库的 model 目录，保留显式的外部路径。"""
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        return path
    if path.parts[:1] == ('model',):
        path = path.relative_to('model')
    return MODEL_DIR / path


def weight_path(value):
    """旧命令显式指定的本地文件优先，迁移后的权重也可直接按文件名加载。"""
    path = Path(value)
    return path if path.is_file() else model_path(path)


def forward(x, params):
    w1, b1, w2, b2, w3, b3 = params
    h1 = np.maximum(0, x @ w1 + b1)
    h2 = np.maximum(0, h1 @ w2 + b2)
    logits = h2 @ w3 + b3
    # 不可用的指令在 softmax 前屏蔽，避免将概率分配到无法执行的动作。
    logits = np.where(x[..., -len(ACTIONS):] > 0, logits, -np.inf)
    return h1, h2, logits


def load(path):
    with np.load(path, allow_pickle=False) as data:
        if tuple(data['actions']) != ACTIONS:
            raise ValueError('动作表不匹配')
        params = [data[f'p{i}'] for i in range(6)]
    for i, (inputs, outputs) in enumerate(zip(SIZES, SIZES[1:])):
        w, b = params[2*i:2*i+2]
        if w.shape != (inputs, outputs) or b.shape != (outputs,) or not all(np.isfinite(t).all() for t in (w, b)):
            raise ValueError('权重形状或数值无效')

    def policy(features, mask):
        if not any(mask) or list(features[-len(ACTIONS):]) != list(mask):
            raise ValueError('动作掩码无效')
        _, _, logits = forward(np.asarray(features, dtype=np.float32), params)
        return ACTIONS[int(logits.argmax())]

    return policy


def _masked_softmax(logits, mask):
    row_has_action = mask.any(axis=1, keepdims=True)
    safe_logits = np.where(mask, logits, -np.inf)
    row_max = np.max(safe_logits, axis=1, keepdims=True)
    row_max = np.where(row_has_action, row_max, 0.0)
    probs = np.exp(np.where(mask, safe_logits - row_max, -np.inf))
    total = probs.sum(axis=1, keepdims=True)
    return np.divide(probs, total, out=np.zeros_like(probs), where=total > 0)


def _as_mask(x):
    arr = np.asarray(x)
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr[..., -len(ACTIONS):] > 0


def legal_action_counts(x):
    return _as_mask(x).sum(axis=-1)


def mask_frequencies(x):
    mask = _as_mask(x)
    if len(mask) == 0:
        return np.zeros(len(ACTIONS), dtype=float)
    return mask.mean(axis=0)


def _validate_xy(x, labels):
    x = np.asarray(x, dtype=np.float32)
    labels = np.asarray(labels)
    if x.ndim != 2 or x.shape[1] != SIZES[0] or labels.ndim != 1 or len(labels) != len(x):
        raise ValueError('样本状态或标签无效')
    if len(x) == 0:
        return x, labels
    mask = x[:, -len(ACTIONS):]
    invalid = (not np.isfinite(x).all()
               or labels.dtype.kind not in 'iu'
               or (labels < 0).any() or (labels >= len(ACTIONS)).any()
               or not np.isin(mask, [0, 1]).all()
               or not (mask.sum(axis=1) > 0).all()
               or not (mask[np.arange(len(x)), labels] == 1).all())
    if invalid:
        raise ValueError('样本状态或标签无效')
    return x, labels.astype(np.int64)


def gradients(x, labels, params):
    x, labels = _validate_xy(x, labels)
    if len(x) == 0:
        raise ValueError('缺少训练样本')
    h1, h2, logits = forward(x, params)
    mask = x[:, -len(ACTIONS):] > 0
    probs = _masked_softmax(logits, mask)
    correct = (np.arange(len(x)), labels)
    loss = -np.log(probs[correct].clip(1e-30)).mean()
    probs[correct] -= 1
    delta = probs / len(x)
    d2 = (delta @ params[4].T) * (h2 > 0)
    d1 = (d2 @ params[2].T) * (h1 > 0)
    return float(loss), [x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ delta, delta.sum(0)]


def clip_gradients(grads, max_norm):
    if max_norm <= 0:
        raise ValueError('梯度裁剪阈值必须为正')
    norm = float(np.sqrt(sum(float(np.sum(np.asarray(g, dtype=np.float64) ** 2)) for g in grads)))
    clipped = [g.copy() for g in grads]
    if norm <= max_norm or norm == 0:
        return clipped
    scale = max_norm / norm
    return [(g * scale).astype(g.dtype, copy=False) for g in clipped]


def _game_x(game):
    samples = game.get('samples', [])
    if not samples:
        return np.zeros((0, SIZES[0]), dtype=np.float32)
    return np.asarray([sample[0] for sample in samples], dtype=np.float32)


def _stratum_key(game):
    counts = legal_action_counts(_game_x(game))
    return int(round(float(counts.mean()))) if counts.size else 0


def split_games(games, split_seed=DEFAULT_SPLIT_SEED,
                validation_fraction=DEFAULT_VALIDATION_FRACTION,
                test_fraction=DEFAULT_TEST_FRACTION):
    if (not 0 <= validation_fraction < 1 or not 0 <= test_fraction < 1
            or validation_fraction + test_fraction >= 1):
        raise ValueError('验证集和测试集比例无效')
    games = list(games)
    n = len(games)
    if n <= 1:
        return {'train': games, 'validation': [], 'test': []}
    n_validation = int(round(n * validation_fraction)) if validation_fraction > 0 else 0
    n_test = int(round(n * test_fraction)) if test_fraction > 0 else 0
    if n >= 3:
        if validation_fraction > 0:
            n_validation = max(1, n_validation)
        if test_fraction > 0:
            n_test = max(1, n_test)
    while n_validation + n_test > n - 1:
        if n_test >= n_validation and n_test > 0:
            n_test -= 1
        elif n_validation > 0:
            n_validation -= 1
        else:
            break

    rng = np.random.default_rng(split_seed)
    groups = {}
    for index, game in enumerate(games):
        groups.setdefault(_stratum_key(game), []).append(index)
    order = []
    for key in sorted(groups):
        group = groups[key].copy()
        rng.shuffle(group)
        order.extend(group)
    rank = {index: position for position, index in enumerate(order)}

    mask_sums = []
    sample_counts = []
    for game in games:
        mask = _as_mask(_game_x(game))
        mask_sums.append(mask.sum(axis=0).astype(float))
        sample_counts.append(len(mask))
    total_samples = sum(sample_counts)
    overall_freq = (sum(mask_sums) / total_samples
                    if total_samples else np.zeros(len(ACTIONS), dtype=float))

    # 按掩码频率贴近整体分布贪心分配，平局时沿用分层打乱顺序，保持切分确定且均衡。
    need = {'validation': n_validation, 'test': n_test}
    selected = {name: [] for name in need}
    selected_sums = {name: np.zeros(len(ACTIONS), dtype=float) for name in need}
    selected_sizes = {name: 0 for name in need}
    available = list(range(n))
    turn = 0
    while need['validation'] or need['test']:
        name = ('validation', 'test')[turn % 2]
        turn += 1
        if need[name] == 0:
            continue
        best = None
        for index in available:
            size = selected_sizes[name] + sample_counts[index]
            diff = (float(np.max(np.abs(
                (selected_sums[name] + mask_sums[index]) / size - overall_freq)))
                if size else 0.0)
            key = (round(diff, 12), rank[index])
            if best is None or key < best[0]:
                best = (key, index)
        index = best[1]
        selected[name].append(index)
        available.remove(index)
        selected_sums[name] += mask_sums[index]
        selected_sizes[name] += sample_counts[index]
        need[name] -= 1

    held_out = set(selected['validation']) | set(selected['test'])
    split = {name: [] for name in ('train', 'validation', 'test')}
    for index, game in enumerate(games):
        if index in selected['test']:
            split['test'].append(game)
        elif index in selected['validation']:
            split['validation'].append(game)
        elif index not in held_out:
            split['train'].append(game)
    return split


def _split_report(split, split_seed, validation_fraction, test_fraction):
    report = {
        'seed': split_seed,
        'validation_fraction': validation_fraction,
        'test_fraction': test_fraction,
    }
    for name in ('train', 'validation', 'test'):
        games = split[name]
        report[name] = {
            'games': len(games),
            'samples': sum(len(game.get('samples', [])) for game in games),
            'game_ids': [game['id'] for game in games],
        }
    return report


def _xy(games):
    samples = [sample for game in games for sample in game.get('samples', [])]
    if not samples:
        return np.zeros((0, SIZES[0]), dtype=np.float32), np.zeros(0, dtype=np.int64)
    return (np.asarray([sample[0] for sample in samples], dtype=np.float32),
            np.asarray([sample[1] for sample in samples]))


def _load_games(path):
    reader = gzip.open if path.suffix == '.gz' else open
    with reader(path, 'rt', encoding='utf8') as stream:
        games = [json.loads(line) for line in stream if line.strip()]
    # 实机采集的记录通常没有 id，必须在切分前按原始局序编号。
    for index, game in enumerate(games):
        game.setdefault('id', index)
    x, labels = _xy(games)
    if len(labels) == 0:
        raise ValueError('缺少训练样本')
    _validate_xy(x, labels)
    return games


def evaluate(x, labels, params):
    x = np.asarray(x)
    labels = np.asarray(labels)
    if len(x) == 0:
        return {'samples': 0, 'loss': None, 'accuracy': None, 'by_legal_actions': {}}
    x, labels = _validate_xy(x, labels)
    _, _, logits = forward(x, params)
    mask = x[:, -len(ACTIONS):] > 0
    probs = _masked_softmax(logits, mask)
    losses = -np.log(probs[np.arange(len(x)), labels].clip(1e-30))
    predicted = logits.argmax(axis=1)
    counts = legal_action_counts(x)
    by_legal_actions = {}
    for count in np.unique(counts):
        selected = counts == count
        by_legal_actions[str(int(count))] = {
            'samples': int(selected.sum()),
            'loss': float(losses[selected].mean()),
            'accuracy': float((predicted[selected] == labels[selected]).mean()),
        }
    return {
        'samples': int(len(x)),
        'loss': float(losses.mean()),
        'accuracy': float((predicted == labels).mean()),
        'by_legal_actions': by_legal_actions,
    }


def evaluate_baselines(x, labels, train_labels):
    x, labels = _validate_xy(x, labels)
    if len(x) == 0:
        raise ValueError('缺少评估样本')
    train_labels = np.asarray(train_labels)
    if (train_labels.ndim != 1 or train_labels.size == 0 or train_labels.dtype.kind not in 'iu'
            or (train_labels < 0).any() or (train_labels >= len(ACTIONS)).any()):
        raise ValueError('训练标签无效')
    counts = legal_action_counts(x).astype(float)
    mask = x[:, -len(ACTIONS):] > 0
    uniform_loss = float(np.log(counts).mean())
    uniform_accuracy = float((1 / counts).mean())

    frequency = np.bincount(train_labels.astype(np.int64), minlength=len(ACTIONS)).astype(float)
    weights = np.where(mask, frequency[None, :], 0.0)
    totals = weights.sum(axis=1, keepdims=True)
    uniform_rows = mask.astype(float) / counts[:, None]
    probs = np.divide(weights, totals, out=uniform_rows.copy(), where=totals > 0)
    chosen = probs[np.arange(len(x)), labels]
    predicted = probs.argmax(axis=1)
    return {
        'uniform_legal': {
            'loss': uniform_loss,
            'accuracy': uniform_accuracy,
            'accuracy_kind': 'expected_random_legal',
        },
        'frequency_legal': {
            'loss': float(-np.log(chosen.clip(1e-30)).mean()),
            'accuracy': float((predicted == labels).mean()),
            'accuracy_kind': 'top1',
        },
    }


def _initial_params(seed):
    rng = np.random.default_rng(seed)
    params = []
    for inputs, outputs in zip(SIZES, SIZES[1:]):
        params.extend([
            rng.normal(0, (2 / inputs) ** .5, (inputs, outputs)).astype('f'),
            np.zeros(outputs, 'f'),
        ])
    return rng, params


def _fit(train_x, train_y, validation_x, validation_y, epochs, seed, grad_clip,
         patience, batch_size, learning_rate, verbose):
    if epochs < 1 or patience < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError('训练参数无效')
    if grad_clip is not None and grad_clip <= 0:
        raise ValueError('梯度裁剪阈值必须为正')
    if len(train_x) == 0:
        raise ValueError('训练集缺少样本')
    if len(validation_x) > 0:
        _validate_xy(validation_x, validation_y)

    rng, params = _initial_params(seed)
    first = [np.zeros_like(param) for param in params]
    second = [np.zeros_like(param) for param in params]
    has_validation = len(validation_x) > 0
    selection_metric = 'validation_ce' if has_validation else 'none'
    best_validation_ce = None
    best_params = None
    best_epoch = 0
    stale = 0
    if has_validation:
        best_validation_ce = float(evaluate(validation_x, validation_y, params)['loss'])
        best_params = [param.copy() for param in params]
    step = 0
    epochs_ran = 0
    early_stopped = False
    clipped_steps = 0

    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(train_x))
        for start in range(0, len(train_x), batch_size):
            batch = order[start:start + batch_size]
            _, grads = gradients(train_x[batch], train_y[batch], params)
            if not all(np.isfinite(grad).all() for grad in grads):
                raise ValueError('训练梯度异常')
            if grad_clip is not None:
                norm = float(np.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads)))
                if norm > grad_clip:
                    clipped_steps += 1
                grads = clip_gradients(grads, grad_clip)
            step += 1
            for i, grad in enumerate(grads):
                first[i] = .9 * first[i] + .1 * grad
                second[i] = .999 * second[i] + .001 * grad ** 2
                scale = learning_rate * (1 - .999 ** step) ** .5 / (1 - .9 ** step)
                params[i] -= scale * first[i] / (np.sqrt(second[i]) + 1e-8)

        epochs_ran = epoch
        validation_ce = None
        if has_validation:
            validation_ce = float(evaluate(validation_x, validation_y, params)['loss'])
            if not np.isfinite(validation_ce):
                raise ValueError('验证损失异常')
            if validation_ce < best_validation_ce:
                best_validation_ce = validation_ce
                best_params = [param.copy() for param in params]
                best_epoch = epoch
                stale = 0
            else:
                stale += 1
            if verbose and (epoch % 10 == 0 or epoch == epochs or stale >= patience):
                train_ce = evaluate(train_x, train_y, params)['loss']
                print(f'epoch={epoch} train_ce={train_ce:.5f} validation_ce={validation_ce:.5f}')
            if stale >= patience:
                early_stopped = True
                break
        else:
            best_epoch = epoch
            if verbose and (epoch % 10 == 0 or epoch == epochs):
                train_ce = evaluate(train_x, train_y, params)['loss']
                print(f'epoch={epoch} train_ce={train_ce:.5f}')

    if has_validation:
        params = best_params
    if not all(np.isfinite(param).all() for param in params):
        raise ValueError('训练参数异常')
    fit = {
        'epochs_ran': epochs_ran,
        'early_stopped': early_stopped,
        'best_epoch': best_epoch,
        'selection_metric': selection_metric,
        'best_validation_ce': best_validation_ce,
        'clipped_steps': clipped_steps,
    }
    return params, fit


def _save_params(params, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix='.npz', delete=False) as file:
        tmp = Path(file.name)
    try:
        np.savez_compressed(tmp, actions=ACTIONS, **{f'p{i}': p for i, p in enumerate(params)})
        load(tmp)
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)


def train(path, output, epochs, *, seed=DEFAULT_SEED, grad_clip=DEFAULT_GRAD_CLIP,
          split_seed=DEFAULT_SPLIT_SEED,
          validation_fraction=DEFAULT_VALIDATION_FRACTION,
          test_fraction=DEFAULT_TEST_FRACTION,
          patience=DEFAULT_PATIENCE, batch_size=DEFAULT_BATCH_SIZE,
          learning_rate=DEFAULT_LEARNING_RATE, verbose=True):
    path = Path(path)
    output = Path(output)
    if epochs < 1 or path.resolve() == output.resolve():
        raise ValueError('训练轮数必须为正，权重和数据需分开保存')
    games = _load_games(path)
    split = split_games(games, split_seed, validation_fraction, test_fraction)
    split_report = _split_report(split, split_seed, validation_fraction, test_fraction)
    train_x, train_y = _xy(split['train'])
    validation_x, validation_y = _xy(split['validation'])
    test_x, test_y = _xy(split['test'])
    if verbose:
        print('games', len(games), 'samples', len(train_x) + len(validation_x) + len(test_x),
              'parameters', 96 * (SIZES[0] + 1) + 64 * 97 + len(ACTIONS) * 65)

    params, fit = _fit(train_x, train_y, validation_x, validation_y, epochs, seed,
                       grad_clip, patience, batch_size, learning_rate, verbose)
    validation = evaluate(validation_x, validation_y, params) if len(validation_x) else None
    test = evaluate(test_x, test_y, params) if len(test_x) else None
    generalization_available = validation is not None and test is not None
    baselines = (evaluate_baselines(test_x, test_y, train_y)
                 if generalization_available else None)
    _save_params(params, output)
    return {
        'seed': seed,
        'generalization_available': generalization_available,
        'split': split_report,
        'fit': fit,
        'validation': validation,
        'test': test,
        'baselines': baselines,
    }


def _metric_summary(values):
    array = np.asarray(values, dtype=float)
    return {'mean': float(array.mean()), 'std': float(array.std(ddof=0))}


def _summarize_metric(entries, name):
    metrics = [entry[name] for entry in entries]
    if not metrics or any(metric is None for metric in metrics):
        return None
    result = {
        'loss': _metric_summary([metric['loss'] for metric in metrics]),
        'accuracy': _metric_summary([metric['accuracy'] for metric in metrics]),
    }
    keys = sorted(set().union(*(metric['by_legal_actions'] for metric in metrics)), key=int)
    by_legal_actions = {}
    for key in keys:
        values = [metric['by_legal_actions'][key] for metric in metrics]
        by_legal_actions[key] = {
            'samples': values[0]['samples'],
            'loss': _metric_summary([value['loss'] for value in values]),
            'accuracy': _metric_summary([value['accuracy'] for value in values]),
        }
    result['by_legal_actions'] = by_legal_actions
    return result


def evaluate_protocol(path, epochs, seeds=DEFAULT_SEEDS, *, patience=DEFAULT_PATIENCE,
                      grad_clip=DEFAULT_GRAD_CLIP, split_seed=DEFAULT_SPLIT_SEED,
                      validation_fraction=DEFAULT_VALIDATION_FRACTION,
                      test_fraction=DEFAULT_TEST_FRACTION,
                      batch_size=DEFAULT_BATCH_SIZE,
                      learning_rate=DEFAULT_LEARNING_RATE, verbose=True):
    path = Path(path)
    if epochs < 1:
        raise ValueError('训练轮数必须为正')
    games = _load_games(path)
    split = split_games(games, split_seed, validation_fraction, test_fraction)
    split_report = _split_report(split, split_seed, validation_fraction, test_fraction)
    train_x, train_y = _xy(split['train'])
    validation_x, validation_y = _xy(split['validation'])
    test_x, test_y = _xy(split['test'])
    if len(train_x) == 0:
        raise ValueError('训练集缺少样本')
    seeds = [int(seed) for seed in seeds]
    if not seeds:
        raise ValueError('至少需要一个训练种子')
    generalization_available = len(validation_x) > 0 and len(test_x) > 0
    baselines = (evaluate_baselines(test_x, test_y, train_y)
                 if generalization_available else None)
    entries = []
    for seed in seeds:
        params, fit = _fit(train_x, train_y, validation_x, validation_y, epochs, seed,
                           grad_clip, patience, batch_size, learning_rate, verbose)
        validation = evaluate(validation_x, validation_y, params) if len(validation_x) else None
        test = evaluate(test_x, test_y, params) if len(test_x) else None
        entries.append({
            'seed': seed,
            'fit': fit,
            'split': split_report,
            'validation': validation,
            'test': test,
        })
    return {
        'generalization_available': generalization_available,
        'protocol': {
            'epochs': epochs,
            'seeds': seeds,
            'split_seed': split_seed,
            'validation_fraction': validation_fraction,
            'test_fraction': test_fraction,
            'patience': patience,
            'grad_clip': grad_clip,
            'selection_metric': 'validation_ce' if len(validation_x) else 'none',
            'test_used_for_selection': False,
        },
        'split': split_report,
        'baselines': baselines,
        'seeds': entries,
        'summary': {
            'count': len(entries),
            'std_ddof': 0,
            'test': _summarize_metric(entries, 'test'),
            'validation': _summarize_metric(entries, 'validation'),
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('samples', type=Path)
    parser.add_argument('--output', type=model_path, default=DEFAULT_WEIGHTS)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED)
    parser.add_argument('--split-seed', type=int, default=DEFAULT_SPLIT_SEED)
    parser.add_argument('--validation-fraction', type=float, default=DEFAULT_VALIDATION_FRACTION)
    parser.add_argument('--test-fraction', type=float, default=DEFAULT_TEST_FRACTION)
    parser.add_argument('--patience', type=int, default=DEFAULT_PATIENCE)
    parser.add_argument('--grad-clip', type=float, default=DEFAULT_GRAD_CLIP)
    parser.add_argument('--protocol', action='store_true', help='用五个种子评估固定切分')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args(argv)
    options = dict(
        split_seed=args.split_seed,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        patience=args.patience,
        grad_clip=args.grad_clip,
        verbose=not args.quiet,
    )
    if args.protocol:
        seeds = range(args.seed, args.seed + PROTOCOL_RUNS)
        report = evaluate_protocol(args.samples, args.epochs, seeds=seeds, **options)
    else:
        report = train(args.samples, args.output, args.epochs, seed=args.seed, **options)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
