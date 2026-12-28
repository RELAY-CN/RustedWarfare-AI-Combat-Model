"""小型掩码策略。NumPy CPU 训练和推理共用前向传播。"""
import argparse
import json
import gzip
from tempfile import NamedTemporaryFile
from pathlib import Path

import numpy as np
from commander import ACTIONS, ROLES

SIZES = (len(ROLES) + 19 + len(ACTIONS), 96, 64, len(ACTIONS))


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
        if w.shape != (inputs, outputs) or b.shape != (outputs,) or not all(np.isfinite(t).all() for t in (w,b)):
            raise ValueError('权重形状或数值无效')

    def policy(features, mask):
        if not any(mask) or list(features[-len(ACTIONS):]) != list(mask):
            raise ValueError('动作掩码无效')
        _, _, logits = forward(np.asarray(features, dtype=np.float32), params)
        return ACTIONS[int(logits.argmax())]

    return policy


def gradients(x, labels, params):
    h1, h2, logits = forward(x, params)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    correct = (np.arange(len(x)), labels)
    loss = -np.log(probs[correct].clip(1e-30)).mean()
    probs[correct] -= 1
    delta = probs / len(x)
    d2 = (delta @ params[4].T) * (h2 > 0)
    d1 = (d2 @ params[2].T) * (h1 > 0)
    return float(loss), [x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ delta, delta.sum(0)]


def train(path, output, epochs):
    if epochs < 1 or path.resolve() == output.resolve():
        raise ValueError('训练轮数必须为正，权重和数据需分开保存')
    reader = gzip.open if path.suffix == '.gz' else open
    with reader(path, 'rt', encoding='utf8') as stream:
        games = [json.loads(line) for line in stream]
    if not any(game['samples'] for game in games):
        raise ValueError('缺少训练样本')
    x, labels = zip(*(sample for game in games for sample in game['samples']))
    x, labels = np.asarray(x, dtype=np.float32), np.asarray(labels)
    if (x.shape != (len(labels), SIZES[0]) or not np.isfinite(x).all()
            or labels.ndim != 1 or labels.dtype.kind not in 'iu'
            or (labels < 0).any() or (labels >= len(ACTIONS)).any()
            or not np.isin(x[:, -len(ACTIONS):], [0, 1]).all()
            or not (x[np.arange(len(x)), -len(ACTIONS)+labels] == 1).all()):
        raise ValueError('样本状态或标签无效')
    rng = np.random.default_rng(42)
    params = []
    for inputs, outputs in zip(SIZES, SIZES[1:]):
        params.extend([rng.normal(0, (2/inputs)**.5, (inputs, outputs)).astype('f'), np.zeros(outputs, 'f')])
    print('games',len(games),'samples',len(x),'parameters',sum(t.size for t in params))
    first = [np.zeros_like(t) for t in params]
    second = [np.zeros_like(t) for t in params]
    step = 0
    for epoch in range(epochs + 1):
        if epoch % 20 == 0 or epoch == epochs:
            loss, _ = gradients(x, labels, params)
            predicted = forward(x, params)[2].argmax(1)
            print(f'epoch={epoch} train_ce={loss:.5f} train_accuracy={(predicted==labels).mean():.4f}')
        if epoch == epochs:
            break
        order = rng.permutation(len(x))
        for start in range(0, len(x), 128):
            batch = order[start:start+128]
            _, grads = gradients(x[batch], labels[batch], params)
            step += 1
            # Adam 的一、二阶矩按批更新，初期做偏差修正。
            for i, grad in enumerate(grads):
                first[i] = .9*first[i] + .1*grad
                second[i] = .999*second[i] + .001*grad**2
                scale = .003 * (1-.999**step)**.5 / (1-.9**step)
                params[i] -= scale * first[i] / (np.sqrt(second[i]) + 1e-8)
    if not np.isfinite(loss):
        raise ValueError('训练损失异常')
    # 每次训练独立写入，校验通过后才替换推理进程读取的权重。
    with NamedTemporaryFile(dir=output.parent, suffix='.npz', delete=False) as file:
        tmp = Path(file.name)
    try:
        np.savez_compressed(tmp, actions=ACTIONS, **{f'p{i}': p for i, p in enumerate(params)})
        load(tmp)
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('samples', type=Path)
    parser.add_argument('--output', type=Path, default=Path('policy.npz'))
    parser.add_argument('--epochs', type=int, default=100)
    args = parser.parse_args()
    train(args.samples, args.output, args.epochs)
