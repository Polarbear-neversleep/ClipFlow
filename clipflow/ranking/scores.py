"""Cache frozen DCNv2 and HyFormer scores on the seven development days."""
import json
import sys
import numpy as np
from experiments.kr27k.p11_eval import Q, SEEDS, VA, HOLD, slab, setup, params, infer, prepare, arrays, blend, p
from experiments.kr27k.p11 import attribution, load, take

OUT = Q.parent / 'p12'
assert VA + HOLD == list(range(19110, 19117))


def source_codes(day, seed, data):
    if 'source' in data:
        return data['source']
    with np.load(Q / f'dcn_{seed}_{day}.npz') as cache:
        index = cache['idx']
    previous = attribution(load(day, seed), day)
    hot, rule, itemcf, transition = [data['r'][:, :, col] <= 100 for col in range(4)]
    new = np.where(hot | ((data['r'][:, :, 1] > 90) & rule),
                   np.where(rule, np.where(data['r'][:, :, 1] <= 90, 0, 1), 2),
                   2 + itemcf.astype(int) + 2 * transition)
    return np.where(index < 100, take(previous, index.clip(max=99)), new)


def cache_scores(seed):
    assert seed in SEEDS
    OUT.mkdir(exist_ok=True)
    setup()
    ranker, mean, scale = params('dcn', seed, 'frozen')
    refs = json.loads((Q / 'blend.json').read_text())['dcn']
    for day in VA + HOLD:
        data = slab('dcn', seed, day)
        fine = infer(ranker, prepare(arrays(data, mean, scale), 'frozen'))
        coarse = data['extra'][..., 0]
        outside = data['extra'][..., 3].astype(bool)
        source = source_codes(day, seed, data)
        order = np.argsort(-blend(fine, coarse), kind='stable')
        metrics = p.metrics(data['y'], data['size'], order)
        if day in VA:
            ref = next(row['blend'] for row in refs if row['day'] == day and row['seed'] == seed)
        else:
            ref = json.loads((Q / f'result_dcn_{seed}_{day}.json').read_text())['arms']['blend']['metrics']
        delta = np.abs(metrics.mean(0) - ref).max()
        print(seed, day, 'baseline error', delta)
        assert delta < 1e-5 and source.max() <= 5
        np.savez(OUT / f'{day}_{seed}.npz', fine=fine, coarse=coarse, outside=outside,
                 source=source.astype('i1'), history=data['x'][:, 0, 16:18], user=data['u'],
                 truth=data['y'], size=data['size'], error=delta)


if __name__ == '__main__':
    cache_scores(int(sys.argv[1]))
