"""Synthetic test: comparison of the methods on truths that are known in every cell.

For each truth (truth.py), the values at the virtual wells are the hard cells. The emulator of the modeling software
(emulator.py) makes finished realizations for every scenario: independent simulation (SGS) and collocated cosimulation
in both directions (CoSGS, CoSGS-rev). The framework is applied to the independent realizations with several
dependence models (PF-...). All methods are scored at sampled cells away from the wells (score.py).

usage: python synthetic/run.py [--generators T2 T1 T0] [--seeds 1 2] [--models PF-LinG-struct PF-KDE ...]
                               [--workers 2] [--settings synthetic/settings.toml] [--out synthetic/out]

Names of the models: PF-<estimator> has depth as third input, PF-<estimator>-struct the geological structure, and
PF-<estimator>-both the two together (QRF, MDN, Flow, TabPFN). A run that was stopped continues with the missing truths.
"""
import argparse
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')  # one core per worker

import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pfpost  # noqa: E402
from synthetic import case, emulator, score, truth  # noqa: E402

MODELS = ['PF-LinG-struct', 'PF-LinG', 'PF-KDE', 'PF-KDE-struct', 'PF-QRF', 'PF-QRF-struct']
NEURAL = ('MDN', 'Flow', 'TabPFN')  # default configuration unless --cv-all is given


def parse_model(name):
    """estimator and third input of a model name."""
    estimator = name.removeprefix('PF-')
    if estimator == 'LinG-struct':
        return estimator, 'structure'
    for suffix, inputs in (('-struct', 'structure'), ('-both', ['depth', 'structure'])):
        if estimator.endswith(suffix):
            return estimator.removesuffix(suffix), inputs
    return estimator, 'depth'


def choose_configurations(models, data, cv_all=False):
    """configuration of each model by cross-validation on the made-up well data (blocks of eight cells, five folds)."""
    fold, out = pfpost.block_folds(data['well'], data['depth'], block=8), {}
    for name in models:
        estimator, inputs = parse_model(name)
        if len(pfpost.ESTIMATORS[estimator].candidates) == 1 or (estimator in NEURAL and not cv_all):
            out[name] = pfpost.ESTIMATORS[estimator].default
            continue
        columns = [np.asarray(data[v], float) for v in ([inputs] if isinstance(inputs, str) else inputs)]
        third = columns[0] if len(columns) == 1 else np.stack(columns, 1)
        ranking = pfpost.cross_validate(estimator, data['phi'], data['facies'], third, data['vsh'], fold)
        out[name], loss = ranking[0]
        print(f'  {name}: {out[name]}, CRPS {loss:.4f} (worst candidate {ranking[-1][1]:.4f})', flush=True)
    return out


def one_truth(generator, seed, configurations, settings):
    """scores of all methods for one truth."""
    start = time.time()
    warnings.filterwarnings('ignore', message='LinG-struct: classes')  # some truths have few hard cells in a class
    grid = case.make_grid(settings)
    statistics = truth.calibrate(case.made_up_well_data(settings, grid))
    T = truth.generate(generator, seed, grid, statistics, settings)
    hard = case.hard_cells(settings, grid, {name: T[name] for name in ('facies', 'phi', 'vsh')})
    hard = {k: v.astype(float) if k in ('phi', 'vsh') else v for k, v in hard.items()}

    # sampled cells, their distance to the nearest well, and the classes (structure x facies)
    away = np.setdiff1d(np.nonzero(grid['active'].ravel())[0], hard['index'])
    cells = np.random.default_rng(10 ** 6 + seed).choice(away, settings['score']['cells'], replace=False)
    k, j, i = np.unravel_index(cells, grid['z'].shape)
    distance = np.min([np.hypot(i - a, j - b) for a, b in settings['wells'].values()], axis=0) * grid['dx']
    group = np.digitize(distance, settings['score']['distance'])
    groups = [group == n for n in range(len(settings['score']['distance']) + 1)]
    classes = [10 * s + c for s in range(1, len(grid['layers']) + 1) for c in (truth.SAND, truth.SHALE)]

    models = {}
    for name, config in configurations.items():
        estimator, inputs = parse_model(name)
        models[name] = pfpost.Framework(grid['x'], grid['y'], grid['z'], hard, grid['structure'], estimator, config,
                                        inputs)
    r = settings['realizations']
    scenarios = [(range_h, nugget) for range_h in r['range_h'] for nugget in r['nugget']]
    values, labels = {name: ([], []) for name in ['SGS', 'CoSGS', 'CoSGS-rev', *models]}, []  # porosity, shale volume
    for s, (range_h, nugget) in enumerate(scenarios):
        for m in range(r['number']):
            R = emulator.realize(grid, hard, range_h, nugget, 7919 * seed + r['number'] * s + m, r['range_v'],
                                 r['range_v_facies'])
            at = {name: v.ravel()[cells].astype(float) for name, v in R.items()}
            pairs = {'SGS': (at['phi'], at['vsh']), 'CoSGS': (at['phi'], at['vsh_cosgs']),
                     'CoSGS-rev': (at['phi_cosgs'], at['vsh'])}
            for name, model in models.items():
                V = model.apply(R['facies'], R['phi'], R['vsh'], range_h, nugget, r['range_v'], active=grid['active'],
                                cells=cells)
                pairs[name] = at['phi'], V.ravel()[cells]
            for name, pair in pairs.items():
                for v, store in zip(pair, values[name]):
                    store.append(v)
            labels.append(10 * grid['structure'][k] + R['facies'].ravel()[cells])

    # correlation of the hard cells in each class, which the cosimulation specifies, and energy scores
    label_hard, out = 10 * hard['structure'] + hard['facies'], {}
    specified = score.class_correlation(hard['phi'], hard['vsh'], label_hard, classes)
    true = [T[name].ravel()[cells].astype(float) for name in ('phi', 'vsh')]
    for name, (phi, vsh) in values.items():
        es = score.energy_score(np.stack(phi), np.stack(vsh), *true, hard['phi'].std(), hard['vsh'].std())
        by_distance = [float(es[g].mean()) if g.any() else np.nan for g in groups]
        out[name] = dict(score=float(es.mean()), by_distance=by_distance,
                         correlation=score.mean_class_correlation(phi, vsh, labels, classes).tolist())
    return dict(generator=generator, seed=seed, configurations=configurations, settings=settings, methods=out,
                specified=specified.tolist(), seconds=time.time() - start)


def main():
    ap = argparse.ArgumentParser(description='Synthetic test of the framework (docs/TUTORIAL.md, part 2).')
    ap.add_argument('--generators', nargs='+', default=['T2', 'T1', 'T0'], choices=list(truth.GENERATORS))
    ap.add_argument('--seeds', nargs='+', type=int, default=[1, 2], help='one truth per generator and seed')
    ap.add_argument('--models', nargs='+', default=MODELS)
    ap.add_argument('--cv-all', action='store_true', help='cross-validation also for MDN, Flow and TabPFN')
    ap.add_argument('--workers', type=int, default=min(4, os.cpu_count()), help='number of truths at the same time')
    ap.add_argument('--settings', default=case.SETTINGS)
    ap.add_argument('--out', default=os.path.join(ROOT, 'synthetic', 'out'))
    a = ap.parse_args()
    start, settings = time.time(), case.read_settings(a.settings)
    os.makedirs(a.out, exist_ok=True)
    emulator.library()  # compiled once, before the workers start

    grid = case.make_grid(settings)
    data = case.made_up_well_data(settings, grid)
    print(f'grid {grid["z"].shape}, {len(data["index"])} hard cells in {len(settings["wells"])} virtual wells')
    print('configurations selected by cross-validation:')
    configurations = choose_configurations(a.models, data, a.cv_all)

    results, jobs = {}, {}
    with ProcessPoolExecutor(a.workers, mp_context=get_context('spawn')) as pool:
        for generator in a.generators:
            for seed in a.seeds:
                path = os.path.join(a.out, f'{generator}_{seed}.json')
                if os.path.exists(path):
                    with open(path) as f:
                        old = json.load(f)
                    if (old['configurations'], old['settings']) == (configurations, settings):
                        results[generator, seed] = old
                        continue
                jobs[generator, seed] = path, pool.submit(one_truth, generator, seed, configurations, settings)
        for (generator, seed), (path, job) in jobs.items():
            results[generator, seed] = job.result()
            with open(path, 'w') as f:
                json.dump(results[generator, seed], f, indent=1)
            print(f'{generator}, seed {seed}: {results[generator, seed]["seconds"]:.0f} s', flush=True)

    text = []
    for generator in a.generators:
        summary = score.compare([results[generator, seed] for seed in a.seeds])
        text.append(f'\n{generator} ({truth.GENERATORS[generator]}), {len(a.seeds)} truth(s), differences from CoSGS\n'
                    + score.table(summary, len(a.seeds), settings['score']['distance']))
        with open(os.path.join(a.out, f'summary_{generator}.json'), 'w') as f:
            json.dump(summary, f, indent=1)
    print('\n'.join(text))
    with open(os.path.join(a.out, 'table.txt'), 'w') as f:
        f.write('\n'.join(text).lstrip() + '\n')
    print(f'\nfinished in {time.time() - start:.0f} s, results in {os.path.relpath(a.out)}')


if __name__ == '__main__':
    main()
