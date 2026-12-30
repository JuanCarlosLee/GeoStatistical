"""Tutorial: post-processing of finished realizations on a small made-up grid (docs/TUTORIAL.md, part 1).

40 x 30 columns of 50 m, 40 layers of 2 m, three geological structures and three wells. No compiler and no GPU are
needed. Run time: about one minute.

usage: python example/tutorial.py [--realizations 20] [--out example/out]
"""
import argparse
import csv
import os
import time

import numpy as np
from scipy.stats import norm

from tutorial_data import PROPERTY, ROOT, WELLS, make_data, pfpost

# correlogram of the shale volume of the realizations, as it was set in the simulation
CORRELOGRAM = dict(range_h=PROPERTY[0], range_v=PROPERTY[1], nugget=PROPERTY[2], model='spherical')


class LinearLogit:
    """An own dependence model: linear regression of logit(Vsh) on porosity for each structure and facies."""

    def fit(self, phi, facies, structure, vsh):
        self.models = {}
        for s, c in set(zip(structure, facies)):
            k = (structure == s) & (facies == c)
            y = np.log(vsh[k] / (1 - vsh[k]))
            line = np.polyfit(phi[k], y, 1)
            self.models[s, c] = line, np.std(y - np.polyval(line, phi[k]), ddof=2)

    def quantiles(self, phi, facies, structure, tau):
        q = np.empty((len(phi), len(tau)))
        for (s, c), (line, sd) in self.models.items():
            k = (structure == s) & (facies == c)
            y = np.polyval(line, phi[k])[:, None] + sd * norm.ppf(tau)
            q[k] = 1 / (1 + np.exp(-y))
        return q


def energy_score(phi, vsh, true_phi, true_vsh, sd_phi, sd_vsh):
    """mean energy score of porosity and shale volume, both divided by their standard deviation; phi, vsh have the shape
    (realizations, cells)."""
    X = np.stack([phi / sd_phi, vsh / sd_vsh], -1)
    y = np.stack([true_phi / sd_phi, true_vsh / sd_vsh], -1)
    error = np.linalg.norm(X - y, axis=-1).mean(0)
    spread = np.linalg.norm(X[:, None] - X[None], axis=-1).mean((0, 1))
    return float((error - 0.5 * spread).mean())


def main():
    ap = argparse.ArgumentParser(description='Tutorial of the framework (docs/TUTORIAL.md, part 1).')
    ap.add_argument('--realizations', type=int, default=20)
    ap.add_argument('--out', default=os.path.join(ROOT, 'example', 'out'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out = os.path.relpath(a.out)
    start = time.time()

    print('1. data')
    D = make_data(a.realizations)
    x, y, z, structure, hard = (D[k] for k in ('x', 'y', 'z', 'structure', 'hard'))
    R = D['realizations']
    print(f'   {z.size} cells {z.shape}, {len(hard["index"])} hard cells in {len(WELLS)} wells, {len(R)} realizations')

    print('\n2. one realization with LinG-struct (tails of the histograms as in the realizations)')
    pf = pfpost.Framework(x, y, z, hard, structure=structure, estimator='LinG-struct', config=dict(tail=0.05))
    pf.apply(R[0]['facies'], R[0]['phi'], R[0]['vsh'], **CORRELOGRAM)
    pf.print_report()

    print('\n3. configuration of the KDE model by cross-validation over blocks of eight cells (16 m)')
    hard['fold'] = pfpost.block_folds(hard['well'], z.ravel()[hard['index']], block=8, folds=5)
    for inputs in ('depth', 'structure'):
        kde = pfpost.Framework(x, y, z, hard, structure=structure, estimator='KDE', inputs=inputs, config='cv')
        best, worst = kde.cv[0][1], kde.cv[-1][1]
        print(f'   third input {inputs}: {kde.config}, CRPS {best:.4f} (worst candidate {worst:.4f})')

    print('\n4. other models, scored against the truth at 3000 cells (lower is better)')
    models = {'LinG-struct': dict(estimator='LinG-struct', config=dict(tail=0.05)),
              'KDE, depth': dict(estimator='KDE', inputs='depth', config='cv'),
              'KDE, structure': dict(estimator='KDE', inputs='structure', config='cv'),
              'own model (LinearLogit)': dict(estimator=LinearLogit(), inputs='structure')}
    away = np.setdiff1d(np.arange(z.size), hard['index'])
    cells = np.sort(np.random.default_rng(0).choice(away, 3000, replace=False))
    phi = np.stack([r['phi'].ravel()[cells] for r in R])
    truth = [D['truth'][k].ravel()[cells] for k in ('phi', 'vsh')]
    sd = np.nanstd(hard['phi']), np.std(hard['vsh'])
    reference = energy_score(phi, np.stack([r['vsh'].ravel()[cells] for r in R]), *truth, *sd)
    print(f'   {"independent simulation":26s} {reference:.4f}')
    result = {}
    for name, options in models.items():
        t = time.time()
        pf = pfpost.Framework(x, y, z, hard, structure=structure, **options)
        V = np.stack([pf.apply(r['facies'], r['phi'], r['vsh'], table=(100, 200), **CORRELOGRAM) for r in R])
        score = energy_score(phi, V.reshape(len(R), -1)[:, cells], *truth, *sd)
        seconds = (time.time() - t) / len(R)
        print(f'   {name:26s} {score:.4f} ({100 * (score / reference - 1):+.1f} %), {seconds:.1f} s per realization')
        result[name] = V

    print(f'\n5. P10, P50 and P90 of shale volume over {len(R)} realizations: {out}/quantiles.npz')
    p10, p50, p90 = np.quantile(result['LinG-struct'], [0.1, 0.5, 0.9], axis=0).astype(np.float32)
    np.savez_compressed(f'{a.out}/quantiles.npz', p10=p10, p50=p50, p90=p90)

    print('\n6. files for the command line, and step 2 from the command line')
    write_files(a.out, x, y, z, structure, hard, R[0])
    print(f'   python -m pfpost --grid {out}/grid.npz --hard {out}/hard.csv --realization {out}/r01.npz '
          f'--out {out}/cli --range-h {PROPERTY[0]:g} --range-v {PROPERTY[1]:g} --nugget {PROPERTY[2]:g} '
          '--model spherical --config \'{"tail": 0.05}\'')

    try:
        draw_figure(D, result['LinG-struct'][0], f'{a.out}/tutorial.png')
        print(f'\n7. figure: {out}/tutorial.png')
    except ImportError:
        print('\n7. figure skipped (matplotlib is not installed)')
    print(f'finished in {time.time() - start:.0f} s')


def write_files(folder, x, y, z, structure, hard, realization):
    np.savez_compressed(f'{folder}/grid.npz', x=x, y=y, z=z, structure=structure)
    np.savez_compressed(f'{folder}/r01.npz', **realization)
    k, j, i = np.unravel_index(hard['index'], z.shape)
    phi = ['' if np.isnan(v) else f'{v:.5f}' for v in hard['phi']]
    vsh = [f'{v:.5f}' for v in hard['vsh']]
    with open(f'{folder}/hard.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['i', 'j', 'k', 'well', 'facies', 'phi', 'vsh'])
        w.writerows(zip(i, j, k, hard['well'], hard['facies'], phi, vsh))


def draw_figure(D, V, path):
    """section through the second well, and porosity against shale volume in the sand of each structure."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    R, hard, structure, row = D['realizations'][0], D['hard'], D['structure'], WELLS['W2'][1]
    fig, ax = plt.subplots(2, 3, figsize=(11, 6), constrained_layout=True)
    sections = [('Porosity', R['phi'], 'viridis', 0.04, 0.30), ('Shale volume, independent', R['vsh'], 'cividis', 0, 1),
                ('Shale volume, post-processed', V, 'cividis', 0, 1)]
    extent = [0, D['x'].max() + D['x'].min(), V.shape[0], 0]
    for axis, (title, v, cmap, low, high) in zip(ax[0], sections):
        image = axis.imshow(v[:, row], aspect='auto', extent=extent, cmap=cmap, vmin=low, vmax=high)
        axis.set(title=title, xlabel='x (m)', ylabel='Layer')
        fig.colorbar(image, ax=axis, shrink=0.8)
    for axis, s in zip(ax[1], (1, 2, 3)):
        k = np.nonzero(((structure == s) & (R['facies'] == 1)).ravel())[0]
        k = np.random.default_rng(0).choice(k, min(600, len(k)), replace=False)
        phi = R['phi'].ravel()[k]
        axis.scatter(phi, R['vsh'].ravel()[k], s=5, c='0.75', label='independent')
        axis.scatter(phi, V.ravel()[k], s=5, c='#2a6fbb', label='post-processed')
        m = (structure.ravel()[hard['index']] == s) & (hard['facies'] == 1)
        axis.scatter(hard['phi'][m], hard['vsh'][m], s=22, facecolor='none', edgecolor='#c8472b', label='hard cells')
        axis.set(title=f'Structure {s}, sand', xlabel='Porosity', ylabel='Shale volume')
    ax[1, 0].legend(fontsize=8, loc='upper right')
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    main()
