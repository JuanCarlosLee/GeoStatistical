"""Command line of the framework: python -m pfpost --help"""
import argparse
import csv
import json
import os

import numpy as np

from .estimators import ESTIMATORS
from .framework import MODELS, Framework, block_folds


def read_hard(path, shape):
    """Hard cells from a CSV file with a header: index, or i, j, k (zero-based; i along x, j along y, k layer); facies;
    phi (empty: missing); vsh; optionally fold, or well (used to form the folds of the cross-validation)."""
    with open(path, newline='') as f:
        rows = list(csv.DictReader(f))

    def column(name):
        return np.array([float(r[name]) if r[name].strip() else np.nan for r in rows])

    if 'index' in rows[0]:
        index = column('index').astype(int)
    else:
        index = np.ravel_multi_index(tuple(column(k).astype(int) for k in 'kji'), shape)
    hard = dict(index=index, facies=column('facies').astype(int), phi=column('phi'), vsh=column('vsh'))
    if 'fold' in rows[0]:
        hard['fold'] = column('fold').astype(int)
    if 'well' in rows[0]:
        hard['well'] = np.array([r['well'] for r in rows])
    return hard


def main(argv=None):
    ap = argparse.ArgumentParser(prog='python -m pfpost', description='Post-processing of finished realizations with a '
                                 'dependence model that is fitted on the hard cells. Guide: docs/USER_GUIDE.md')
    add = ap.add_argument
    add('--grid', required=True, help='npz file: x, y, z (cell centres), optionally structure, active')
    add('--hard', required=True, help='CSV file: index or i,j,k; facies; phi; vsh; optionally fold or well')
    add('--realization', required=True, nargs='+', help='npz files: facies, phi, vsh')
    add('--out', required=True, help='folder of the results: <name>_<estimator>.npz (vsh) and _report.csv')
    add('--estimator', default='LinG-struct', choices=list(ESTIMATORS))
    add('--inputs', default='depth', choices=['depth', 'structure', 'both'],
        help='third input besides porosity and facies')
    add('--config', help='configuration as JSON text, or cv for the choice by cross-validation')
    add('--block', type=int, default=10, help='cells per block of the folds formed from the column well')
    add('--range-h', type=float, nargs='+', required=True, help='horizontal range, or major and minor range')
    add('--range-v', type=float, required=True, help='vertical range')
    add('--nugget', type=float, required=True, help='nugget as a fraction of the sill')
    add('--azimuth', type=float, default=0.0, help='major direction, degrees clockwise from the y axis')
    add('--model', default='exponential', choices=list(MODELS))
    add('--table', type=int, nargs=2, metavar=('N_PHI', 'N_THIRD'), help='tabulated quantiles, for example 100 200')
    a = ap.parse_args(argv)

    grid = np.load(a.grid)
    hard = read_hard(a.hard, grid['z'].shape)
    config = a.config if a.config in (None, 'cv') else json.loads(a.config)
    if config == 'cv' and 'fold' not in hard:
        if 'well' not in hard:
            ap.error('--config cv needs the column fold or well in the file of the hard cells')
        hard['fold'] = block_folds(hard['well'], grid['z'].ravel()[hard['index']], a.block)
    structure = grid['structure'] if 'structure' in grid else None
    inputs = ['depth', 'structure'] if a.inputs == 'both' else a.inputs
    pf = Framework(grid['x'], grid['y'], grid['z'], hard, structure, a.estimator, config, inputs)
    print(f'estimator {a.estimator}, configuration {pf.config}')
    os.makedirs(a.out, exist_ok=True)
    for path in a.realization:
        R = np.load(path)
        V = pf.apply(R['facies'], R['phi'], R['vsh'], range_h=a.range_h if len(a.range_h) > 1 else a.range_h[0],
                     range_v=a.range_v, nugget=a.nugget, azimuth=a.azimuth, model=a.model,
                     active=grid['active'] if 'active' in grid else None, table=a.table)
        name = os.path.join(a.out, os.path.splitext(os.path.basename(path))[0] + '_' + a.estimator)
        np.savez_compressed(name + '.npz', vsh=V.astype(np.float32))
        with open(name + '_report.csv', 'w', newline='') as f:
            w = csv.DictWriter(f, pf.report[0].keys())
            w.writeheader()
            w.writerows(pf.report)
        print(name + '.npz')
        pf.print_report()


if __name__ == '__main__':
    main()
