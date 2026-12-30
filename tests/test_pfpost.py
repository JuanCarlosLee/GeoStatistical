"""Tests of the framework and of the synthetic test: python tests/test_pfpost.py, or pytest.

About two minutes on one CPU core, without GPU. The tests of the emulator need a C compiler. With --all, MDN, Flow and
TabPFN are tested as well (packages of requirements-neural.txt and the weights of TabPFN v2; about ten minutes).
"""
import csv
import io
import os
import sys
import tempfile
import time
import warnings
from contextlib import redirect_stdout
from itertools import product

import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'example')]
warnings.filterwarnings('ignore', message='LinG-struct: classes')
import pfpost  # noqa: E402
import tutorial  # noqa: E402
from pfpost.__main__ import main as command_line  # noqa: E402
from pfpost.numerics import cdf, crps, logit, quantile, sigmoid  # noqa: E402
from synthetic import case, emulator, score, truth  # noqa: E402

NEURAL = ['MDN', 'Flow', 'TabPFN']
ESTIMATORS = [name for name in pfpost.ESTIMATORS if name not in NEURAL or '--all' in sys.argv]
CORRELOGRAM = dict(range_h=600.0, range_v=12.0, nugget=0.2, model='spherical')
DATA = tutorial.make_data(2)  # grid, hard cells and two realizations of the tutorial
GRID = DATA['x'], DATA['y'], DATA['z']


def realization(n=0):
    R = DATA['realizations'][n]
    return R['facies'], R['phi'], R['vsh']


# -------------------------------------------------------------------------------------------------------- framework


def test_four_steps():
    """Framework.apply equals a direct implementation of the four steps for one class."""
    facies, phi, vsh = realization()
    hard, z = DATA['hard'], DATA['z']
    model = pfpost.ESTIMATORS['KDE'](mult=1.0, third=True)
    model.fit(hard['phi'], hard['facies'], z.ravel()[hard['index']], hard['vsh'])
    pf = pfpost.Framework(*GRID, hard, DATA['structure'], 'KDE', dict(mult=1.0, third=True))
    V = pf.apply(facies, phi, vsh, **CORRELOGRAM)

    k = np.nonzero(((DATA['structure'] == 2) & (facies == 1)).ravel())[0]
    d = np.isin(hard['index'], k)
    values, at = np.sort(vsh.ravel()[k]), hard['index'][d]
    rank = np.searchsorted(values, vsh.ravel()[k], side='left')
    y0 = norm.ppf((rank + 1) / (len(k) + 1))  # step 1; the simulated values have no ties
    F_model = cdf(model.qgrid(phi.ravel()[at], hard['facies'][d], z.ravel()[at]), logit(hard['vsh'][d]))
    y0_hard = norm.ppf(pfpost.numerics.midrank_cdf(values, hard['vsh'][d]))
    residual = norm.ppf(F_model) - y0_hard  # step 2
    pos = [a.ravel() for a in GRID]
    y = y0 + pfpost.krige_residuals([p[at] for p in pos], residual, [p[k] for p in pos], **CORRELOGRAM)  # step 3
    some = np.random.default_rng(0).choice(np.nonzero(~np.isin(k, at))[0], 500, replace=False)
    Q = model.qgrid(phi.ravel()[k[some]], facies.ravel()[k[some]], z.ravel()[k[some]])
    expected = sigmoid(quantile(Q, norm.cdf(y[some])))  # step 4
    difference = np.abs(expected - V.ravel()[k[some]]).max()
    assert difference < 1e-9
    return f'largest difference {difference:.0e}'


def test_hard_and_inactive_cells():
    """hard cells keep their values, inactive cells stay empty, and values per column or per layer are accepted."""
    active = np.ones(DATA['z'].shape, bool)
    active[:5, :, 24:30] = False
    hard = DATA['hard']
    pf = pfpost.Framework(*GRID, hard, DATA['structure'], 'KDE')
    V = pf.apply(*realization(), active=active, **CORRELOGRAM)
    assert np.array_equal(V.ravel()[hard['index']], hard['vsh'])
    assert np.isnan(V[~active]).all() and np.isfinite(V[active]).all()
    assert V[active].min() >= 0 and V[active].max() <= 1 and pf.max_data_error < 1e-2
    x, y, z = GRID
    columns = pfpost.Framework(x[0], y[0], z, hard, DATA['structure'][:, 0, 0], 'KDE')
    assert np.array_equal(V, columns.apply(*realization(), active=active, **CORRELOGRAM), equal_nan=True)
    return f'largest difference at the hard cells before they are set to their values {pf.max_data_error:.1e}'


def test_relation_restored():
    """LinG-struct restores the correlation of the hard cells and their joint distribution in every class."""
    pf = pfpost.Framework(*GRID, DATA['hard'], DATA['structure'])
    pf.apply(*realization(), **CORRELOGRAM)
    before, after = (np.mean([abs(r[k] - r['corr_hard']) for r in pf.report]) for k in ('corr_before', 'corr_after'))
    assert after < 0.1 < before
    assert all(r['edist_after'] < r['edist_before'] for r in pf.report)
    return f'mean |correlation - correlation of the hard cells|: {before:.2f} before, {after:.2f} after'


def test_estimators_and_options():
    """every estimator with one, two and three facies, each third input, and anisotropic ranges."""
    facies, phi, vsh = realization()
    options = dict(range_h=(900.0, 300.0), range_v=12.0, nugget=0.2, azimuth=30.0)
    count = 0
    for name in ESTIMATORS:
        cells = np.random.default_rng(0).choice(phi.size, 40 if name in NEURAL else 1000, replace=False)
        several = [['depth', 'structure']] if name in [*NEURAL, 'QRF'] else []
        config = dict(Flow=dict(H=32, steps=200, wd=0.0), TabPFN=dict(n_est=2, temp=0.9)).get(name)
        for f in (np.ones_like(facies), facies, np.where(facies == 1, 5, np.where(DATA['x'] < 800, 7, 9))):
            hard = dict(DATA['hard'], facies=f.ravel()[DATA['hard']['index']])
            for inputs in ['depth', 'structure', *several]:
                pf = pfpost.Framework(*GRID, hard, DATA['structure'], name, config, inputs)
                V = pf.apply(f, phi, vsh, cells=cells, **options).ravel()[cells]
                assert np.isfinite(V).all() and V.min() >= 0 and V.max() <= 1, (name, inputs)
                count += 1
    return f'{count} combinations'


def test_without_structures():
    """one geological structure, so that the third input 'structure' is constant."""
    cells = np.arange(0, DATA['z'].size, 100)
    for name in ESTIMATORS:
        if name in NEURAL:
            continue
        for config in pfpost.ESTIMATORS[name].candidates[-1:] + [None]:
            pf = pfpost.Framework(*GRID, DATA['hard'], estimator=name, config=config, inputs='structure')
            V = pf.apply(*realization(), cells=cells, **CORRELOGRAM).ravel()[cells]
            assert np.isfinite(V).all(), (name, config)
    return 'finite'


def test_kriging():
    """exact at the data, zero far from them, and the major range along the azimuth."""
    rng = np.random.default_rng(0)
    data = rng.uniform(0, 1000, (3, 20))
    r = rng.standard_normal(20)
    assert np.abs(pfpost.krige_residuals(data, r, data, 500.0, 100.0, 0.3) - r).max() < 1e-4
    assert np.abs(pfpost.krige_residuals(data, r, data + 1e5, 500.0, 100.0, 0.3)).max() < 1e-12
    origin, one, points = np.zeros((3, 1)), np.ones(1), np.array([[0, 300.0], [300, 0], [0, 0]])
    along_y, along_x = pfpost.krige_residuals(origin, one, points, (900, 300), 10.0, 0.0)
    assert along_y > along_x  # azimuth 0: the major range is along y
    return 'exact at the data'


def test_table():
    """tabulated quantiles against the direct evaluation."""
    out = []
    for name, inputs in (('KDE', 'depth'), ('QRF', 'structure'), ('LinG-struct', 'structure')):
        config = dict(tail=0.05) if name == 'LinG-struct' else None
        pf = pfpost.Framework(*GRID, DATA['hard'], DATA['structure'], name, config, inputs)
        direct, table = (pf.apply(*realization(), table=t, **CORRELOGRAM) for t in (None, (100, 200)))
        difference = np.abs(direct - table).mean()
        assert difference < 5e-3, (name, difference)
        out.append(f'{name} {difference:.1e}')
    return 'mean difference ' + ', '.join(out)


def test_own_model_and_other_property():
    """an own model gives the same result as the built-in one, and another property is scaled with its limits."""
    class Own:
        def fit(self, *data):
            self.model = pfpost.ESTIMATORS['KDE'](mult=1.0, third=True).fit(*data)

        def qgrid(self, *rows):
            return self.model.qgrid(*rows)

    facies, phi, vsh = realization(1)
    hard, structure, config = DATA['hard'], DATA['structure'], dict(mult=1.0, third=True)
    V = pfpost.Framework(*GRID, hard, structure, 'KDE', config).apply(facies, phi, vsh, **CORRELOGRAM)
    assert np.array_equal(V, pfpost.Framework(*GRID, hard, structure, Own()).apply(facies, phi, vsh, **CORRELOGRAM))
    own = pfpost.Framework(*GRID, hard, structure, tutorial.LinearLogit(), inputs='structure')
    assert np.isfinite(own.apply(facies, phi, vsh, **CORRELOGRAM)).all()
    other = dict(hard, vsh=-2 + 6 * hard['vsh'])  # limits -2 and 4, for example the logarithm of permeability
    pf = pfpost.Framework(*GRID, other, structure, 'KDE', config, limits=(-2, 4))
    W = pf.apply(facies, phi, -2 + 6 * vsh, **CORRELOGRAM)
    assert np.abs((W + 2) / 6 - V).max() < 1e-9
    return 'identical'


def test_cross_validation_and_command_line():
    """cross-validation loss against a direct calculation, and the command line against the Python interface."""
    hard, structure = DATA['hard'], DATA['structure']
    depth, ok = DATA['z'].ravel()[hard['index']], np.isfinite(hard['phi'])
    fold = pfpost.block_folds(hard['well'], depth, block=8)
    assert np.bincount(fold)[1:].tolist() == [24] * 5  # five blocks of eight cells in each of three wells
    ranking = pfpost.cross_validate('KDE', hard['phi'], hard['facies'], depth, hard['vsh'], fold)
    config, loss = ranking[0]
    direct = []
    for f in range(1, 6):
        a, b = ok & (fold != f), ok & (fold == f)
        model = pfpost.ESTIMATORS['KDE'](**config).fit(hard['phi'][a], hard['facies'][a], depth[a], hard['vsh'][a])
        direct.append(crps(model.qgrid(hard['phi'][b], hard['facies'][b], depth[b]), hard['vsh'][b]))
    assert abs(np.concatenate(direct).mean() - loss) < 1e-12 and loss == min(r[1] for r in ranking)

    V = pfpost.Framework(*GRID, dict(hard, fold=fold), structure, 'KDE', 'cv').apply(*realization(), **CORRELOGRAM)
    with tempfile.TemporaryDirectory() as d:
        np.savez(f'{d}/grid.npz', x=GRID[0], y=GRID[1], z=GRID[2], structure=structure)
        np.savez(f'{d}/r1.npz', **DATA['realizations'][0])
        k, j, i = np.unravel_index(hard['index'], structure.shape)
        with open(f'{d}/hard.csv', 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['i', 'j', 'k', 'well', 'facies', 'phi', 'vsh'])
            for n in range(len(k)):
                phi = repr(float(hard['phi'][n])) if ok[n] else ''
                w.writerow([i[n], j[n], k[n], hard['well'][n], hard['facies'][n], phi, repr(float(hard['vsh'][n]))])
        with redirect_stdout(io.StringIO()):
            command_line(f'--grid {d}/grid.npz --hard {d}/hard.csv --realization {d}/r1.npz --out {d}/out '
                         '--estimator KDE --config cv --block 8 --range-h 600 --range-v 12 --nugget 0.2 '
                         '--model spherical'.split())
        assert os.path.exists(f'{d}/out/r1_KDE_report.csv')
        with np.load(f'{d}/out/r1_KDE.npz') as result:
            assert np.abs(result['vsh'] - V).max() < 1e-6
    return f'selected {config}'


# --------------------------------------------------------------------------------------------------- synthetic test


def virtual_case():
    settings = case.read_settings()
    grid = case.make_grid(settings)
    return settings, grid, truth.calibrate(case.made_up_well_data(settings, grid))


def test_truths():
    """sand fraction and correlation of the generated truths, averaged over several seeds."""
    settings, grid, statistics = virtual_case()
    fraction, rho = [], dict(T1=[], T2=[], T0=[])
    for seed in range(1, 16):
        for generator in rho:
            T = truth.generate(generator, seed, grid, statistics, settings)
            sand = T['facies'] == truth.SAND
            phi, vsh = (truth.normal_scores(T[name][sand]) for name in ('phi', 'vsh'))
            rho[generator].append(np.corrcoef(phi, vsh)[0, 1])
            fraction.append(sand.mean())
    share = np.diff(np.array(grid['layers']), axis=1)[:, 0] / len(grid['structure'])
    expected = float(share @ statistics['sand_fraction'])
    rho = {g: np.mean(v) for g, v in rho.items()}
    assert abs(np.mean(fraction) - expected) < 0.06
    assert abs(rho['T1'] - statistics[truth.SAND]['rho']) < 0.05 and abs(rho['T0']) < 0.05 and rho['T2'] < -0.5
    return f'sand fraction {np.mean(fraction):.2f} (wells {expected:.2f}), correlation in sand ' + str(
        {g: round(float(v), 2) for g, v in rho.items()}) + f' (wells {statistics[truth.SAND]["rho"]:.2f})'


def test_emulator():
    """hard cells are honoured, and the cosimulation restores a correlation that independent simulation loses."""
    settings, grid, statistics = virtual_case()
    T = truth.generate('T1', 1, grid, statistics, settings)
    hard = case.hard_cells(settings, grid, {k: T[k] for k in ('facies', 'phi', 'vsh')})
    R = emulator.realize(grid, hard, 800.0, 0.1, 7, 20.0, 30.0)
    for name, measured in dict(facies='facies', phi='phi', vsh='vsh', vsh_cosgs='vsh', phi_cosgs='phi').items():
        assert np.abs(R[name].ravel()[hard['index']] - hard[measured]).max() < 1e-4, name
    label = (10 * grid['structure'][:, None, None] + R['facies']).ravel()
    label_hard = 10 * hard['structure'] + hard['facies']
    classes = [c for c in np.unique(label) if (label_hard == c).sum() >= 10]
    specified = score.class_correlation(hard['phi'], hard['vsh'], label_hard, classes)
    error = {}
    for name, pair in dict(SGS=('phi', 'vsh'), CoSGS=('phi', 'vsh_cosgs')).items():
        realized = score.class_correlation(*(R[k].ravel() for k in pair), label, classes)
        error[name] = np.abs(realized - specified).mean()
    assert error['CoSGS'] < 0.15 < error['SGS']
    return f'mean |correlation - correlation of the hard cells|: SGS {error["SGS"]:.2f}, CoSGS {error["CoSGS"]:.2f}'


def test_scores():
    """energy score and sign-flip test against direct calculations."""
    rng = np.random.default_rng(0)
    phi, vsh, true_phi, true_vsh = rng.random((6, 4)), rng.random((6, 4)), rng.random(4), rng.random(4)
    direct = []
    for n in range(4):
        x = [np.array([phi[m, n] / 0.5, vsh[m, n] / 0.2]) for m in range(6)]
        y = np.array([true_phi[n] / 0.5, true_vsh[n] / 0.2])
        direct.append(np.mean([np.linalg.norm(a - y) for a in x])
                      - 0.5 * np.mean([np.linalg.norm(a - b) for a, b in product(x, x)]))
    assert np.abs(score.energy_score(phi, vsh, true_phi, true_vsh, 0.5, 0.2) - direct).max() < 1e-12

    d = rng.normal(0.8, 1.0, 10)

    def statistic(v):
        return abs(v.mean() / (v.std(ddof=1) / np.sqrt(len(v))))

    exact = np.mean([statistic(d * np.array(s)) >= statistic(d) - 1e-12 for s in product([-1, 1], repeat=10)])
    p = score.sign_flip_test(d)[1][0]
    assert abs(p - exact) < 0.005
    adjusted = score.sign_flip_test(np.stack([d, rng.normal(0, 1, 10)]))[1][0]
    assert adjusted >= p
    return f'sign-flip test p = {p:.4f} (all sign patterns: {exact:.4f})'


if __name__ == '__main__':
    failed = 0
    for name, test in [item for item in globals().items() if item[0].startswith('test_')]:
        start = time.time()
        try:
            print(f'{name}: passed, {test()} ({time.time() - start:.0f} s)', flush=True)
        except Exception as error:
            failed += 1
            print(f'{name}: FAILED, {type(error).__name__}: {error}', flush=True)
    sys.exit(1 if failed else 0)
