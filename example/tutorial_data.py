"""Made-up data of the tutorial (tutorial.py): a truth, the hard cells of three wells, and finished realizations.

This file takes the role of the modeling software. The realizations honour the hard cells and their histograms, and
shale volume is simulated independently of porosity, as in independent SGS. In the truth, shale volume depends on
porosity in a way that differs between the geological structures. The structures dip, so that they do not follow
depth.
"""
import os
import sys

import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import pfpost  # noqa: E402
from pfpost.estimators import Marginal  # noqa: E402
from synthetic.grf import gaussian_field  # noqa: E402

SHAPE = (NZ, NY, NX) = (40, 30, 40)
DXY, DZ = 50.0, 2.0  # cell size (m)
WELLS = {'W1': (6, 7), 'W2': (20, 22), 'W3': (33, 10)}  # columns (i, j)

# spherical correlograms: horizontal range (m), vertical range (m), nugget
FACIES = (800.0, 16.0, 0.05)
PROPERTY = (600.0, 12.0, 0.2)  # porosity and shale volume

# relation in the truth, per structure: correlation of porosity and shale volume in (sand, shale), shift of logit(Vsh)
RHO = {1: (-0.8, -0.6), 2: (-0.6, -0.8), 3: (-0.7, -0.5)}
SHIFT = {1: -0.6, 2: 0.9, 3: 0.0}


def make_grid():
    """x, y, z (m) and geological structure (1 to 3) of the cells."""
    k, j, i = np.meshgrid(np.arange(NZ), np.arange(NY), np.arange(NX), indexing='ij')
    x, y = DXY * (i + 0.5), DXY * (j + 0.5)
    z = 800.0 + DZ * (k + 0.5) + 0.05 * x + 0.03 * y
    return x, y, z, np.digitize(k, [12, 27]) + 1


def random_field(rng, range_h, range_v, nugget):
    smooth = gaussian_field(SHAPE, (DZ, DXY, DXY), (range_v, range_h, range_h), rng).astype(float)
    return np.sqrt(1 - nugget) * smooth + np.sqrt(nugget) * rng.standard_normal(SHAPE)


def make_truth(rng, structure):
    """facies (1 sand, 2 shale), porosity, shale volume, and the Gaussian field of the facies."""
    g_facies = random_field(rng, *FACIES)
    facies = np.where(g_facies < 0, 1, 2)
    g_phi, g_other = random_field(rng, *PROPERTY), random_field(rng, *PROPERTY)
    rho, shift = np.zeros(SHAPE), np.zeros(SHAPE)
    for s, pair in RHO.items():
        shift[structure == s] = SHIFT[s]
        for c in (1, 2):
            rho[(structure == s) & (facies == c)] = pair[c - 1]
    g_vsh = rho * g_phi + np.sqrt(1 - rho ** 2) * g_other
    phi = np.where(facies == 1, 0.22 + 0.030 * g_phi, 0.10 + 0.020 * g_phi)
    vsh = 1 / (1 + np.exp(np.where(facies == 1, 1.7, -0.4) - shift - 0.5 * g_vsh))
    return dict(facies=facies, phi=phi, vsh=vsh), g_facies


def make_data(n=20, seed=1):
    """dict with x, y, z, structure, truth, hard (hard cells) and realizations (list of n dicts facies, phi, vsh)."""
    rng = np.random.default_rng(seed)
    x, y, z, structure = make_grid()
    truth, g_facies = make_truth(rng, structure)
    layers, columns = np.arange(NZ), WELLS.values()
    index = np.concatenate([np.ravel_multi_index((layers, np.full(NZ, j), np.full(NZ, i)), SHAPE) for i, j in columns])
    hard = dict(index=index, well=np.repeat(list(WELLS), NZ), **{k: v.ravel()[index].copy() for k, v in truth.items()})

    # conditional simulation: an unconditional field plus the simple kriging of its error at the hard cells
    pos = tuple(a.ravel() for a in (x, y, z))
    pos_hard = tuple(a[index] for a in pos)

    def conditional_field(values, correlogram):
        g = random_field(rng, *correlogram).ravel()
        return g + pfpost.krige_residuals(pos_hard, values - g[index], pos, *correlogram, model='spherical')

    # histograms of the hard cells per class (structure, facies), with tails of 5 % of their range
    structure_hard, histogram = structure.ravel()[index], {}
    for s in RHO:
        for c in (1, 2):
            k = (structure_hard == s) & (hard['facies'] == c)
            tail = {q: 0.05 * np.ptp(hard[q][k]) for q in ('phi', 'vsh')}
            F = {q: Marginal(hard[q][k], hard[q][k].min() - t, hard[q][k].max() + t) for q, t in tail.items()}
            histogram[s, c] = k, F

    realizations = []
    for _ in range(n):
        facies = np.where(conditional_field(g_facies.ravel()[index], FACIES) < 0, 1, 2)
        R = dict(facies=facies.reshape(SHAPE))
        for q in ('phi', 'vsh'):
            score, value = np.empty(len(index)), np.empty(len(facies))
            for k, F in histogram.values():
                score[k] = norm.ppf(F[q].cdf(hard[q][k]))
            p = norm.cdf(conditional_field(score, PROPERTY))
            for (s, c), (_, F) in histogram.items():
                m = (structure.ravel() == s) & (facies == c)
                value[m] = F[q].ppf(p[m])
            R[q] = value.reshape(SHAPE)
        realizations.append(R)
    hard['phi'][[5, 60]] = np.nan  # two hard cells without porosity
    return dict(x=x, y=y, z=z, structure=structure, truth=truth, hard=hard, realizations=realizations)
