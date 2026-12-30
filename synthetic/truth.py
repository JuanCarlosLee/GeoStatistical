"""Generators of synthetic truths (facies, porosity, shale volume) with the statistics of given well data.

T1 linear       shale volume follows a Gaussian copula with porosity, with the correlation of the well data per facies
T2 mixing       a spatially correlated sand fraction mixes the porosity and the shale volume of sand and shale, so that
                the relation is not linear and changes with depth and structure
T0 independent  shale volume does not depend on porosity within a facies

Facies: truncated Gaussian field with the sand fraction of each geological structure. Porosity (T1, T0): linear trend
of the facies with depth plus a residual, for which a Gaussian field is mapped to the residuals of the well data. The
Gaussian fields have a spherical correlogram and are independent between the structures. The ranges are drawn for each
truth. T1 and T0 of the same seed have the same facies and porosity.
"""
import numpy as np
from scipy.stats import norm, rankdata

from pfpost.numerics import VSH_CLIP

from .grf import gaussian_field

GENERATORS = {'T1': 'linear', 'T2': 'mixing', 'T0': 'independent'}
SAND, SHALE = 1, 2
PHI_LIM = (0.0, 0.45)
# T2: end members as quantiles of the well data (porosity: of the residuals of the trend), and standard deviation of the
# noise as a fraction of that of the well data
MIXING = dict(phi_sand=0.9, phi_shale=0.1, vsh_sand=0.2, vsh_shale=0.95, noise=0.2)


def normal_scores(v):
    return norm.ppf((rankdata(v) - 0.5) / len(v))


def empirical_quantile(p, sorted_values):
    n = len(sorted_values)
    return np.interp(p, (np.arange(n) + 0.5) / n, sorted_values)


def calibrate(hard):
    """Statistics of the hard cells: dict with sand_fraction (list, one value per structure) and, for each facies, the
    trend of porosity with depth in km (a + b z), its sorted residuals, the sorted shale volume, and the correlation
    of the normal scores of the two properties."""
    ok, sand = np.isfinite(hard['phi']), hard['facies'] == SAND
    fraction = [sand[hard['structure'] == s] for s in range(1, hard['structure'].max() + 1)]
    out = dict(sand_fraction=[float(k.mean()) if len(k) else float(sand.mean()) for k in fraction])
    for c in (SAND, SHALE):
        k = ok & (hard['facies'] == c)
        z, phi = hard['depth'][k] / 1000, hard['phi'][k]
        b, a = np.polyfit(z, phi, 1)
        rho = np.corrcoef(normal_scores(phi), normal_scores(hard['vsh'][k]))[0, 1]
        out[c] = dict(a=float(a), b=float(b), residual=np.sort(phi - (a + b * z)),
                      vsh=np.sort(hard['vsh'][hard['facies'] == c]), rho=float(rho))
    return out


def draw_parameters(rng, settings):
    """ranges (vertical, along y, along x) of the three Gaussian fields, and the contrast kappa."""
    t = settings['truth']

    def ranges():
        along_x = float(np.exp(rng.uniform(*np.log(t['range_h']))))
        along_y = along_x / float(rng.uniform(*t['anisotropy']))
        return float(rng.uniform(*t['range_v'])), along_y, along_x

    return dict(facies=ranges(), phi=ranges(), vsh=ranges(), kappa=float(rng.uniform(*t['kappa'])))


def generate(generator, seed, grid, statistics, settings):
    """One truth: dict with facies (0 in inactive cells), phi, vsh (NaN in inactive cells) and the drawn parameters."""
    if generator not in GENERATORS:
        raise ValueError(f'unknown generator {generator!r}: use {", ".join(GENERATORS)}')
    C, rng = statistics, np.random.default_rng(seed)
    P = draw_parameters(rng, settings)
    z, active, spacing = grid['z'] / 1000, grid['active'], (grid['dz'], grid['dx'], grid['dx'])
    facies, phi = np.zeros(z.shape, np.int8), np.zeros(z.shape, np.float32)
    vsh, field_vsh = np.zeros(z.shape, np.float32), np.zeros(z.shape)

    for (first, last), sand_fraction in zip(grid['layers'], C['sand_fraction']):
        k, shape = slice(first, last), (last - first,) + z.shape[1:]
        g_facies, g_phi, g_vsh = (gaussian_field(shape, spacing, P[name], rng).astype(float)
                                  for name in ('facies', 'phi', 'vsh'))
        limit = norm.ppf(sand_fraction)
        trend = {c: C[c]['a'] + C[c]['b'] * z[k] for c in (SAND, SHALE)}
        if generator == 'T2':
            m, s = MIXING, norm.cdf(P['kappa'] * (g_facies + limit))
            f = np.where(s > 0.5, SAND, SHALE)
            phi_sand = trend[SAND] + np.quantile(C[SAND]['residual'], m['phi_sand'])
            phi_shale = np.maximum(trend[SHALE] + np.quantile(C[SHALE]['residual'], m['phi_shale']), 0)
            vsh_sand = np.quantile(C[SAND]['vsh'], m['vsh_sand'])
            vsh_shale = np.quantile(C[SHALE]['vsh'], m['vsh_shale'])
            sd_phi, sd_vsh = (np.std(np.r_[C[SAND][name], C[SHALE][name]]) for name in ('residual', 'vsh'))
            p = s * phi_sand + (1 - s) * phi_shale + m['noise'] * sd_phi * g_phi
            v = s * vsh_sand + (1 - s) * vsh_shale + m['noise'] * sd_vsh * g_vsh
            vsh[k] = np.clip(v, *VSH_CLIP)
        else:
            f, p = np.where(g_facies < limit, SAND, SHALE), np.empty(shape)
            for c in (SAND, SHALE):
                m = f == c
                p[m] = trend[c][m] + empirical_quantile(norm.cdf(g_phi[m]), C[c]['residual'])
            field_vsh[k] = g_vsh
        facies[k], phi[k] = f, np.clip(p, *PHI_LIM)

    if generator != 'T2':  # shale volume from the ranks of porosity in the whole grid
        for c in (SAND, SHALE):
            m, rho = (facies == c) & active, C[c]['rho'] if generator == 'T1' else 0.0
            g = rho * normal_scores(phi[m]) + np.sqrt(1 - rho ** 2) * field_vsh[m]
            vsh[m] = np.clip(empirical_quantile(norm.cdf(g), C[c]['vsh']), *VSH_CLIP)
    facies[~active], phi[~active], vsh[~active] = 0, np.nan, np.nan
    return dict(facies=facies, phi=phi, vsh=vsh, parameters=P)
