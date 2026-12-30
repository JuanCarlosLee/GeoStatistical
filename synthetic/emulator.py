"""Emulator of the modeling software: finished realizations that honour the hard cells.

For each geological structure, facies by sequential indicator simulation (SIS); then, for each class (structure x
facies), in normal scores of the hard cells of the class:
  phi, vsh     independent sequential Gaussian simulations (SGS)
  vsh_cosgs    collocated cosimulation of shale volume given porosity (CoSGS; Markov model 1, one correlation per class)
  phi_cosgs    collocated cosimulation of porosity given shale volume (CoSGS-rev)
A cosimulated property has the random numbers of the independent simulation that it replaces. The simulation is done
in the layers of the grid (seqsim.c), which are treated as horizontal.
"""
import ctypes
import os
import shutil
import subprocess
import sys

import numpy as np
from scipy.stats import norm

from .truth import SAND, SHALE, empirical_quantile, normal_scores

NEIGHBOURS = 12
SGS, SIS, COSGS = 0, 1, 2  # modes of seqsim.c
_library = None


def library():
    """the compiled seqsim.c. It is compiled when it is used for the first time (gcc, cc or clang; variable CC)."""
    global _library
    if _library is None:
        source = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'seqsim.c')
        path = source[:-2] + {'win32': '.dll', 'darwin': '.dylib'}.get(sys.platform, '.so')
        if not os.path.exists(path) or os.path.getmtime(path) < os.path.getmtime(source):
            compiler = os.environ.get('CC') or shutil.which('gcc') or shutil.which('cc') or shutil.which('clang')
            if not compiler:
                raise RuntimeError('the emulator needs a C compiler: install gcc or clang, or set the variable CC')
            subprocess.run([compiler, '-O2', '-shared', '-fPIC', '-o', path, source, '-lm'], check=True)
        _library = ctypes.CDLL(path)
        i, d, seed = ctypes.c_int, ctypes.c_double, ctypes.c_longlong
        flags, values = (np.ctypeslib.ndpointer(t, flags='C_CONTIGUOUS') for t in (np.uint8, np.float32))
        _library.simulate.argtypes = [i, i, i, d, d, d, d, d, i, i, d, d, seed, flags, values, flags, values]
    return _library


def simulate(mask, index, data, mode, seed, variogram, cell, p=0.0, rho=0.0, secondary=None):
    """One field on the nodes of mask (nz, ny, nx), conditioned to data at the flat indices index.
    variogram: horizontal range, vertical range, nugget; cell: width and thickness of the cells."""
    done, value = np.zeros(mask.shape, np.uint8), np.zeros(mask.shape, np.float32)
    done.ravel()[index], value.ravel()[index] = 1, data
    second = np.zeros(1, np.float32) if secondary is None else np.ascontiguousarray(secondary, np.float32)
    nz, ny, nx = mask.shape
    if library().simulate(nx, ny, nz, *cell, *variogram, NEIGHBOURS, mode, p, rho, seed,
                          np.ascontiguousarray(mask, np.uint8), second, done, value):
        raise MemoryError('seqsim.c: not enough memory')
    return value


def realize(grid, hard, range_h, nugget, seed, range_v, range_v_facies):
    """One realization conditioned to the hard cells (dict with k, j, i, facies, phi, vsh; without missing values):
    dict of arrays (nz, ny, nx) with facies, phi, vsh, vsh_cosgs, phi_cosgs; 0 in inactive cells."""
    shape, cell = grid['z'].shape, (grid['dx'], grid['dz'])
    out = dict(facies=np.zeros(shape, np.int8))
    out |= {name: np.zeros(shape, np.float32) for name in ('phi', 'vsh', 'vsh_cosgs', 'phi_cosgs')}
    for s, (first, last) in enumerate(grid['layers'], start=1):
        layers, active = slice(first, last), grid['active'][first:last]
        inside = (hard['k'] >= first) & (hard['k'] < last)
        index = ((hard['k'] - first) * shape[1] + hard['j']) * shape[2] + hard['i']

        sand = hard['facies'] == SAND
        p = float(sand[inside].mean()) if inside.any() else 0.5
        indicator = simulate(active, index[inside], sand[inside] - p, SIS, 100000 * s + seed,
                             (range_h, range_v_facies, nugget), cell, p=p)
        facies = np.where(active, np.where(indicator + p > 0.5, SAND, SHALE), 0)
        out['facies'][layers] = facies

        for c in (SAND, SHALE):
            mask, use = facies == c, inside & (hard['facies'] == c)
            if not mask.any():
                continue
            if use.sum() < 2:  # too few hard cells: histograms and correlation of the facies in all structures
                use = hard['facies'] == c
            data = {name: hard[name][use] for name in ('phi', 'vsh')}
            score = {name: normal_scores(v) for name, v in data.items()}
            rho = float(np.corrcoef(score['phi'], score['vsh'])[0, 1])
            at, seeds = inside[use], dict(phi=200000 * s + 10 * c + seed, vsh=300000 * s + 10 * c + seed)

            def field(name, mode, **options):
                return simulate(mask, index[use][at], score[name][at], mode, seeds[name], (range_h, range_v, nugget),
                                cell, **options)

            fields = {name: field(name, SGS) for name in ('phi', 'vsh')}
            for name, other in (('vsh', 'phi'), ('phi', 'vsh')):
                secondary = np.zeros(mask.shape)
                secondary[mask] = normal_scores(fields[other][mask])
                fields[name + '_cosgs'] = field(name, COSGS, rho=rho, secondary=secondary)
            for name, y in fields.items():  # back-transformation; name[:3] is phi or vsh
                out[name][layers][mask] = empirical_quantile(norm.cdf(y[mask]), np.sort(data[name[:3]]))
    return out
