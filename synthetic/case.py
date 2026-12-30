"""The virtual case: settings, grid, wells and made-up well data. No value describes a real field."""
import os
import tomllib

import numpy as np
from scipy.stats import norm

SETTINGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'settings.toml')


def read_settings(path=SETTINGS):
    with open(path, 'rb') as f:
        return tomllib.load(f)


def make_grid(settings):
    """Grid of the virtual case: dict with
    x, y         coordinates of the columns, shape (ny, nx)
    z, active    depth of the cell centres and active cells, shape (nz, ny, nx)
    structure    geological structure of each layer, 1 to n, shape (nz,)
    layers       first and last layer + 1 of each structure
    dx, dz       cell sizes
    """
    g = settings['grid']
    (nx, ny), nz = g['cells'], sum(g['layers'])
    x, y = np.meshgrid(g['dx'] * (np.arange(nx) + 0.5), g['dx'] * (np.arange(ny) + 0.5))
    top = g['top'] + g['dip'][0] * x + g['dip'][1] * y
    z = top[None] + g['dz'] * (np.arange(nz)[:, None, None] + 0.5)
    last = np.cumsum(g['layers'])
    return dict(x=x, y=y, z=z, active=np.ones(z.shape, bool), dx=g['dx'], dz=g['dz'],
                structure=np.repeat(np.arange(len(last)) + 1, g['layers']),
                layers=[(int(a), int(b)) for a, b in zip(last - g['layers'], last)])


def hard_cells(settings, grid, properties=None):
    """The cells of the wells: dict with well, k, j, i, index (flat index), structure, depth, and the values of the
    arrays in properties (dict of arrays of the grid shape)."""
    nz, ny, nx = grid['z'].shape
    wells = settings['wells']
    k = np.tile(np.arange(nz), len(wells))
    i, j = (np.repeat([column[n] for column in wells.values()], nz) for n in (0, 1))
    hard = dict(well=np.repeat(list(wells), nz), k=k, j=j, i=i, index=(k * ny + j) * nx + i,
                structure=grid['structure'][k], depth=grid['z'][k, j, i])
    return hard | {name: a[k, j, i] for name, a in (properties or {}).items()}


def made_up_well_data(settings, grid):
    """Facies (1 sand, 2 shale), porosity and shale volume at the hard cells, from random numbers and the settings."""
    w = settings['well_data']
    rng, hard, nz = np.random.default_rng(w['seed']), hard_cells(settings, grid), len(grid['structure'])
    r, noise = w['continuity'], rng.standard_normal((len(settings['wells']), nz))
    g = noise.copy()
    for k in range(1, nz):
        g[:, k] = r * g[:, k - 1] + np.sqrt(1 - r ** 2) * noise[:, k]
    limit = norm.ppf(np.asarray(w['sand_fraction'])[hard['structure'] - 1])
    facies = np.where(g.ravel() < limit, 1, 2)
    p = {name: np.where(facies == 1, w['sand'][name], w['shale'][name]) for name in w['sand']}
    n_phi, n_vsh = rng.standard_normal((2, len(facies)))
    phi = p['phi'] + p['trend'] * (hard['depth'] - 600) / 100 + p['sd_phi'] * n_phi
    shift = np.asarray(w['shift'])[hard['structure'] - 1]
    vsh = p['vsh'] + shift + p['slope'] * (phi - p['phi']) + p['sd_vsh'] * n_vsh
    return hard | dict(facies=facies, phi=np.clip(phi, 0.01, 0.42), vsh=np.clip(vsh, 0.01, 0.98))
