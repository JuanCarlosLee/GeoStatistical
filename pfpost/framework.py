"""The framework: post-processing of finished realizations with a dependence model fitted on the hard cells.

Each cell keeps its simulated percentile of shale volume and receives that quantile of F(Vsh | porosity, facies, third
input), as in probability-field simulation:

  1. u0 = G^-1(F_g(V0)); F_g: empirical distribution of V0 over the active cells of class g (structure x facies)
  2. residual at the hard cells of the class: r = G^-1(F(v | phi0, facies, third input)) - G^-1(F_g(v))
  3. u = u0 + simple kriging of r with the correlogram of the realization
  4. V = F^-1(G(u) | phi0, facies, third input); the hard cells are set to their measured values

G is the standard normal distribution function. Facies and porosity of the realization are not changed.
"""
import warnings

import numpy as np
from scipy.stats import norm, rankdata

from . import estimators as E
from .numerics import PCLIP, TAU, VSH_CLIP, cdf, check_grid, crps, logit, midrank_cdf, quantile, sigmoid

# ------------------------------------------------------------------------------------- choice of the configuration


def block_folds(well, z, block=10, folds=5):
    """fold number (1 to folds) of each hard cell for the cross-validation. The hard cells of each well are grouped in
    the order of z into blocks of `block` cells, which are assigned to the folds in turn."""
    well, z = np.asarray(well), np.asarray(z, float)
    out = np.zeros(len(z), int)
    for w in np.unique(well):
        k = np.nonzero(well == w)[0]
        k = k[np.argsort(z[k], kind='stable')]
        out[k] = np.arange(len(k)) // block % folds + 1
    return out


def cross_validate(estimator, phi, facies, third, vsh, fold, configs=None):
    """Leave-one-fold-out cross-validation on the hard cells. Loss: mean CRPS of shale volume, given measured porosity,
    facies and third input. configs: list of configurations (None: the candidates of the estimator).
    Returns a list of (configuration, loss), best first."""
    phi, third, vsh = (np.asarray(a, float) for a in (phi, third, vsh))
    facies, fold, ok = np.asarray(facies), np.asarray(fold), np.isfinite(phi)
    if configs is None:
        configs = E.ESTIMATORS[estimator].candidates if isinstance(estimator, str) else [None]
    out = []
    for config in configs:
        loss = np.full(len(phi), np.nan)
        for f in np.unique(fold[ok]):
            train, test = ok & (fold != f), ok & (fold == f)
            if not set(facies[test]) <= set(facies[train]):
                raise ValueError(f'fold {f}: a facies is missing from the other folds')
            model = E.make(estimator, config).fit(phi[train], facies[train], third[train], vsh[train])
            Q = model.qgrid(phi[test], facies[test], third[test])
            check_grid(Q)
            loss[test] = crps(Q, vsh[test])
        out.append((config, float(loss[ok].mean())))
    return sorted(out, key=lambda r: r[1])


# ---------------------------------------------------------------------------------------------- residual kriging

MODELS = {'exponential': lambda h: np.exp(-3 * h),
          'spherical': lambda h: np.where(h < 1, 1 - 1.5 * h + 0.5 * h ** 3, 0.0)}


def krige_residuals(dpos, r, tpos, range_h, range_v, nugget, azimuth=0.0, model='exponential', chunk=20000):
    """Simple kriging (mean 0) of the residuals r at the data positions dpos to the positions tpos; pos = (x, y, z).

    The correlogram is (1 - nugget) rho(h), and 1 at the same position; h is the distance scaled by the ranges.
    range_h   one number, or (major, minor) with the major range along `azimuth`, in degrees clockwise from the y axis
    model     'exponential' (practical range), 'spherical', or a function rho(h)
    """
    if isinstance(model, str) and model not in MODELS:
        raise ValueError(f'unknown correlogram {model!r}: use {", ".join(MODELS)} or a function')
    rho = MODELS[model] if isinstance(model, str) else model
    major, minor = np.broadcast_to(np.asarray(range_h, float), 2)
    c, s = np.cos(np.deg2rad(azimuth)), np.sin(np.deg2rad(azimuth))

    def correlation(a, b):
        dx, dy, dz = (np.asarray(a[i], float)[:, None] - np.asarray(b[i], float)[None] for i in range(3))
        dxy = np.hypot(dx, dy)
        h_xy = dxy / major if major == minor else np.hypot((dx * s + dy * c) / major, (dx * c - dy * s) / minor)
        h = np.sqrt(h_xy ** 2 + (dz / range_v) ** 2)
        return np.where((dxy < 1e-3) & (np.abs(dz) < 1e-3), 1.0, (1 - nugget) * rho(h))

    weights = np.linalg.solve(correlation(dpos, dpos) + 1e-6 * np.eye(len(r)), r)
    out = np.empty(len(tpos[0]))
    for a in range(0, len(out), chunk):
        k = slice(a, a + chunk)
        out[k] = correlation(tuple(p[k] for p in tpos), dpos) @ weights
    return out


# ------------------------------------------------------------------------------------------------ quantile table


class _Table:
    """Quantiles of a fitted model for one facies on a grid of porosity and third input. Between the nodes, the
    quantiles are interpolated linearly in porosity, third input and probability. For the structure index, each value
    is a node."""

    def __init__(self, model, facies, phi, third, third_hard, n_phi, n_third):
        self.phi, self.discrete = np.linspace(phi.min(), phi.max() + 1e-9, n_phi), n_third is None
        if self.discrete:
            self.third = np.unique(third)
        else:  # dense within the range of the hard cells, one node at each end of the grid
            inner = np.linspace(third_hard.min(), third_hard.max(), n_third)
            self.third = np.unique(np.r_[third.min(), inner, third.max()])
        p, t = (a.ravel() for a in np.meshgrid(self.phi, self.third, indexing='ij'))
        rows = []
        for a in range(0, len(p), 5000):
            k = slice(a, a + 5000)
            rows.append(_one_member(model.qgrid(p[k], np.full(len(p[k]), facies), t[k])).astype(np.float32))
        self.q = np.concatenate(rows).reshape(len(self.phi), len(self.third), len(TAU))

    def inside(self, phi, third):
        ok = (phi >= self.phi[0]) & (phi <= self.phi[-1])
        if self.discrete:
            return ok & np.isin(third, self.third)
        return ok & (third >= self.third[0]) & (third <= self.third[-1])

    @staticmethod
    def _position(nodes, v):
        """lower node, upper node and weight of the upper node."""
        if len(nodes) == 1:
            zero = np.zeros(len(v), int)
            return zero, zero, zero.astype(float)
        i = np.clip(np.searchsorted(nodes, v, side='right') - 1, 0, len(nodes) - 2)
        return i, i + 1, np.clip((v - nodes[i]) / (nodes[i + 1] - nodes[i]), 0, 1)

    def quantile(self, phi, third, p):
        i0, i1, wi = self._position(self.phi, phi)
        t0, t1, wt = self._position(TAU, np.clip(p, TAU[0], TAU[-1]))
        if self.discrete:
            j0 = j1 = np.searchsorted(self.third, third)
            wj = 0.0
        else:
            j0, j1, wj = self._position(self.third, third)

        def node(i, j):
            return self.q[i, j, t0] * (1 - wt) + self.q[i, j, t1] * wt

        return ((1 - wi) * ((1 - wj) * node(i0, j0) + wj * node(i0, j1))
                + wi * ((1 - wj) * node(i1, j0) + wj * node(i1, j1)))


def _one_member(Q):
    """quantiles of a mixture of M members, (M, n, T) -> (n, T)."""
    if Q.shape[0] == 1:
        return Q[0]
    F = np.mean([[np.interp(E.YGRID, q, TAU, left=0.0, right=1.0) for q in member] for member in Q], 0)
    return E.invert_cdf(F)


# ----------------------------------------------------------------------------------------------------- framework


class Framework:
    """A dependence model fitted on the hard cells of a grid, ready to be applied to the realizations of the grid.

    x, y, z     coordinates of the cell centres, arrays of the shape of the realizations, for example (nz, ny, nx); x
                and y may be given per column, shape (ny, nx). z: depth or elevation. Units: those of the ranges.
    hard        hard cells: dict with index (flat index, C order), facies, phi (NaN where missing), vsh and, for
                config='cv', fold (integer, see block_folds)
    structure   geological structure (integer) of every cell, or one value per layer, shape (nz,); None: one structure
    estimator   LinG-struct, LinG, GMM, SCT, KDE, Vine, QRF, MDN, Flow, TabPFN, or an own object (see estimators.Own)
    config      None: default configuration; a dict; or 'cv': the candidate with the lowest cross-validation loss
    inputs      third input besides porosity and facies: 'depth' (z), 'structure', or an array with any attribute of the
                cells. A list of these gives several inputs (QRF, MDN, Flow, TabPFN and own objects).
                LinG-struct always uses the structure.
    limits      physical limits of the second property, (0, 1) for shale volume; another property is scaled with them
    """

    def __init__(self, x, y, z, hard, structure=None, estimator='LinG-struct', config=None, inputs='depth',
                 limits=(0.0, 1.0)):
        z = np.asarray(z, float)
        self.shape, self.limits = z.shape, tuple(float(v) for v in limits)
        self.pos = (self._full(x).astype(float), self._full(y).astype(float), z.ravel())
        self.structure = self._structure(structure)
        self.hard = self._check_hard(hard)
        if isinstance(estimator, str) and estimator == 'LinG-struct':
            inputs = 'structure'
        self.third = self._third(inputs)
        self.discrete = isinstance(inputs, str) and inputs == 'structure'

        ok = np.isfinite(self.hard['phi'])  # the model is fitted on the hard cells with porosity
        values = (self.hard['phi'], self.hard['facies'], self.third[self.hard['index']], self._scale(self.hard['vsh']))
        self.train, self.cv = tuple(a[ok] for a in values), None
        if isinstance(config, str):
            if config != 'cv' or self.hard['fold'] is None:
                raise ValueError("config: a dict, None, or 'cv' together with hard['fold'] (see block_folds)")
            self.cv = cross_validate(estimator, *self.train, self.hard['fold'][ok])
            config = self.cv[0][0]
        self.model = E.make(estimator, config).fit(*self.train)
        self.config = E.ESTIMATORS[estimator].default if config is None and isinstance(estimator, str) else config
        self.tables, self.table_error, self.max_data_error = {}, {}, float('nan')
        self._last, self._report = None, []

    # ---- input
    def _full(self, a):
        """array of one value per cell; values per column or per grid are repeated."""
        return np.broadcast_to(np.asarray(a), self.shape).ravel()

    def _structure(self, s):
        s = np.asarray(1 if s is None else s)
        if s.ndim == 1 and len(self.shape) == 3 and len(s) == self.shape[0]:
            s = s[:, None, None]  # one value per layer
        return self._full(s)

    def _third(self, inputs):
        if isinstance(inputs, (list, tuple)):
            return np.stack([self._third(q) for q in inputs], 1)
        if isinstance(inputs, str):
            if inputs not in ('depth', 'structure'):
                raise ValueError("inputs: 'depth', 'structure', an array, or a list of these")
            return self.pos[2] if inputs == 'depth' else self.structure.astype(float)
        return self._full(inputs).astype(float)

    def _check_hard(self, hard):
        types = dict(index=int, facies=int, phi=float, vsh=float)
        h = {k: np.asarray(hard[k]).astype(t) for k, t in types.items()}
        names = hard.dtype.names if isinstance(hard, np.ndarray) else hard
        h['fold'] = np.asarray(hard['fold']).astype(int) if 'fold' in names else None
        v = self._scale(h['vsh'])
        if len(np.unique(h['index'])) != len(h['index']):
            raise ValueError('hard cells: repeated index')
        if h['index'].min() < 0 or h['index'].max() >= len(self.structure):
            raise ValueError('hard cells: index outside the grid')
        if not np.isfinite(v).all() or v.min() < 0 or v.max() > 1:
            raise ValueError('hard cells: vsh missing or outside the limits')
        return h

    def _scale(self, v):
        lo, hi = self.limits
        return v if (lo, hi) == (0.0, 1.0) else (v - lo) / (hi - lo)

    def _unscale(self, v):
        lo, hi = self.limits
        return v if (lo, hi) == (0.0, 1.0) else lo + v * (hi - lo)

    # ---- post-processing of one realization
    def apply(self, facies, phi, vsh, range_h, nugget, range_v, azimuth=0.0, model='exponential', active=None,
              cells=None, table=None):
        """New shale volume of one realization, in the shape of the grid; NaN in inactive cells.

        facies, phi, vsh    the realization: facies codes, porosity, and shale volume simulated independently of
                            porosity
        range_h, range_v, nugget, azimuth, model
                            correlogram of the simulated shale volume (normal scores), see krige_residuals
        active              boolean array; None: cells with a facies code of the hard cells and finite values
        cells               flat indices of the cells to compute; None: every active cell. The percentiles always use
                            the whole realization.
        table               (number of porosities, number of values of the third input), for example (100, 200): the
                            quantiles are tabulated once per facies and interpolated
        After the call, .report and .print_report() give checks of the result.
        """
        fac, phi0, v0 = (np.asarray(a).ravel() for a in (facies, phi, vsh))
        if not len(fac) == len(phi0) == len(v0) == len(self.structure):
            raise ValueError('the arrays of the realization and of the grid differ in size')
        phi0, v0, h, codes = phi0.astype(float), self._scale(v0.astype(float)), self.hard, np.unique(self.train[1])
        act, unknown = self._active(active, fac, phi0, v0, codes)
        if not act[h['index']].all():
            raise ValueError('hard cells must be active cells of the realization')
        n_diff = int((fac[h['index']] != h['facies']).sum())
        if n_diff:
            warnings.warn(f'the realization does not honour the facies of {n_diff} hard cells')
        target = np.nonzero(act)[0] if cells is None else np.asarray(cells, int)
        if not act[target].all():
            raise ValueError('cells: inactive cells given')

        # step 1: percentiles of the simulated and of the measured values within their class
        v_hard, p_hard, u = self._scale(h['vsh']), np.full(len(h['index']), 0.5), np.full(len(target), np.nan)
        classes = {}
        for s in np.unique(self.structure[act]):
            for c in codes:
                k = np.nonzero(act & (self.structure == s) & (fac == c))[0]
                if not len(k):
                    continue
                t = (self.structure[target] == s) & (fac[target] == c)
                d = (self.structure[h['index']] == s) & (h['facies'] == c)
                classes[s, c] = (k, t, d)
                sorted_values = np.sort(v0[k])
                u[t] = norm.ppf(midrank_cdf(sorted_values, v0[target[t]]))
                p_hard[d] = midrank_cdf(sorted_values, v_hard[d])

        # steps 2 and 3: residuals at the hard cells, simple kriging within the class
        Q = self.model.qgrid(phi0[h['index']], h['facies'], self.third[h['index']])
        check_grid(Q)
        residual = norm.ppf(cdf(Q, logit(v_hard))) - norm.ppf(p_hard)
        for k, t, d in classes.values():
            if d.any() and t.any():
                data, cell = h['index'][d], target[t]
                u[t] += krige_residuals(tuple(p[data] for p in self.pos), residual[d], tuple(p[cell] for p in self.pos),
                                        range_h, range_v, nugget, azimuth, model)

        # step 4: quantiles of the dependence model; the hard cells are set to their measured values
        args = (phi0[target], fac[target].astype(int), self.third[target], np.clip(norm.cdf(u), *PCLIP))
        direct = table is None or self.third.ndim == 2
        v = np.full(len(fac), np.nan)
        v[target] = sigmoid(self._quantile(*args) if direct else self._table_quantile(*args, *table))
        done = np.isin(h['index'], target)
        at = h['index'][done]
        self.max_data_error = float(np.abs(v[at] - np.clip(v_hard[done], *VSH_CLIP)).max()) if len(at) else float('nan')
        v[at] = v_hard[done]
        if cells is None:
            v[unknown] = v0[unknown]
        self._last = (classes, phi0, v0, v.copy())
        return self._unscale(v).reshape(self.shape)

    @staticmethod
    def _active(active, fac, phi0, v0, codes):
        """active cells with a facies code of the hard cells, and active cells with another code."""
        known, finite = np.isin(fac, codes), np.isfinite(phi0) & np.isfinite(v0)
        if active is None:
            return known & finite, np.zeros(len(fac), bool)
        active = np.asarray(active, bool).ravel()
        if not finite[active].all():
            raise ValueError('active cells without porosity or shale volume')
        if (active & ~known).any():
            warnings.warn('active cells with a facies code without hard cells keep their shale volume')
        return active & known, active & ~known

    def _quantile(self, phi, facies, third, p, chunk=20000):
        """quantiles of logit(Vsh) at the probabilities p, cell by cell."""
        out = np.empty(len(phi))
        for a in range(0, len(phi), chunk):
            k = slice(a, a + chunk)
            Q = self.model.qgrid(phi[k], facies[k], third[k])
            check_grid(Q)
            out[k] = quantile(Q, p[k])
        return out

    def _table_quantile(self, phi, facies, third, p, n_phi, n_third):
        """the same from tables, one per facies, which are made for the first realization and kept. Cells outside the
        table are evaluated one by one. The error of a table is measured at 1000 cells."""
        out = np.empty(len(phi))
        n_third = None if self.discrete else n_third
        for c in np.unique(facies):
            k, key = np.nonzero(facies == c)[0], (int(c), n_phi, n_third)
            if key not in self.tables:
                hard = self.train[2][self.train[1] == c]
                self.tables[key] = _Table(self.model, c, phi[k], third[k], hard, n_phi, n_third)
                j = np.random.default_rng(0).choice(k, min(1000, len(k)), replace=False)
                direct = self._quantile(phi[j], facies[j], third[j], p[j])
                error = np.abs(sigmoid(self.tables[key].quantile(phi[j], third[j], p[j])) - sigmoid(direct))
                self.table_error[int(c)] = dict(mean=float(error.mean()), max=float(error.max()), cells=len(j))
            inside = self.tables[key].inside(phi[k], third[k])
            i, o = k[inside], k[~inside]
            out[i] = self.tables[key].quantile(phi[i], third[i], p[i])
            if len(o):
                out[o] = self._quantile(phi[o], facies[o], third[o], p[o])
        return out

    # ---- checks
    @property
    def report(self):
        """checks of the last realization: one dict per class (see print_report)."""
        if self._last is not None:
            self._report, self._last = self._make_report(*self._last), None
        return self._report

    def _make_report(self, classes, phi0, v0, v, n=1000):
        """per class: correlation of the normal scores, and energy distance between the cells (a sample of n) and the
        hard cells, before and after the post-processing."""
        h, v_hard = self.hard, self._scale(self.hard['vsh'])
        with_phi = np.isfinite(h['phi'])
        scale = np.array([np.std(h['phi'][with_phi]) or 1.0, np.std(v_hard) or 1.0])
        first = self.third if self.third.ndim == 1 else self.third[:, 0]
        out = []
        for (s, c), (k, _, d) in classes.items():
            k, m = k[np.isfinite(v[k])], d & with_phi
            hard = np.c_[h['phi'][m], v_hard[m]] / scale
            j = np.random.default_rng(1).choice(k, min(n, len(k)), replace=False) if len(k) else k
            before, after = (np.c_[phi0[j], w[j]] / scale for w in (v0, v))
            known = first[h['index'][m]]
            outside = ((first[k] < known.min()) | (first[k] > known.max())).mean() if m.any() and len(k) else 1.0
            out.append(dict(
                structure=np.asarray(s).item(), facies=int(c), cells=len(k), hard_cells=int(d.sum()),
                corr_hard=_correlation(h['phi'][m], v_hard[m]), corr_before=_correlation(phi0[k], v0[k]),
                corr_after=_correlation(phi0[k], v[k]), edist_before=_energy_distance(before, hard),
                edist_after=_energy_distance(after, hard), outside=float(outside)))
        return out

    def print_report(self, file=None):
        """Table of self.report, one line per class.
        cells, hard   number of cells and of hard cells
        corr          correlation of the normal scores of porosity and shale volume: hard cells, realization before,
                      after
        edist         energy distance of the joint distribution of the two properties to that of the hard cells
        outside       share of cells whose third input lies outside the range of the hard cells of the class
        """
        print('structure facies    cells  hard | corr hard  before   after | edist before   after | outside', file=file)
        for r in self.report:
            print(f"{r['structure']:>9} {r['facies']:>6} {r['cells']:>8} {r['hard_cells']:>5} | {r['corr_hard']:>9.2f} "
                  f"{r['corr_before']:>7.2f} {r['corr_after']:>7.2f} | {r['edist_before']:>12.3f} "
                  f"{r['edist_after']:>7.3f} | {100 * r['outside']:>5.0f} %", file=file)
        print(f'largest difference at the hard cells before they are set to their values: {self.max_data_error:.1e}',
              file=file)
        for c, e in self.table_error.items():
            print(f'quantile table, facies {c}: mean error {e["mean"]:.1e}, largest {e["max"]:.1e} '
                  f'({e["cells"]} cells)', file=file)


def _correlation(a, b):
    """correlation of the normal scores."""
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float('nan')
    y = [norm.ppf((rankdata(v) - 0.5) / len(v)) for v in (a, b)]
    return float(np.corrcoef(*y)[0, 1])


def _energy_distance(X, Y):
    if len(X) < 3 or len(Y) < 3:
        return float('nan')

    def mean_distance(A, B):
        return np.linalg.norm(A[:, None] - B[None], axis=-1).mean()

    return float(2 * mean_distance(X, Y) - mean_distance(X, X) - mean_distance(Y, Y))
