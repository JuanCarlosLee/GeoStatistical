"""Dependence models: estimators of the conditional distribution F(Vsh | porosity, facies, third input).

Common rules
- Training data are the hard cells with porosity. The target is y = logit(Vsh), Vsh limited to 0.005 and 0.995.
- The third input is depth, the index of the geological structure, or another attribute of the cells. Before use it is
  limited, for each facies, to the range of the training data. Porosity is not limited.
- fit(phi, facies, third, vsh) returns the model; qgrid(phi, facies, third) returns the quantiles of y at numerics.TAU,
  shape (M, n, T), for a mixture of M members with equal weights.
- LinG, GMM, SCT, KDE and Vine have one model per facies. QRF, MDN, Flow and TabPFN have one model for all facies with
  an indicator of the facies as an input; they also accept several third inputs, given as columns.

`candidates` of a class are the configurations that the cross-validation compares; `default` is a middle choice.
"""
import copy
import os
import warnings

import numpy as np
from scipy.stats import norm

from .numerics import TAU, VSH_CLIP, logit

PHI_LIM = (0.0, 0.45)  # physical limits of porosity for the tails of its distribution
YGRID = np.linspace(-9.0, 9.0, 9001)  # grid of y for the inversion of distribution functions


class Marginal:
    """empirical distribution function of training values: linear between the unique values, ties averaged, and linear
    tails to the limits lo and hi."""

    def __init__(self, x, lo, hi):
        x = np.sort(np.asarray(x, float))
        p = (np.arange(len(x)) + 0.5) / len(x)
        values, inverse = np.unique(x, return_inverse=True)
        p = np.bincount(inverse, weights=p) / np.bincount(inverse)
        self.x = np.r_[min(lo, values[0] - 1e-6), values, max(hi, values[-1] + 1e-6)]
        self.p = np.r_[0.0, p, 1.0]

    def cdf(self, x):
        return np.clip(np.interp(np.asarray(x, float), self.x, self.p), 1e-5, 1 - 1e-5)

    def ppf(self, p):
        return np.interp(np.asarray(p, float), self.p, self.x)


def normal_score_correlation(F_phi, F_vsh, phi, vsh):
    return float(np.corrcoef(norm.ppf(F_phi.cdf(phi)), norm.ppf(F_vsh.cdf(vsh)))[0, 1])


def invert_cdf(F):
    """rows of a distribution function on YGRID, shape (n, len(YGRID)) -> quantiles at TAU, shape (n, T)."""
    out = np.empty((F.shape[0], len(TAU)))
    for i in range(F.shape[0]):
        out[i] = np.interp(TAU, np.maximum.accumulate(F[i]), YGRID)
    return out


def gaussian_mixture_quantiles(w, mean, sd, chunk=256):
    """one Gaussian mixture per row; w, mean, sd (n, K) -> quantiles at TAU, shape (n, T)."""
    out = np.empty((w.shape[0], len(TAU)))
    for a in range(0, w.shape[0], chunk):
        k = slice(a, a + chunk)
        out[k] = invert_cdf((w[k, :, None] * norm.cdf((YGRID[None, None] - mean[k, :, None]) / sd[k, :, None])).sum(1))
    return out


class Estimator:
    """Data handling of all estimators. A class defines either _fit_facies and _qgrid_facies (one model per facies), or
    _fit and _qgrid (one model for all facies, pooled = True)."""

    pooled = False
    seeds = (0,)
    default, candidates = {}, [{}]

    def __init__(self, **config):
        self.config = config

    def fit(self, phi, facies, third, vsh):
        phi, facies, third, vsh = (np.asarray(a) for a in (phi, facies, third, vsh))
        ok = np.isfinite(phi)
        self.phi, self.facies = phi[ok].astype(float), facies[ok].astype(int)
        self.third, self.vsh = third[ok].astype(float), vsh[ok].astype(float)
        self.y, self.codes = logit(self.vsh), np.unique(self.facies)
        if self.third.ndim > 1 and not self.pooled:
            raise ValueError(f'{type(self).__name__} accepts one third input; QRF, MDN, Flow and TabPFN accept several')
        self.range, self.models = {}, {}
        for c in self.codes:
            k = self.facies == c
            self.range[c] = self.third[k].min(0), self.third[k].max(0)
            if not self.pooled:
                self.models[c] = self._fit_facies(self.phi[k], self.third[k], self.vsh[k], self.y[k])
        if self.pooled:
            self._fit()
        return self

    def qgrid(self, phi, facies, third):
        phi, facies, third = np.asarray(phi, float), np.asarray(facies, int), np.array(third, float)
        unknown = set(np.unique(facies)) - set(self.codes)
        if unknown:
            raise ValueError(f'facies without training data: {sorted(unknown)}')
        for c in self.codes:
            k = facies == c
            third[k] = np.clip(third[k], *self.range[c])
        if self.pooled:
            return self._qgrid(phi, facies, third)
        out = None
        for c in np.unique(facies):
            k = facies == c
            q = self._qgrid_facies(self.models[c], phi[k], third[k])
            if out is None:
                out = np.empty((1, len(phi), len(TAU)))
            out[0, k] = q
        return out

    def _indicators(self, facies):
        """inputs for the facies: one indicator for one or two facies, otherwise one indicator per facies."""
        codes = self.codes[:1] if len(self.codes) <= 2 else self.codes
        return np.stack([(facies == c).astype(float) for c in codes], 1)


# ---------------------------------------------------------------------------------- linear models in normal scores


class LinG(Estimator):
    """Linear Gaussian relation of the normal scores of porosity and shale volume, one per facies; no third input."""

    def _fit_facies(self, phi, third, vsh, y):
        F_phi, F_vsh = Marginal(phi, *PHI_LIM), Marginal(vsh, *VSH_CLIP)
        return F_phi, F_vsh, normal_score_correlation(F_phi, F_vsh, phi, vsh)

    def _qgrid_facies(self, model, phi, third):
        F_phi, F_vsh, rho = model
        y = rho * norm.ppf(F_phi.cdf(phi))[:, None] + np.sqrt(1 - rho * rho) * norm.ppf(TAU)[None]
        return logit(F_vsh.ppf(norm.cdf(y)))


class LinGStruct:
    """LinG-struct: the relation of LinG, one per class (geological structure x facies). It is the model that collocated
    cosimulation is meant to impose. The third input is the index of the geological structure.

    nmin  a class with fewer hard cells uses all hard cells of the facies
    tail  length of the tails of the marginal distributions beyond the data, as a fraction of the range of the data;
          None: tails to the physical limits
    """

    default, candidates = {}, [{}]

    def __init__(self, nmin=2, tail=None):
        self.nmin, self.tail = nmin, tail

    def fit(self, phi, facies, structure, vsh):
        phi, facies, structure, vsh = (np.asarray(a) for a in (phi, facies, structure, vsh))
        ok = np.isfinite(phi)
        phi, facies, structure, vsh = phi[ok], facies[ok], structure[ok], vsh[ok]
        self.models, few = {}, []
        for c in np.unique(facies):
            in_facies = facies == c
            self.models[None, c] = self._fit_class(phi[in_facies], vsh[in_facies])
            for s in np.unique(structure):
                k = in_facies & (structure == s)
                n = int(k.sum())
                self.models[s, c] = self._fit_class(phi[k], vsh[k]) if n >= self.nmin else self.models[None, c]
                if self.nmin <= n < 10:
                    few.append(f'{s:g}/{c} ({n})')
        if few:
            warnings.warn('LinG-struct: classes (structure/facies) with fewer than ten hard cells: ' + ', '.join(few)
                          + '; config=dict(nmin=10) uses all hard cells of the facies there')
        return self

    def _fit_class(self, phi, vsh):
        phi_lim, vsh_lim = PHI_LIM, VSH_CLIP
        if self.tail is not None:
            tp, tv = self.tail * np.ptp(phi), self.tail * np.ptp(vsh)
            phi_lim = (phi.min() - tp, phi.max() + tp)
            vsh_lim = (max(VSH_CLIP[0], vsh.min() - tv), min(VSH_CLIP[1], vsh.max() + tv))
        F_phi, F_vsh = Marginal(phi, *phi_lim), Marginal(vsh, *vsh_lim)
        rho = np.nan
        if len(phi) > 1:
            with np.errstate(invalid='ignore', divide='ignore'):
                rho = normal_score_correlation(F_phi, F_vsh, phi, vsh)
        return F_phi, F_vsh, rho if np.isfinite(rho) else 0.0

    def qgrid(self, phi, facies, structure):
        phi, facies, structure = (np.asarray(a) for a in (phi, facies, structure))
        out, y = np.full((1, len(phi), len(TAU)), np.nan), norm.ppf(TAU)[None]
        for c in np.unique(facies):
            for s in np.unique(structure[facies == c]):
                k = np.nonzero((facies == c) & (structure == s))[0]
                F_phi, F_vsh, rho = self.models.get((s, c)) or self.models[None, c]
                y_phi = norm.ppf(F_phi.cdf(phi[k]))[:, None]
                out[0, k] = logit(F_vsh.ppf(norm.cdf(rho * y_phi + np.sqrt(max(1 - rho * rho, 0.0)) * y)))
        return out


# ---------------------------------------------------------------------------------------------- one model per facies


class _Standardized(Estimator):
    """inputs (porosity[, third input]) divided by their standard deviation; config: third (use of the third input)."""

    def _columns(self, scale, phi, third):
        X = [(phi - scale[0]) / scale[1]]
        if self.config['third']:
            X.append((third - scale[2]) / scale[3])
        return np.stack(X, 1)

    @staticmethod
    def _scale(phi, third):
        return phi.mean(), phi.std() or 1.0, third.mean(), third.std() or 1.0


class GMM(_Standardized):
    """Gaussian mixture of the joint density of (porosity[, third input], y) with full covariances; the prediction is
    the conditional mixture of y. config: K components, third, reg (regularization of the covariances)."""

    default = dict(K=2, third=True, reg=1e-2)
    candidates = [dict(K=K, third=d, reg=r) for K in (1, 2, 3) for d in (False, True) for r in (1e-3, 1e-2)]

    def _fit_facies(self, phi, third, vsh, y):
        from sklearn.mixture import GaussianMixture
        scale = self._scale(phi, third)
        g = GaussianMixture(self.config['K'], covariance_type='full', reg_covar=self.config['reg'], n_init=5,
                            random_state=self.seeds[0], max_iter=1000)
        return scale, g.fit(np.c_[self._columns(scale, phi, third), y])

    def _qgrid_facies(self, model, phi, third):
        scale, g = model
        X = self._columns(scale, phi, third)
        (n, d), K = X.shape, g.n_components
        log_w, mean, sd = np.empty((n, K)), np.empty((n, K)), np.empty((n, K))
        for k in range(K):
            m, S = g.means_[k], g.covariances_[k]
            Sxx, Sxy, Syy = S[:d, :d], S[:d, d], S[d, d]
            inverse, dx = np.linalg.inv(Sxx), X - m[:d]
            mean[:, k] = m[d] + dx @ inverse @ Sxy
            sd[:, k] = np.sqrt(max(Syy - Sxy @ inverse @ Sxy, 1e-9))
            log_w[:, k] = (np.log(g.weights_[k]) - 0.5 * np.einsum('ij,jk,ik->i', dx, inverse, dx)
                           - 0.5 * np.log(np.linalg.det(Sxx)))
        w = np.exp(log_w - log_w.max(1, keepdims=True))
        return gaussian_mixture_quantiles(w / w.sum(1, keepdims=True), mean, sd)


class SCT(Estimator):
    """Stepwise conditional transform with bins: two halves of the third input if it is used, then nb bins of porosity
    with equal counts. The prediction is the empirical distribution of shale volume in the bin. config: nb, third."""

    default = dict(nb=4, third=False)
    candidates = [dict(nb=nb, third=d) for nb in (2, 3, 4, 5, 6, 8) for d in (False, True)]

    def _fit_facies(self, phi, third, vsh, y):
        cut, nb, bins = np.median(third), self.config['nb'], []
        if not self.config['third'] or not (third > cut).any():
            cut = np.inf  # one part
        for part in (third <= cut, third > cut):
            if not part.any():
                continue
            edges, values = np.quantile(phi[part], np.linspace(0, 1, nb + 1))[1:-1], vsh[part]
            b = np.searchsorted(edges, phi[part], side='right')
            members = [values[b == j] for j in range(nb)]
            bins.append((edges, [Marginal(v if len(v) else values, *VSH_CLIP) for v in members]))
        return cut, bins

    def _qgrid_facies(self, model, phi, third):
        cut, bins = model
        part = (third > cut).astype(int)
        out = np.empty((len(phi), len(TAU)))
        for i, (edges, marginals) in enumerate(bins):
            rows = np.nonzero(part == i)[0]
            b = np.searchsorted(edges, phi[rows], side='right')
            for j, F in enumerate(marginals):
                out[rows[b == j]] = logit(F.ppf(TAU))[None]
        return out


class KDE(_Standardized):
    """Kernel estimate of the conditional distribution (cloud transform): F(y | x) = sum_i w_i(x) Phi((y - y_i) / h_y)
    with Gaussian weights w_i in x = (porosity[, third input]). Bandwidths: Scott's rule times mult. config: mult,
    third."""

    default = dict(mult=1.0, third=True)
    candidates = [dict(mult=m, third=d) for m in (0.5, 0.75, 1.0, 1.5, 2.0, 3.0) for d in (False, True)]

    def _fit_facies(self, phi, third, vsh, y):
        scale = self._scale(phi, third)
        X = self._columns(scale, phi, third)
        n, d = X.shape
        h_x = self.config['mult'] * n ** (-1.0 / (d + 4))
        h_y = self.config['mult'] * y.std() * n ** (-0.2)
        return scale, X, y, h_x, h_y

    def _qgrid_facies(self, model, phi, third):
        scale, X, y, h_x, h_y = model
        distance2 = ((self._columns(scale, phi, third)[:, None, :] - X[None]) ** 2).sum(-1)
        log_w = -0.5 * distance2 / h_x ** 2
        w = np.exp(log_w - log_w.max(1, keepdims=True))
        w /= w.sum(1, keepdims=True)
        kernel = norm.cdf((YGRID[None, :] - y[:, None]) / h_y)
        out = np.empty((len(phi), len(TAU)))
        for a in range(0, len(phi), 512):
            out[a:a + 512] = invert_cdf(w[a:a + 512] @ kernel)
        return out


class Vine(Estimator):
    """Vine copula with porosity in the middle (pyvinecopulib). Without the third input: pair copula of porosity and
    shale volume. With the third input z: C(phi, v), C(phi, z) and the copula of the two conditional distributions
    given phi. config: third, family ('param', 'tll', 'all'), criterion ('aic', 'bic')."""

    default = dict(third=True, family='param', criterion='aic')
    candidates = [dict(third=d, family=f, criterion=c) for d in (False, True) for f in ('param', 'tll', 'all')
                  for c in ('aic', 'bic')]

    def _controls(self):
        import pyvinecopulib as pv
        F = pv.BicopFamily
        param = [F.indep, F.gaussian, F.student, F.clayton, F.gumbel, F.frank, F.joe, F.bb1, F.bb6, F.bb7, F.bb8]
        families = {'param': param, 'tll': [F.tll], 'all': param + [F.tll]}[self.config['family']]
        return pv.FitControlsBicop(family_set=families, selection_criterion=self.config['criterion'], num_threads=1)

    def _fit_facies(self, phi, third, vsh, y):
        import pyvinecopulib as pv
        controls = self._controls()
        marginals = (Marginal(phi, *PHI_LIM), Marginal(third, third.min() - 1.0, third.max() + 1.0),
                     Marginal(vsh, *VSH_CLIP))
        U = pv.to_pseudo_obs(np.c_[phi, vsh, third])
        phi_v = pv.Bicop.from_data(U[:, [0, 1]], controls=controls)
        phi_z = conditional = None
        if self.config['third']:
            phi_z = pv.Bicop.from_data(U[:, [0, 2]], controls=controls)
            v_given_phi, z_given_phi = phi_v.hfunc1(U[:, [0, 1]]), phi_z.hfunc1(U[:, [0, 2]])
            pair = np.clip(np.c_[z_given_phi, v_given_phi], 1e-10, 1 - 1e-10)
            conditional = pv.Bicop.from_data(pair, controls=controls)
        return marginals, phi_v, phi_z, conditional

    def _qgrid_facies(self, model, phi, third):
        (F_phi, F_third, F_vsh), phi_v, phi_z, conditional = model
        n, T = len(phi), len(TAU)
        u_phi, p = np.repeat(F_phi.cdf(phi), T), np.tile(TAU, n)
        if conditional is not None:
            z_given_phi = np.clip(phi_z.hfunc1(np.c_[u_phi, np.repeat(F_third.cdf(third), T)]), 1e-10, 1 - 1e-10)
            p = np.clip(conditional.hinv1(np.c_[z_given_phi, p]), 1e-10, 1 - 1e-10)
        q = logit(F_vsh.ppf(phi_v.hinv1(np.c_[u_phi, p]))).reshape(n, T)
        return np.maximum.accumulate(q, axis=1)  # the numerical inverse can decrease slightly


# ------------------------------------------------------------------------------------------ one model for all facies


class QRF(Estimator):
    """Quantile regression forest (quantile-forest), 500 trees. config: leaf (smallest leaf), mf (inputs per split)."""

    pooled = True
    default = dict(leaf=10, mf=2)
    candidates = [dict(leaf=leaf, mf=mf) for leaf in (3, 5, 10, 20) for mf in (1, 2, 3)]

    def _fit(self):
        from quantile_forest import RandomForestQuantileRegressor
        X = np.c_[self.phi, self._indicators(self.facies), self.third]
        self.forest = RandomForestQuantileRegressor(
            n_estimators=500, min_samples_leaf=self.config['leaf'], max_features=self.config['mf'],
            random_state=self.seeds[0], n_jobs=1).fit(X, self.y)

    def _qgrid(self, phi, facies, third):
        X = np.c_[phi, self._indicators(facies), third]
        q = np.asarray(self.forest.predict(X, quantiles=list(TAU)), float)
        return np.maximum.accumulate(q, axis=1)[None]


def _torch():
    import torch
    torch.set_num_threads(1)
    return torch


def _device():
    """PFPOST_DEVICE (cpu, cuda, ...), or a GPU if PyTorch finds one."""
    return os.environ.get('PFPOST_DEVICE') or ('cuda' if _torch().cuda.is_available() else 'cpu')


class _Neural(Estimator):
    """five networks from different seeds on standardized inputs; the prediction is the mixture of their results."""

    pooled = True

    def _raw(self, phi, facies, third):
        return np.c_[phi, self._indicators(facies), third / 1000.0]

    def _inputs(self, phi, facies, third):
        X = (self._raw(phi, facies, third) - self.scale[0]) / self.scale[1]
        return _torch().tensor(X, dtype=_torch().float32)

    def _fit(self):
        torch, X = _torch(), self._raw(self.phi, self.facies, self.third)
        self.scale, self.nets = (X.mean(0), X.std(0) + 1e-6), []
        X = self._inputs(self.phi, self.facies, self.third)
        for seed in self.seeds:
            torch.manual_seed(seed)
            self.nets.append(self._train(torch, X).eval())


class MDN(_Neural):
    """Mixture density network: two hidden layers (Tanh), K Gaussian components of y with a standard deviation of at
    least 0.02, 3000 Adam steps on all data. config: K, H (width), wd (weight decay)."""

    seeds = (1000, 1001, 1002, 1003, 1004)
    default = dict(K=3, H=16, wd=1e-3)
    candidates = [dict(K=K, H=H, wd=w) for K in (2, 3, 5) for H in (16, 32) for w in (1e-4, 1e-3)]

    def _train(self, torch, X):
        K, H, Y = self.config['K'], self.config['H'], torch.tensor(self.y, dtype=torch.float32)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], H), torch.nn.Tanh(), torch.nn.Linear(H, H),
                                  torch.nn.Tanh(), torch.nn.Linear(H, 3 * K))
        optimizer = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=self.config['wd'])
        for _ in range(3000):
            o = net(X)
            log_w, mean = torch.log_softmax(o[:, :K], -1), o[:, K:2 * K]
            sd = torch.nn.functional.softplus(o[:, 2 * K:]) + 0.02
            loss = -torch.logsumexp(log_w + torch.distributions.Normal(mean, sd).log_prob(Y[:, None]), -1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return net

    def _qgrid(self, phi, facies, third):
        torch, K, X, out = _torch(), self.config['K'], self._inputs(phi, facies, third), []
        with torch.no_grad():
            for net in self.nets:
                o = net(X).double()
                w, sd = torch.softmax(o[:, :K], -1), torch.nn.functional.softplus(o[:, 2 * K:]) + 0.02
                out.append(gaussian_mixture_quantiles(w.numpy(), o[:, K:2 * K].numpy(), sd.numpy()))
        return np.stack(out)


class Flow(_Neural):
    """Conditional rectified flow: a network with three hidden layers (SiLU) learns the velocity between a standard
    normal value and standardized y. Quantiles: integration of the normal quantiles from t = 0 to 1 (Runge-Kutta, 100
    steps). config: H (width), steps (Adam steps on all data), wd (weight decay)."""

    seeds = (2000, 2001, 2002, 2003, 2004)
    default = dict(H=64, steps=2000, wd=1e-3)
    candidates = [dict(H=H, steps=s, wd=w) for H in (32, 64, 128) for s in (2000, 6000) for w in (0.0, 1e-3)]

    def _train(self, torch, X):
        H, self.y_scale = self.config['H'], (self.y.mean(), self.y.std())
        Y = torch.tensor((self.y - self.y_scale[0]) / self.y_scale[1], dtype=torch.float32)[:, None]
        net = torch.nn.Sequential(torch.nn.Linear(2 + X.shape[1], H), torch.nn.SiLU(), torch.nn.Linear(H, H),
                                  torch.nn.SiLU(), torch.nn.Linear(H, H), torch.nn.SiLU(), torch.nn.Linear(H, 1))
        optimizer = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=self.config['wd'])
        for _ in range(self.config['steps']):
            y0, t = torch.randn_like(Y), torch.rand_like(Y)
            velocity = net(torch.cat([(1 - t) * y0 + t * Y, t, X], 1))
            loss = ((velocity - (Y - y0)) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        return net

    def _qgrid(self, phi, facies, third, steps=100):
        torch, device, out = _torch(), _device(), []
        X_all, n, T = self._inputs(phi, facies, third), len(phi), len(TAU)
        start, h, rows = torch.tensor(norm.ppf(TAU), dtype=torch.float32, device=device), 1.0 / steps, 2_000_000 // T
        with torch.no_grad():
            for net in self.nets:
                net, q = copy.deepcopy(net).to(device), np.empty((n, T))
                for a in range(0, n, rows):
                    X = X_all[a:a + rows].to(device).repeat_interleave(T, 0)
                    y = start.repeat(len(X) // T)[:, None]

                    def f(y, t):
                        return net(torch.cat([y, torch.full_like(y, t), X], 1))

                    for i in range(steps):
                        t = i * h
                        k1 = f(y, t)
                        k2 = f(y + 0.5 * h * k1, t + 0.5 * h)
                        k3 = f(y + 0.5 * h * k2, t + 0.5 * h)
                        k4 = f(y + h * k3, t + h)
                        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                    q[a:a + rows] = y.cpu().numpy().reshape(-1, T)
                out.append(np.maximum.accumulate(q * self.y_scale[1] + self.y_scale[0], axis=1))
        return np.stack(out)


class TabPFN(Estimator):
    """TabPFN v2 regressor, a pretrained tabular foundation model (package tabpfn). Its weights are not part of this
    repository. The file is read from the folder TABPFN_MODEL_CACHE_DIR, or from weights/ in the repository.
    config: n_est (ensemble members), temp (softmax temperature)."""

    pooled = True
    weights = 'tabpfn-v2-regressor.ckpt'
    default = dict(n_est=8, temp=0.9)
    candidates = [dict(n_est=n, temp=t) for n in (4, 8, 16, 32) for t in (0.75, 0.9, 1.0)]

    def _fit(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        folder = os.environ.setdefault('TABPFN_MODEL_CACHE_DIR', os.path.join(root, 'weights'))
        if not os.path.exists(os.path.join(folder, self.weights)):
            raise FileNotFoundError(f'TabPFN: the file {self.weights} is not in {folder} (see README.md, Installation)')
        os.environ.setdefault('HF_HUB_OFFLINE', '1')
        os.environ.setdefault('TABPFN_DISABLE_TELEMETRY', '1')
        from tabpfn import TabPFNRegressor
        from tabpfn.constants import ModelVersion
        self.model = TabPFNRegressor.create_default_for_version(
            ModelVersion.V2, device=_device(), random_state=self.seeds[0], n_estimators=self.config['n_est'],
            softmax_temperature=self.config['temp'])
        X = np.c_[self.phi, self._indicators(self.facies), self.third]
        self.model.fit(X.astype(np.float32), self.y.astype(np.float32))

    def _qgrid(self, phi, facies, third, chunk=5000):
        X, out = np.c_[phi, self._indicators(facies), third].astype(np.float32), np.empty((len(phi), len(TAU)))
        for a in range(0, len(phi), chunk):
            q = self.model.predict(X[a:a + chunk], output_type='quantiles', quantiles=list(TAU))
            out[a:a + chunk] = np.stack([np.asarray(v, float) for v in q], 1)
        return np.maximum.accumulate(out, axis=1)[None]


ESTIMATORS = {'LinG-struct': LinGStruct, 'LinG': LinG, 'GMM': GMM, 'SCT': SCT, 'KDE': KDE, 'Vine': Vine, 'QRF': QRF,
              'MDN': MDN, 'Flow': Flow, 'TabPFN': TabPFN}


class Own:
    """A dependence model of the user: an object with fit(phi, facies, third, vsh) and one of
    quantiles(phi, facies, third, tau)  quantiles of the property at the probabilities tau, shape (n, len(tau))
    qgrid(phi, facies, third)           quantiles of logit(property) at numerics.TAU, shape (n, T) or (M, n, T)
    """

    def __init__(self, model):
        self.model = model

    def fit(self, phi, facies, third, vsh):
        self.model.fit(phi, facies, third, vsh)
        return self

    def qgrid(self, phi, facies, third):
        if hasattr(self.model, 'qgrid'):
            Q = np.asarray(self.model.qgrid(phi, facies, third), float)
        else:
            Q = logit(self.model.quantiles(phi, facies, third, TAU))
        return Q[None] if Q.ndim == 2 else Q


def make(estimator, config=None):
    """dependence model from its name and a configuration (dict; None: default), or from an own object."""
    if not isinstance(estimator, str):
        return Own(estimator)
    if estimator not in ESTIMATORS:
        raise ValueError(f'unknown estimator {estimator!r}: use {", ".join(ESTIMATORS)} or an own object')
    return ESTIMATORS[estimator](**(ESTIMATORS[estimator].default if config is None else config))
