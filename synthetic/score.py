"""Scores, tests and tables of the synthetic test."""
import numpy as np

from .truth import normal_scores


def energy_score(phi, vsh, true_phi, true_vsh, sd_phi, sd_vsh):
    """Energy score of the pair (porosity / sd_phi, shale volume / sd_vsh) at each cell; lower is better.
    phi, vsh: shape (realizations, cells); true_phi, true_vsh: shape (cells,)."""
    X = np.stack([phi / sd_phi, vsh / sd_vsh], -1)
    y = np.stack([true_phi / sd_phi, true_vsh / sd_vsh], -1)
    error = np.linalg.norm(X - y[None], axis=-1).mean(0)
    spread = np.linalg.norm(X[:, None] - X[None], axis=-1).sum((0, 1)) / len(X) ** 2
    return error - 0.5 * spread


def class_correlation(phi, vsh, label, classes):
    """correlation of the normal scores of porosity and shale volume in each class; NaN with fewer than five cells."""
    out = []
    for c in classes:
        k = label == c
        out.append(np.corrcoef(normal_scores(phi[k]), normal_scores(vsh[k]))[0, 1] if k.sum() >= 5 else np.nan)
    return np.array(out)


def mean_class_correlation(phi, vsh, labels, classes):
    """mean of class_correlation over realizations; phi, vsh, labels: shape (realizations, cells)."""
    r = np.array([class_correlation(*v, classes) for v in zip(phi, vsh, labels)])
    n = np.isfinite(r).sum(0)
    return np.where(n > 0, np.nansum(r, 0) / np.maximum(n, 1), np.nan)


def sign_flip_test(D, draws=100000, seed=1):
    """Two-sided sign-flip test of the mean of each row of D, shape (contrasts, truths), with the t statistic. The
    p-values are adjusted for the number of contrasts by the maximum of |t| (Westfall and Young). Returns t, p."""
    D = np.atleast_2d(np.asarray(D, float))
    n, rng, exceed = D.shape[1], np.random.default_rng(seed), np.zeros(len(D))
    t = D.mean(1) / (D.std(1, ddof=1) / np.sqrt(n))
    for a in range(0, draws, 5000):
        X = rng.choice([-1.0, 1.0], size=(min(5000, draws - a), 1, n)) * D[None]
        largest = np.abs(X.mean(2) / (X.std(2, ddof=1) / np.sqrt(n))).max(1)
        exceed += (largest[:, None] >= np.abs(t)[None] - 1e-12).sum(0)
    return t, (1 + exceed) / (1 + draws)


def bootstrap_interval(d, reference, draws=10000, seed=2):
    """95 % interval of sum(d) / sum(reference) over truths."""
    d, reference = np.asarray(d, float), np.asarray(reference, float)
    k = np.random.default_rng(seed).integers(0, len(d), (draws, len(d)))
    return np.percentile(d[k].sum(1) / reference[k].sum(1), [2.5, 97.5])


def compare(results, reference='CoSGS'):
    """Summary of the results of several truths of one generator (dicts of run.one_truth): one dict per method with
    score, difference     mean energy score, and its relative difference from the reference (negative: better)
    better, interval, p   number of truths with a lower score, 95 % interval, adjusted p (from six truths)
    by_distance           relative difference in the classes of distance to the nearest well
    correlation, correlation_specified, correlation_error
                          mean correlation of the normal scores in a class: realizations, hard cells, absolute
                          difference
    """
    methods, n = list(results[0]['methods']), len(results)

    def values(method, key):
        return np.array([r['methods'][method][key] for r in results], float)

    score = {m: values(m, 'score') for m in methods}
    others = [m for m in methods if m != reference]
    D = np.stack([score[m] - score[reference] for m in others])
    p = dict(zip(others, sign_flip_test(D)[1].tolist())) if n >= 6 else {}
    specified, out = np.array([r['specified'] for r in results], float), {}
    for m in methods:
        realized, far = values(m, 'correlation'), values(m, 'by_distance')
        ok = np.isfinite(realized) & np.isfinite(specified)
        d, far_reference = score[m] - score[reference], values(reference, 'by_distance')
        out[m] = dict(score=score[m].mean(), difference=d.sum() / score[reference].sum(), better=int((d < 0).sum()),
                      interval=bootstrap_interval(d, score[reference]).tolist() if n >= 6 else None,
                      p=p.get(m),
                      by_distance=(far.sum(0) / far_reference.sum(0) - 1).tolist(),
                      correlation=realized[ok].mean(), correlation_specified=specified[ok].mean(),
                      correlation_error=np.abs(realized - specified)[ok].mean())
    return out


def table(summary, n, limits, reference='CoSGS'):
    """text of a summary. n: number of truths; limits: limits of the classes of distance (m)."""
    edges = [0, *limits]
    names = [f'{a:g}-{b:g} m' for a, b in zip(edges[:-1], edges[1:])] + [f'> {edges[-1]:g} m']
    width = 11 * len(names)
    lines = [f'{"":16}{"energy score":^40}{"difference (%) by distance":>{width}}   {"correlation in a class":>22}',
             f'{"method":16}{"mean":>8}{"diff. (%)":>11}{"better in":>11}{"p":>10}'
             + ''.join(f'{v:>11}' for v in names) + f'   {"realized":>13}{"error":>9}']
    for m, r in summary.items():
        numbers = [f'{r["score"]:8.4f}', *[' ' * w for w in (11, 11, 10)], *[' ' * 11] * len(names)]
        if m != reference:
            p = '' if r['p'] is None else '<0.0001' if r['p'] < 1e-4 else f'{r["p"]:.4f}'
            numbers[1:4] = f'{100 * r["difference"]:+11.2f}', f'{r["better"]}/{n}'.rjust(11), p.rjust(10)
            numbers[4:] = [f'{100 * v:+11.2f}' for v in r['by_distance']]
        lines.append(f'{m:16}' + ''.join(numbers) + f'   {r["correlation"]:13.2f}{r["correlation_error"]:9.2f}')
    lines.append(f'{"hard cells":16}' + ' ' * (40 + width) + f'   {r["correlation_specified"]:13.2f}')
    return '\n'.join(lines)
