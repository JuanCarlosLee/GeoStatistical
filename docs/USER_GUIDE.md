# User guide

The package `pfpost` post-processes finished realizations of porosity and shale volume so that shale volume follows a
dependence model estimated from the wells. It works with realizations of any software on any grid, with any number of wells,
facies and geological structures. [TUTORIAL.md](TUTORIAL.md) shows every function on a small example.

1. [What it does](#1-what-it-does)
2. [Input](#2-input)
3. [Python interface](#3-python-interface)
4. [Options](#4-options)
5. [Output and what to check](#5-output-and-what-to-check)
6. [Command line](#6-command-line)
7. [Own dependence models](#7-own-dependence-models)
8. [Run time and memory](#8-run-time-and-memory)
9. [Limits](#9-limits)
10. [Messages](#10-messages)

## 1. What it does

The input is a realization whose shale volume was simulated independently of porosity, for example by SGS. The output has the
same facies and porosity and a new shale volume. For every cell, the percentile of the simulated shale volume within its class
(geological structure and facies) is kept, and the cell receives the shale volume with that percentile in the conditional
distribution F(Vsh | porosity, facies, third input), which is estimated from the hard cells (cells with well data). At the hard
cells, the percentiles are corrected by simple kriging of residuals, so that the well data are honoured without a jump. The
equations are Eqs. (3) to (6) of the paper.

Spatial continuity therefore comes from the simulation, and the relation between the two properties comes from the dependence
model, which can be exchanged without a new simulation.

## 2. Input

**Grid.** Arrays `x`, `y`, `z` with the coordinates of the cell centres, in the shape of the realizations, for example
(nz, ny, nx); flat arrays of equal length are possible as well. `x` and `y` may be given per column, shape (ny, nx). `z` is
depth or elevation. The units must be those of the ranges. If the simulation was run in a flattened (stratigraphic) space and
the layers are steep, use the coordinates of that space for `z`, and give the true depth as an array in `inputs` if depth is to
be the third input.

**Hard cells.** A dictionary with one entry per cell with well data:

| Key | Content |
|---|---|
| `index` | flat index of the cell in the arrays (C order: `numpy.ravel_multi_index((k, j, i), shape)`) |
| `facies` | facies code (integer) |
| `phi` | porosity; NaN where it is missing (the cell is then used only for conditioning) |
| `vsh` | shale volume, 0 to 1 |
| `fold` | optional: fold number for the cross-validation (`config='cv'`); `block_folds` forms folds from blocks along each well |

**Realization.** Arrays `facies`, `phi`, `vsh` of the grid shape. The realization should honour the hard cells. The percentiles
are computed from all active cells of a class, so the full realization is needed even if only a part of the cells is evaluated.

**Geological structure** (optional). An integer array with the structure of every cell, or one value per layer. Percentiles,
residual kriging and LinG-struct use classes of structure and facies. Without it, the classes are the facies.

## 3. Python interface

```python
import numpy as np, pfpost

hard = dict(index=idx, facies=fac_d, phi=phi_d, vsh=vsh_d)
pf = pfpost.Framework(x, y, z, hard, structure=structure, estimator='LinG-struct')
V = pf.apply(facies, phi, vsh, range_h=1000.0, range_v=10.0, nugget=0.2)
pf.print_report()
```

`Framework` fits the dependence model once; `apply` is then called for each realization with the correlogram of that
realization.

| Function | Purpose |
|---|---|
| `Framework(x, y, z, hard, structure, estimator, config, inputs, limits)` | fits a dependence model on the hard cells |
| `.apply(facies, phi, vsh, range_h, nugget, range_v, azimuth, model, active, cells, table)` | returns the new shale volume of a realization |
| `.report`, `.print_report()` | checks per class of the last realization (Section 5) |
| `.config`, `.cv` | configuration in use; losses of all candidates after `config='cv'` |
| `block_folds(well, z, block, folds)` | fold numbers for the cross-validation: consecutive cells of a well form a block |
| `cross_validate(estimator, phi, facies, third, vsh, fold, configs)` | cross-validation losses of a list of configurations |
| `krige_residuals(...)` | simple kriging with the correlogram options of `apply` |

## 4. Options

**estimator**: the dependence model.

| Name | Model | Third input | Needs |
|---|---|---|---|
| `LinG-struct` (default) | linear relation of normal scores, one per class; the model that collocated cosimulation is meant to impose | structure | – |
| `LinG` | linear relation of normal scores, one per facies | not used | – |
| `GMM` | Gaussian mixture | optional | scikit-learn |
| `SCT` | stepwise conditional transform (bins) | optional | – |
| `KDE` | kernel density (cloud transform) | optional | – |
| `Vine` | vine copula | optional | pyvinecopulib |
| `QRF` | quantile regression forest | one or more | quantile-forest |
| `MDN` | mixture density network, five members | one or more | PyTorch |
| `Flow` | conditional flow, five members | one or more | PyTorch |
| `TabPFN` | pretrained tabular foundation model | one or more | PyTorch, tabpfn, weights; a GPU is recommended |

**inputs**: the third input besides porosity and facies: `'depth'` (the coordinate `z`), `'structure'` (the structure index), or
an array with any other attribute of the cells. A list of these gives several inputs, for example `['depth', 'structure']`. With
few wells, a depth input can describe variations that are local to the wells, so that inputs should be compared.

**config**: `None` takes the default of the estimator, a middle choice among its candidates. `'cv'` selects the candidate with
the lowest loss in a leave-one-fold-out cross-validation (CRPS of shale volume) and is recommended. A dictionary sets the values
directly:

| Estimator | Keys and candidates (default) |
|---|---|
| `LinG-struct` | `nmin`: classes with fewer hard cells use the whole facies (2); `tail`: length of the tails of the histograms beyond the data as a fraction of their range (`None`: tails to the physical limits) |
| `GMM` | `K` components 1, 2, 3 (2); `third` use of the third input False, True (True); `reg` regularization 0.001, 0.01 (0.01) |
| `SCT` | `nb` bins 2, 3, 4, 5, 6, 8 (4); `third` (False) |
| `KDE` | `mult` multiplier of Scott's bandwidth 0.5, 0.75, 1, 1.5, 2, 3 (1); `third` (True) |
| `Vine` | `third` (True); `family` of the copulas 'param', 'tll', 'all' ('param'); `criterion` 'aic', 'bic' ('aic') |
| `QRF` | `leaf` smallest leaf 3, 5, 10, 20 (10); `mf` inputs per split 1, 2, 3 (2) |
| `MDN` | `K` components 2, 3, 5 (3); `H` width 16, 32 (16); `wd` weight decay 0.0001, 0.001 (0.001) |
| `Flow` | `H` width 32, 64, 128 (64); `steps` 2000, 6000 (2000); `wd` 0, 0.001 (0.001) |
| `TabPFN` | `n_est` ensemble members 4, 8, 16, 32 (8); `temp` softmax temperature 0.75, 0.9, 1 (0.9) |

**range_h, range_v, nugget, azimuth, model**: the correlogram of the simulated shale volume (normal scores), as it was set in
the software. `range_h` is one number, or (major, minor) with the major direction `azimuth` in degrees clockwise from the y
axis. `model` is `'exponential'` (practical range), `'spherical'`, or a function of the scaled distance. `nugget` is a fraction
of the sill. These values affect only the surroundings of the hard cells.

**active**: boolean array of the cells to use; by default every cell with a facies code of the hard cells and finite values.

**cells**: flat indices of the cells to compute, for example a sample for a quick test.

**table**: `(100, 200)` tabulates the quantiles once for 100 porosities and 200 values of the third input per facies and
interpolates. The table is kept for the next realizations. The report gives its error for 1000 cells per facies.

**limits**: physical limits of the second property. The default (0, 1) is that of shale volume. With other limits, for example
(-2, 4) for the logarithm of permeability, the same functions apply to another property.

## 5. Output and what to check

`apply` returns the shale volume in the shape of the grid: NaN in inactive cells, the measured values at the hard cells.
`print_report` prints one line per class:

| Column | Meaning | Expected |
|---|---|---|
| `corr hard`, `before`, `after` | correlation of the normal scores of porosity and shale volume: hard cells, realization before and after | `after` close to `hard` for LinG-struct; for other models it depends on the porosities of the realization |
| `edist before`, `after` | energy distance between the joint distribution of the realization and that of the hard cells | `after` smaller than `before`; an increase is a warning |
| `outside` | share of cells whose third input lies outside the range of the hard cells of the class | small; otherwise the model extrapolates (built-in estimators use the value at the end of the range of the facies) |
| `hard` | number of hard cells | with fewer than about ten, the relation of the class is poorly known; consider `nmin=10` |

The line below the table gives the largest difference at the hard cells before they are set to their measured values. It should
be small (below 0.01); larger values occur with a quantile table or if the realization does not honour the hard cells.

These checks need no truth. They do not show whether a model is accurate away from the wells. For that, synthetic truths are
needed (`synthetic/`, [tutorial, part 2](TUTORIAL.md#part-2-synthetic-test)).

## 6. Command line

```bash
python -m pfpost --grid grid.npz --hard hard.csv --realization r01.npz r02.npz --out results \
                 --range-h 1000 --range-v 10 --nugget 0.2 --estimator LinG-struct
```

| File | Content |
|---|---|
| `grid.npz` | arrays `x`, `y`, `z`, optionally `structure`, `active` |
| `hard.csv` | header `index` or `i,j,k` (zero-based; i along x, j along y, k layer), then `facies`, `phi` (empty if missing), `vsh`, optionally `fold` or `well` |
| `r01.npz` | arrays `facies`, `phi`, `vsh` |

Results: `results/r01_LinG-struct.npz` (array `vsh`) and `results/r01_LinG-struct_report.csv`. `--config cv` selects the
configuration by cross-validation (needs the column `fold` or `well`), `--inputs both` gives depth and structure together,
`--table 100 200` uses a quantile table, and `python -m pfpost --help` lists all options.

## 7. Own dependence models

Any object with the two methods below can be passed as `estimator`:

```python
class MyModel:
    def fit(self, phi, facies, third, vsh):            # arrays of the hard cells with porosity
        ...
    def quantiles(self, phi, facies, third, tau):      # shale volume at the probabilities tau, shape (len(phi), len(tau))
        ...

pf = pfpost.Framework(x, y, z, hard, structure=structure, estimator=MyModel(), inputs='structure')
```

The quantiles must not decrease with `tau`. `tau` has 1004 levels from 0.00001 to 0.99999. With a list in `inputs`, `third` has
one column per input. The class `LinearLogit` in `example/tutorial.py` is a complete example.

## 8. Run time and memory

Measured on one CPU core for a realization of one million cells: one minute for LinG-struct cell by cell, and 2 seconds with
`table=(100, 200)`, after the table was made (less than a second for LinG-struct, 6 seconds for KDE). TabPFN needs about 1 ms per
cell on a GPU, so that its table (40,000 evaluations) takes less than a minute, whereas one million cells take about a quarter
of an hour. The memory is that of the arrays of the grid plus about 1 GB. Residual kriging solves one linear system per class; a
few thousand hard cells per class are possible.

## 9. Limits

- One continuous property is post-processed at a time, given one other property, facies and a third input.
- The facies and the porosity of the realization are taken as they are. Errors of these two are not corrected.
- The dependence model is estimated from the hard cells only. With few wells it can be wrong away from them, and the
  cross-validation at the wells does not show it.
- The percentiles are kept, so the histogram of the new shale volume is not that of the input: it follows from the porosities of
  the realization and the model.

## 10. Messages

| Message | Meaning |
|---|---|
| `hard cells must be active cells of the realization` | a hard cell is inactive or has no value in the realization, or the index order differs from that of the arrays |
| `active cells without porosity or shale volume` | the array `active` contains cells with missing values |
| `the realization does not honour the facies of n hard cells` | the class of these cells is taken from the hard cells; check the realization or the index order |
| `LinG-struct: classes ... with fewer than ten hard cells` | relation from very few cells; `config=dict(nmin=10)` uses the facies instead |
| `active cells with a facies code without hard cells keep their shale volume` | no model exists for this facies |
| `config: a dict, None, or 'cv' together with hard['fold']` | add fold numbers to the hard cells, for example with `block_folds` |
| `TabPFN: the file tabpfn-v2-regressor.ckpt is not in ...` | the weights are missing; see the installation in `README.md` |
