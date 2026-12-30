# Tutorial

Part 1 post-processes realizations with the package `pfpost` on a small grid (one minute, no compiler). Part 2 compares the
methods on synthetic truths (four minutes, needs a C compiler). Both need only the packages in `requirements.txt`. All data are
made up.

## Part 1: post-processing of realizations

```bash
python example/tutorial.py
```

The script prints the numbers shown below (complete output: `example/expected_output.txt`) and writes its files and the figure to
`example/out/`. Its code is short and can be used as a template.

### Step 1: data

The grid has 40 x 30 columns of 50 m and 40 layers of 2 m, three geological structures and three wells with 40 hard cells each.
The function `make_data` in `example/tutorial_data.py` takes the role of the modeling software. It returns the hard cells and 20
finished realizations of facies (1 sand, 2 shale), porosity and shale volume. Shale volume was simulated independently of
porosity, so the relation of the two properties is lost away from the wells. In the truth the relation differs between the
structures, and the structures dip: they do not follow depth.

### Step 2: one realization with LinG-struct

```python
pf = pfpost.Framework(x, y, z, hard, structure=structure, estimator='LinG-struct', config=dict(tail=0.05))
V = pf.apply(facies, phi, vsh, range_h=600, range_v=12, nugget=0.2, model='spherical')
pf.print_report()
```

```
structure facies    cells  hard | corr hard  before   after | edist before   after | outside
        1      1     6573    22 |     -0.89   -0.13   -0.91 |        0.022   0.010 |     0 %
        1      2     7827    14 |     -0.59   -0.03   -0.63 |        0.032   0.008 |     0 %
        2      1     8397    24 |     -0.72   -0.13   -0.79 |        0.030   0.014 |     0 %
        2      2     9603    21 |     -0.90   -0.22   -0.94 |        0.018   0.008 |     0 %
        3      1     8104    25 |     -0.80   -0.20   -0.82 |        0.015   0.004 |     0 %
        3      2     7496    14 |     -0.33   -0.15   -0.46 |        0.013   0.008 |     0 %
largest difference at the hard cells before they are set to their values: 5.7e-05
```

The correlation of the hard cells (`corr hard`) is nearly lost in the realization (`before`) and is restored in every class
(`after`). The energy distance to the joint distribution of the hard cells decreases. The hard cells are honoured by the kriged
residuals.

![Section and relation before and after](tutorial.png)

*Top: section through the second well. Bottom: porosity and shale volume in the sand of each structure.*

### Step 3: choice of the configuration

The candidates of the kernel density model (KDE) are compared by cross-validation over blocks of eight cells (16 m) along the
wells, once with depth and once with the geological structure as third input:

```python
hard['fold'] = pfpost.block_folds(well, z_of_hard_cells, block=8, folds=5)
kde = pfpost.Framework(x, y, z, hard, structure=structure, estimator='KDE', inputs='structure', config='cv')
print(kde.config, kde.cv[0][1])
```

```
third input depth: {'mult': 0.75, 'third': True}, CRPS 0.0918 (worst candidate 0.1012)
third input structure: {'mult': 0.75, 'third': True}, CRPS 0.0410 (worst candidate 0.1011)
```

The structure describes the relation better, as it should with these data. (`third: True` means that the third input is used.)

### Step 4: other models and scores

Every model is applied to the 20 realizations. Because the truth is known here, the realizations can be scored (energy score of
porosity and shale volume at 3000 cells, lower is better):

```
independent simulation     0.8024
LinG-struct                0.8008 (-0.2 %), 0.1 s per realization
KDE, depth                 0.8735 (+8.9 %), 0.4 s per realization
KDE, structure             0.8001 (-0.3 %), 0.2 s per realization
own model (LinearLogit)    0.8009 (-0.2 %), 0.1 s per realization
```

- The gains are small, because the score also contains the uncertainty of facies and porosity, which the post-processing does not
  change.
- A wrong third input does harm. With dipping structures, a relation that was learned as a function of depth at the wells does
  not hold elsewhere, and the score is worse than without any relation. The report of step 2 and the cross-validation of step 3
  should therefore be read together with a test on synthetic truths (part 2).
- `LinearLogit` is an own model (linear regression of the logit of shale volume). It needs only the two functions `fit` and
  `quantiles`; see the class in `example/tutorial.py`.

### Step 5: P10, P50 and P90

`quantiles.npz` holds the 10th, 50th and 90th percentiles of shale volume over the realizations for every cell.

### Step 6: command line

The script also writes the grid, the hard cells and one realization as files (`grid.npz`, `hard.csv`, `r01.npz`), so that the
formats can be inspected. Step 2 from the command line:

```bash
python -m pfpost --grid example/out/grid.npz --hard example/out/hard.csv --realization example/out/r01.npz \
                 --out example/out/cli --range-h 600 --range-v 12 --nugget 0.2 --model spherical --config '{"tail": 0.05}'
```

### Your own data

1. Export facies, porosity and shale volume of each realization and the cell coordinates as arrays of one shape, for example
   (layers, rows, columns).
2. List the hard cells with their flat index and values, and check that `facies.ravel()[index]` equals their facies.
3. Give the geological structure of each cell or layer if the simulation was run separately for the structures.
4. Use the correlogram of the simulated shale volume for `range_h`, `range_v`, `nugget` and `model`.
5. Start with `LinG-struct`, read the report, then compare other models. The [user guide](USER_GUIDE.md) explains every option.

## Part 2: synthetic test

```bash
python synthetic/run.py                                         # two truths per generator, about four minutes on two cores
python synthetic/run.py --seeds 1 2 3 4 5 6 7 8 9 10            # more truths; tests are reported from six truths
python synthetic/run.py --models PF-LinG-struct PF-TabPFN PF-TabPFN-struct    # other models (these need requirements-neural.txt)
```

Away from the wells a realization can be scored only if the truth is known. The test therefore runs the comparison on synthetic
truths, with the steps of the synthetic tests of the paper on a virtual case. `synthetic/settings.toml` describes the case: a grid
of 40 x 25 columns of 80 m and 60 layers of 2.5 m, four dipping geological structures, three virtual wells, made-up well data, and
the variograms. For each truth:

1. **Truth** (`truth.py`). A generator makes facies, porosity and shale volume in all cells. In T1 (linear) shale volume follows a
   Gaussian copula with porosity, in T2 (mixing) a spatially correlated sand fraction mixes sand and shale, which gives a nonlinear
   relation that changes with depth and structure, and in T0 (independent) shale volume does not depend on porosity within a facies.
2. **Hard cells**. The values of the truth at the virtual wells are the only data that the methods receive.
3. **Realizations** (`emulator.py`, `seqsim.c`). The emulator of the modeling software makes two realizations for each of eight
   scenarios (four horizontal ranges, two nuggets): facies by SIS, porosity and shale volume by independent SGS, and both
   collocated cosimulations (CoSGS: shale volume given porosity; CoSGS-rev: porosity given shale volume).
4. **Framework** (`pfpost`). Shale volume of the independent realizations is post-processed with each dependence model. The
   configurations are selected beforehand by cross-validation on the made-up well data. `PF-KDE` has depth as third input,
   `PF-KDE-struct` the geological structure, and `PF-QRF-both` would have the two together.
5. **Scores** (`score.py`). The energy score of porosity and shale volume is computed at 2000 cells away from the wells and compared
   with that of CoSGS.

### Expected result

The run prints the selected configurations and one table per generator (complete output: `synthetic/expected_output.txt`). The scores
should agree to about three digits; small differences between computers come from the libraries. The table of T2:

```
T2 (mixing), 2 truth(s), differences from CoSGS
                              energy score                     difference (%) by distance   correlation in a class
method              mean  diff. (%)  better in         p    0-400 m  400-800 m    > 800 m        realized    error
SGS               0.8994      +1.13        0/2                +0.42      +1.21      +1.44           -0.05     0.70
CoSGS             0.8894                                                                            -0.77     0.02
CoSGS-rev         0.8911      +0.20        0/2                +0.29      +0.38      -0.27           -0.78     0.02
PF-LinG-struct    0.8879      -0.16        2/2                -0.91      +0.01      -0.04           -0.73     0.03
PF-LinG           0.8853      -0.46        2/2                -1.18      -0.54      +0.23           -0.65     0.14
PF-KDE            0.8836      -0.65        2/2                -1.39      -0.75      +0.09           -0.54     0.23
PF-KDE-struct     0.8867      -0.30        2/2                -0.94      -0.24      -0.01           -0.60     0.16
PF-QRF            0.8865      -0.32        2/2                -1.05      -0.32      +0.18           -0.65     0.14
PF-QRF-struct     0.8883      -0.12        1/2                -0.48      -0.14      +0.18           -0.68     0.09
hard cells                                                                                          -0.76
```

- `diff. (%)` is the relative difference of the energy score from that of CoSGS; negative values are better. `better in` counts the
  truths with a lower score. The next columns give the difference by distance to the nearest well.
- `realized` is the correlation of the normal scores of porosity and shale volume within a class (structure and facies), averaged
  over classes and realizations; the last line gives that of the hard cells. `error` is the mean absolute difference between the
  two. Independent SGS loses the correlation, and LinG-struct reproduces it. The other models describe the relation per facies or
  as a function of the inputs, so that their correlation within a class can differ from that of the hard cells.
- Two truths per generator show that every step runs, but not which method is better. For a comparison, use 20 truths or more.
  The numbers are not results of the paper, because the grid, the wells and the relation of the well data are different.

A run that was stopped continues with the missing truths. The results of each truth and the summary are written to `synthetic/out/`.

### Another case

Copy `synthetic/settings.toml`, change the values, and run `python synthetic/run.py --settings my_settings.toml --out my_folder`. The
functions also work with other well data: `truth.calibrate` takes the statistics from any set of hard cells, and `truth.generate`
and `emulator.realize` take any grid of layers as described in `case.make_grid`.
