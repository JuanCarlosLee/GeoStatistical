"""pfpost: exchangeable dependence models for finished realizations of porosity and shale volume.

Input   one or more finished realizations (facies, porosity phi0, shale volume V0) on any grid, in which shale volume
        was simulated independently of porosity by any software, and the hard cells (cells with well data).
Output  the same realizations with a new shale volume V that follows a conditional distribution
        F(Vsh | porosity, facies, third input) estimated from the hard cells. Facies and porosity are not changed.

Minimal use (arrays of one shape; the hard cells are given by their flat index):

    import pfpost
    hard = dict(index=idx, facies=fac_d, phi=phi_d, vsh=vsh_d)
    pf = pfpost.Framework(x, y, z, hard, structure=structure, estimator='LinG-struct')
    V = pf.apply(facies, phi, vsh, range_h=1000.0, range_v=10.0, nugget=0.2)
    pf.print_report()

Command line: python -m pfpost --help. Guide: docs/USER_GUIDE.md, docs/TUTORIAL.md.
"""
from .estimators import ESTIMATORS
from .framework import Framework, block_folds, cross_validate, krige_residuals
from .numerics import TAU

__version__ = '1.0.0'
__all__ = ['ESTIMATORS', 'Framework', 'TAU', 'block_folds', 'cross_validate', 'krige_residuals']
