"""Compute GR + MG power spectra with hi_class and save them for the notebooks.

Edit the configuration block and run from the project root (hiclass_env activated):
    python scripts/compute_spectra.py

Every entry of JOBS is one data set (optional keys: z, cosmo), and RUN lists the ones computed in this launch:
    one background  -> data/spectra/<name>.pkl
    several         -> data/spectra/<name>/<background>.pkl, one file each.
Files already saved are skipped, so an interrupted run resumes by relaunching the script.

Every file stores all the parameters used (k, cK, cB, w0, wa, parametrization,
cosmology), so nothing needs to be remembered here.
"""
import time

import numpy as np

from hiclass_tools.config import BASE_COSMO
from hiclass_tools.spectra import SpectraSet, spectra_path

# ===================== Configuration =====================
PARAMETRIZATION = 'propto_omega'      # 'propto_omega' | 'dust'
WORKERS = 4                           # parallel processes (None: all cores)

LCDM = [(-1.0, 0.0)]
W0WA = [(-0.82, -0.65)]               # DESI DR2 Results IV (arXiv:2607.27410), DESI+CMB+DES-Dovekie
RANGE_GRID = [(w0, wa) for w0 in np.linspace(-1, -0.6, 5) for wa in np.linspace(-1.5, 0, 5)]

CK_HIGH = np.logspace(2, 7, 6)
CK_LOW = np.array([0.1, 0.2, 1.0, 2.0, 10.0, 20.0])
CB_RANGE = np.linspace(0.5, 1.5, 5)

# Range of application of the template (notebooks/range_application)
JOBS = [
    dict(name='range_LCDM_ckhigh', backgrounds=LCDM, k=np.geomspace(3e-4, 10, 100), cK=CK_HIGH, cB=CB_RANGE),
    dict(name='range_LCDM_cklow', backgrounds=LCDM, k=np.geomspace(3e-5, 1e-2, 100), cK=CK_LOW, cB=CB_RANGE),
    dict(name='range_w0wa_ckhigh', backgrounds=W0WA, k=np.geomspace(1e-4, 10, 100), cK=CK_HIGH, cB=CB_RANGE),
    dict(name='range_w0wa_cklow', backgrounds=W0WA, k=np.geomspace(1e-5, 1e-2, 100), cK=CK_LOW, cB=CB_RANGE),
    dict(name='range_DE_grid_wide', backgrounds=RANGE_GRID, k=np.logspace(-3, 1, 50),
         cK=np.logspace(3, 6, 10), cB=np.linspace(0.5, 1.5, 10)[1:]),   # without cB = 0.5
]

# Fits of the template (notebooks/fitting)
CK_FIT = np.logspace(3, 6, 10)
CB_FIT = np.linspace(0.5, 1.5, 10)
FIT_GRID_WIDE = [(w0, wa) for w0 in np.linspace(-1, -0.6, 21) for wa in np.linspace(-1.5, 0, 31)]
FIT_GRID = [(w0, wa) for w0 in np.linspace(-1, -0.7, 10) for wa in np.linspace(-1, 0, 10)]

JOBS += [
    dict(name='fit_LCDM', backgrounds=LCDM, k=np.geomspace(1e-3, 10, 100), cK=CK_FIT, cB=CB_FIT),
    dict(name='fit_w0wa', backgrounds=W0WA, k=np.geomspace(1e-3, 10, 100), cK=CK_FIT, cB=CB_FIT),
    dict(name='fit_DE_grid_wide', backgrounds=FIT_GRID_WIDE, k=np.logspace(-3, 1, 50), cK=CK_FIT, cB=CB_FIT),
    dict(name='fit_DE_grid', backgrounds=FIT_GRID, k=np.logspace(-3, 1, 50), cK=CK_FIT, cB=CB_FIT),
]

# Redshift dependence of the deviation (notebooks/redshift). CLASS needs z_max_pk to store P(k) at z > 0
REDSHIFTS = [0.0, 0.25, 0.5, 0.75]
JOBS += [
    dict(name=f'redshift_{bg_name}_z{z:.2f}', backgrounds=bg, k=np.geomspace(1e-3, 10, 100),
         cK=10**np.array([3.0, 4.5, 6.0]), cB=CB_RANGE, z=z, cosmo={**BASE_COSMO, 'z_max_pk': max(REDSHIFTS)})
    for bg_name, bg in [('LCDM', LCDM), ('w0wa', W0WA)] for z in REDSHIFTS
]

# Fit of the redshift dependence (notebooks/redshift/fit_redshift): the reduced grid of the robustness test
ROBUSTNESS_GRID = [(-0.8, -0.75), (-0.9, -0.3), (-0.9, -1.2), (-0.7, -0.3), (-0.7, -1.2)]
JOBS += [
    dict(name=f'redshift_grid_z{z:.2f}', backgrounds=ROBUSTNESS_GRID, k=np.logspace(-3, 1, 50),
         cK=10**np.array([3.5, 4.5, 5.5]), cB=np.array([0.75, 1.0, 1.25]), z=z,
         cosmo={**BASE_COSMO, 'z_max_pk': max(REDSHIFTS)})
    for z in REDSHIFTS
]

# Data sets computed in this launch, in this order (the others are only kept as a record of their parameters)
RUN = [f'redshift_grid_z{z:.2f}' for z in REDSHIFTS]
# =========================================================


def file_name(job, w0, wa):
    if len(job['backgrounds']) == 1:
        return job['name']
    return f"{job['name']}/w0_{w0:+.3f}_wa_{wa:+.3f}"


if __name__ == '__main__':
    jobs = {job['name']: job for job in JOBS}
    for job in (jobs[name] for name in RUN):
        print(f"===== {job['name']} =====")
        for w0, wa in job['backgrounds']:
            name = file_name(job, w0, wa)
            if spectra_path(name).exists():
                print(f'[skip] {name} already exists (delete the file to recompute)')
                continue

            t0 = time.time()
            spectra = SpectraSet.compute(job['k'], job['cK'], job['cB'], w0, wa, PARAMETRIZATION,
                                         cosmo=job.get('cosmo'), z=job.get('z', 0.0), workers=WORKERS)
            print(f'[saved] {spectra.save(name)} ({time.time() - t0:.0f} s)\n')
