"""Compute GR + MG power spectra with hi_class and save them for the notebooks.

Edit the configuration block and run from the project root (hiclass_env activated):
    python scripts/compute_spectra.py

Every entry of JOBS is one data set:
    one background  -> data/spectra/<name>.pkl
    several         -> data/spectra/<name>/<background>.pkl, one file each.
Files already saved are skipped, so an interrupted run resumes by relaunching the script.

Every file stores all the parameters used (k, cK, cB, w0, wa, parametrization,
cosmology), so nothing needs to be remembered here.
"""
import time

import numpy as np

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
# =========================================================


def file_name(job, w0, wa):
    if len(job['backgrounds']) == 1:
        return job['name']
    return f"{job['name']}/w0_{w0:+.3f}_wa_{wa:+.3f}"


if __name__ == '__main__':
    for job in JOBS:
        print(f"===== {job['name']} =====")
        for w0, wa in job['backgrounds']:
            name = file_name(job, w0, wa)
            if spectra_path(name).exists():
                print(f'[skip] {name} already exists (delete the file to recompute)')
                continue

            t0 = time.time()
            spectra = SpectraSet.compute(job['k'], job['cK'], job['cB'], w0, wa, PARAMETRIZATION, workers=WORKERS)
            print(f'[saved] {spectra.save(name)} ({time.time() - t0:.0f} s)\n')
