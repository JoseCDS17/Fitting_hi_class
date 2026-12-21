"""Spectra for the robustness test of the template against the base cosmology.

The template is calibrated on the base cosmology (Planck 2018). This script computes the spectra of a reduced grid
of models on cosmologies shifted within the Planck 2018 uncertainties, so that the template can be tested on them
without refitting (notebooks/robustness).

Run from the project root (hiclass_env activated):
    python scripts/robustness.py

Steps:
1. Planck 2018 covariance of (omega_b, omega_cdm, 100 theta), from the TT,TE,EE+lowE+lensing chains
   (data/planck2018, Cobaya covmat). A_s and n_s are not varied: in the linear P(k) the primordial spectrum
   multiplies P_MG and P_GR equally, so it cancels in y(k). CHECK_PRIMORDIAL verifies it with a few runs.
2. Cosmologies: the base one and, for each n in N_SIGMAS, the 6 ends of the principal axes of the n sigma ellipsoid
   (chi^2 = n^2), computed on the correlation matrix so that the three parameters are on the same footing.
3. For each cosmology, the spectra of the reduced grid: data/spectra/robustness/base/<background>.pkl and
   data/spectra/robustness/<n>sigma/<axis>/<background>.pkl.
   Files already saved are skipped, so an interrupted run resumes by relaunching the script.
"""
import json
import time
from pathlib import Path

import numpy as np

from hiclass_tools.config import BASE_COSMO, DATA_DIR
from hiclass_tools.spectra import SpectraSet, compute_pk, class_params_gr, class_params_mg, spectra_path

# ===================== Configuration =====================
PARAMETRIZATION = 'propto_omega'
WORKERS = 2                            # parallel processes (None: all cores)

COVMAT = DATA_DIR / 'planck2018' / 'base_TTTEEE_lensing_lowE_lowl_plikHM.covmat'
N_SIGMAS = [1, 3]                      # ellipsoids tested, in sigmas

# Reduced grid, away from the edges of the fitted range (w0 in [-1, -0.6], wa in [-1.5, 0])
BACKGROUNDS = [(-0.8, -0.75), (-0.9, -0.3), (-0.9, -1.2), (-0.7, -0.3), (-0.7, -1.2)]
cK = 10**np.array([3.5, 4.5, 5.5])
cB = np.array([0.75, 1.0, 1.25])
k = np.logspace(-3, 1, 50)             # h/Mpc, as in fit_DE_grid_wide

CHECK_PRIMORDIAL = False                # step 1: check that A_s and n_s cancel in y(k)
NAME = 'robustness'
# =========================================================

# CLASS name -> name in the Planck covmat
PARAMS = {'omega_b': 'omegabh2', 'omega_cdm': 'omegach2', '100*theta_s': 'theta'}


def planck_covariance(names):
    """Covariance of the Planck parameters `names` (marginalised over the rest)."""
    with open(COVMAT) as f:
        header = f.readline().lstrip('#').split()
    cov = np.loadtxt(COVMAT)
    idx = [header.index(n) for n in names]
    return cov[np.ix_(idx, idx)]


def shifted_cosmologies():
    """{label: (cosmo, shift in sigmas)}: the base cosmology ('base') and the ends of the axes of each ellipsoid of
    N_SIGMAS ('<n>sigma/axis<i><sign>')."""
    cov = planck_covariance(list(PARAMS.values()))
    sigma = np.sqrt(np.diag(cov))
    eigval, eigvec = np.linalg.eigh(cov / np.outer(sigma, sigma))

    center = np.array([BASE_COSMO[p] for p in PARAMS])
    out = {'base': (dict(BASE_COSMO), np.zeros(len(PARAMS)))}
    for n_sigma in N_SIGMAS:
        for n, i in enumerate(np.argsort(eigval), start=1):   # axis 1 = narrowest direction
            axis = n_sigma * np.sqrt(eigval[i]) * eigvec[:, i]
            axis *= np.sign(axis[np.argmax(np.abs(axis))])     # fixed orientation: largest component positive
            for sign, tag in ((+1, '+'), (-1, '-')):
                values = center + sign * axis * sigma
                cosmo = {**BASE_COSMO, **{p: float(v) for p, v in zip(PARAMS, values)}}
                out[f'{n_sigma}sigma/axis{n}{tag}'] = (cosmo, sign * axis)
    return out, sigma


def check_primordial(w0=-0.8, wa=-0.75, ck=10**4.5, cb=1.0, n_sigma=3):
    """Change A_s and n_s by n_sigma and print the change of y(k) for one model."""
    cov = planck_covariance(['logA', 'ns'])
    s_logA, s_ns = np.sqrt(np.diag(cov))

    def deviation(cosmo):
        pk_gr, _, _ = compute_pk(class_params_gr(w0, wa, cosmo), k)
        pk_mg, _, _ = compute_pk(class_params_mg(ck, cb, w0, wa, PARAMETRIZATION, cosmo), k)
        return pk_mg / pk_gr - 1

    y0 = deviation(BASE_COSMO)
    shifted = {**BASE_COSMO, 'A_s': BASE_COSMO['A_s'] * np.exp(n_sigma * s_logA), 'n_s': BASE_COSMO['n_s'] + n_sigma * s_ns}
    y1 = deviation(shifted)
    print(f"Primordial check (A_s x {np.exp(n_sigma * s_logA):.4f}, n_s {n_sigma * s_ns:+.4f}): "
          f"max|dy| = {np.max(np.abs(y1 - y0)):.2e}, max|y| = {np.max(np.abs(y0)):.2e}")


def file_name(label, w0, wa):
    return f'{NAME}/{label}/w0_{w0:+.3f}_wa_{wa:+.3f}'


if __name__ == '__main__':
    if CHECK_PRIMORDIAL:
        check_primordial()

    cosmologies, sigma = shifted_cosmologies()

    # Record of the cosmologies, read by the analysis notebook
    record = {label: {'cosmo': {p: cosmo[p] for p in PARAMS}, 'shift_sigma': shift.tolist()}
              for label, (cosmo, shift) in cosmologies.items()}
    record_path = Path(spectra_path(f'{NAME}/cosmologies')).with_suffix('.json')
    record_path.parent.mkdir(parents=True, exist_ok=True)
    record_path.write_text(json.dumps({'params': list(PARAMS), 'sigma': sigma.tolist(), 'n_sigmas': N_SIGMAS,
                                       'cosmologies': record}, indent=2))

    for label, (cosmo, shift) in cosmologies.items():
        print(f"===== {label}: " + ', '.join(f'{p} = {cosmo[p]:.6g}' for p in PARAMS)
              + f"  (shift in sigma: {np.round(shift, 2).tolist()}) =====")
        for w0, wa in BACKGROUNDS:
            name = file_name(label, w0, wa)
            if spectra_path(name).exists():
                print(f'[skip] {name} already exists (delete the file to recompute)')
                continue

            t0 = time.time()
            spectra = SpectraSet.compute(k, cK, cB, w0, wa, PARAMETRIZATION, cosmo=cosmo, workers=WORKERS)
            print(f'[saved] {spectra.save(name)} ({time.time() - t0:.0f} s)\n')
