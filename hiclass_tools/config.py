"""Paths and the base cosmology passed to CLASS.

Units convention for the whole package:
    k, kB, kJ  -> h/Mpc
    P(k)       -> (Mpc/h)^3
"""
from pathlib import Path

from horndeski_template.constants import N_EFF, OMEGA_B_H2, OMEGA_CDM_H2

''' Paths '''
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / 'data'

''' Base cosmology (single source of truth for every CLASS run) '''
BASE_COSMO = {
    'output': 'mPk',
    'P_k_max_h/Mpc': 20,

    # Planck 2018, TT,TE,EE+lowE+lensing (A_s from the derived parameters). theta_s is the value CLASS computes
    # for that cosmology (h = 0.6736) with massless neutrinos: it differs from Planck's theta_*, defined at a
    # different redshift
    '100*theta_s': 1.04030,
    'omega_b': OMEGA_B_H2,
    'omega_cdm': OMEGA_CDM_H2,

    'A_s': 2.100e-9,
    'n_s': 0.9649,

    'N_ur': N_EFF,      # massless neutrinos: a mass of 0.06 eV changes y(k) by less than 1%
}
