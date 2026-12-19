"""Physical constants and the base cosmology of the template.

Units convention for the whole package:
    k, kB, kJ  -> h/Mpc
"""

''' Physical constants '''
C_KM_S = 299792.458        # speed of light [km/s]
H0_OVER_C = 100 / C_KM_S   # H0/c [h/Mpc]

''' Base cosmology: Planck 2018, TT,TE,EE+lowE+lensing (physical densities used for the template and for every
    CLASS run) '''
OMEGA_B_H2 = 0.02237
OMEGA_CDM_H2 = 0.1200
N_EFF = 3.046                  # massless neutrinos (Planck 2018 value of Neff)

''' Calibration of Background.from_theta_s. Valid only for the base cosmology: update H_LCDM (h from CLASS
    with w0 = -1, wa = 0) and Z_REC if it changes '''
H_LCDM = 0.6735918
OMEGA_R_H2 = 2.473e-5 * (1 + 0.2271 * N_EFF)  # photons + massless neutrinos (T_cmb = 2.7255 K)
Z_REC = 1088.78                                # redshift of recombination: z_rec from CLASS for the base
                                               # cosmology (maximum of the visibility function)

''' Horndeski parametrizations available '''
PARAMETRIZATIONS = ('propto_omega', 'dust')
