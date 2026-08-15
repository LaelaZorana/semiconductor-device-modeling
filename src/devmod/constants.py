"""Physical constants (SI) and room-temperature silicon parameters."""

import numpy as np

# Fundamental constants
Q = 1.602176634e-19        # elementary charge, C
KB = 1.380649e-23          # Boltzmann constant, J/K
EPS0 = 8.8541878128e-12    # vacuum permittivity, F/m

# Material parameters (silicon and SiO2 at 300 K)
EPS_SI = 11.7 * EPS0       # silicon permittivity, F/m
EPS_OX = 3.9 * EPS0        # SiO2 permittivity, F/m
NI_SI = 1.0e16             # silicon intrinsic carrier density, 1/m^3 (1e10 cm^-3)
EG_SI = 1.12               # silicon band gap, eV
NC_SI = 2.8e25             # conduction band effective DOS, 1/m^3
NV_SI = 1.04e25            # valence band effective DOS, 1/m^3
MU_N_SI = 0.135            # electron mobility, m^2/V/s (1350 cm^2/V/s)
MU_P_SI = 0.048            # hole mobility, m^2/V/s (480 cm^2/V/s)

T_ROOM = 300.0             # K


def thermal_voltage(T=T_ROOM):
    """Thermal voltage kT/q in volts."""
    return KB * T / Q


VT = thermal_voltage()


def debye_length(N, T=T_ROOM):
    """Extrinsic Debye length (m) for doping N (1/m^3)."""
    return np.sqrt(EPS_SI * KB * T / (Q * Q * N))
