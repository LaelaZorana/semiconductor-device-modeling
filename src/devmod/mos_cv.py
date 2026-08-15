"""MOS capacitor electrostatics and C-V modeling (p-type substrate NMOS cap).

Surface charge from the exact one-dimensional solution of Poisson's equation
with Boltzmann statistics (Sze eq. form):

    F(psi_s) = sqrt( exp(-u) + u - 1 + (ni/Na)^2 (exp(u) - u - 1) ),
    u = psi_s / VT
    Qs = -sign(psi_s) sqrt(2) (eps_si VT / LD) F(psi_s)

Semiconductor capacitance Cs = -dQs/dpsi_s, total low-frequency capacitance
C = Cox Cs / (Cox + Cs). The high-frequency curve replaces the inversion-layer
response beyond threshold with the depletion capacitance frozen at maximum
depletion width.

Extraction utilities recover tox from accumulation capacitance and substrate
doping from the high-frequency Cmin using the maximum depletion width
relation, solved iteratively because phiF depends on Na.
"""

import numpy as np
from scipy.optimize import brentq

from .constants import Q, EPS_SI, EPS_OX, NI_SI, VT


def flatband_psi_grid(Vg_min=-3, Vg_max=3, num=1201):
    return np.linspace(Vg_min, Vg_max, num)


def bulk_potential(Na, ni=NI_SI, Vt=VT):
    """Bulk Fermi potential phiF = VT ln(Na/ni), positive for p-type."""
    return Vt * np.log(Na / ni)


def _F(u, r2):
    """Normalized space-charge function; r2 = (ni/Na)^2."""
    # exp terms clipped for numerical safety
    um = np.clip(-u, -700, 700)
    up = np.clip(u, -700, 700)
    arg = np.exp(um) + u - 1.0 + r2 * (np.exp(up) - u - 1.0)
    return np.sqrt(np.maximum(arg, 0.0))


def surface_charge(psi_s, Na, ni=NI_SI, Vt=VT):
    """Total semiconductor charge per area Qs (C/m^2) versus surface potential."""
    psi_s = np.asarray(psi_s, dtype=float)
    LD = np.sqrt(EPS_SI * Vt / (Q * Na))   # extrinsic Debye length
    r2 = (ni / Na) ** 2
    u = psi_s / Vt
    return -np.sign(psi_s) * np.sqrt(2.0) * (EPS_SI * Vt / LD) * _F(u, r2)


def gate_voltage(psi_s, Na, tox, Vfb=0.0, ni=NI_SI, Vt=VT):
    """Gate voltage for a given surface potential: Vg = Vfb + psi_s - Qs/Cox."""
    Cox = EPS_OX / tox
    return Vfb + psi_s - surface_charge(psi_s, Na, ni, Vt) / Cox


def semiconductor_capacitance(psi_s, Na, ni=NI_SI, Vt=VT):
    """Cs = |dQs/dpsi_s| (F/m^2), analytic derivative of the exact Qs."""
    psi_s = np.asarray(psi_s, dtype=float)
    LD = np.sqrt(EPS_SI * Vt / (Q * Na))
    r2 = (ni / Na) ** 2
    u = psi_s / Vt
    F = _F(u, r2)
    dF = (1.0 - np.exp(np.clip(-u, -700, 700))
          + r2 * (np.exp(np.clip(u, -700, 700)) - 1.0)) / (2.0 * np.maximum(F, 1e-30))
    Cs = np.sqrt(2.0) * (EPS_SI / LD) * np.abs(dF)
    # Flat band limit: Cs = eps/LD
    Cs = np.where(np.abs(u) < 1e-6, EPS_SI / LD, Cs)
    return Cs


def cv_curve(Na, tox, Vfb=0.0, Vg=None, mode="lf", ni=NI_SI, Vt=VT):
    """Low- or high-frequency C-V curve of a p-substrate MOS capacitor.

    Returns (Vg, C) with C per unit area (F/m^2).
    """
    Cox = EPS_OX / tox
    psi = np.linspace(-0.4, 2.0 * bulk_potential(Na, ni, Vt) + 0.45, 4001)
    Vg_psi = gate_voltage(psi, Na, tox, Vfb, ni, Vt)
    Cs = semiconductor_capacitance(psi, Na, ni, Vt)
    if mode == "hf":
        # Beyond strong inversion the inversion charge cannot follow the AC
        # signal: cap Cs by the depletion capacitance at maximum width.
        Wm = max_depletion_width(Na, ni, Vt)
        Cd_min = EPS_SI / Wm
        phi_th = 2.0 * bulk_potential(Na, ni, Vt)
        Cs = np.where(psi >= phi_th, Cd_min, np.minimum(Cs, np.where(
            psi > 0.5 * phi_th, np.maximum(Cs * 0 + EPS_SI /
            np.sqrt(2 * EPS_SI * np.maximum(psi, 1e-3) / (Q * Na)), Cd_min), Cs)))
    C = Cox * Cs / (Cox + Cs)
    if Vg is None:
        return Vg_psi, C
    return Vg, np.interp(Vg, Vg_psi, C)


def max_depletion_width(Na, ni=NI_SI, Vt=VT):
    """Maximum depletion width Wm = sqrt(4 eps phiF / (q Na))."""
    phiF = bulk_potential(Na, ni, Vt)
    return np.sqrt(4.0 * EPS_SI * phiF / (Q * Na))


def threshold_voltage_mos(Na, tox, Vfb=0.0, ni=NI_SI, Vt=VT):
    """Ideal MOS threshold: Vth = Vfb + 2 phiF + sqrt(4 eps q Na phiF)/Cox."""
    Cox = EPS_OX / tox
    phiF = bulk_potential(Na, ni, Vt)
    return Vfb + 2 * phiF + np.sqrt(4 * EPS_SI * Q * Na * phiF) / Cox


# ------------------------------- extraction --------------------------------

def extract_tox(C_acc):
    """Oxide thickness from the accumulation capacitance (C_acc ~ Cox)."""
    return EPS_OX / C_acc


def extract_doping_from_cmin(Cmin, Cox, ni=NI_SI, Vt=VT):
    """Substrate doping from the high-frequency minimum capacitance.

    Solves Cmin = Cox Cdm/(Cox + Cdm) with Cdm = eps_si / Wm(Na) iteratively
    (phiF depends weakly on Na).
    """
    Cdm = Cox * Cmin / (Cox - Cmin)

    def resid(logNa):
        Na = 10.0 ** logNa
        return EPS_SI / max_depletion_width(Na, ni, Vt) - Cdm

    return 10.0 ** brentq(resid, 19.0, 26.0)
