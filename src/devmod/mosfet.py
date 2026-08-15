"""Compact MOSFET I-V models and threshold voltage extraction.

Models implemented (n-channel conventions, all quantities SI unless noted):

Long-channel square law (gradual channel approximation):
    Triode:      Id = mu Cox (W/L) [ (Vgs - Vth) Vds - Vds^2 / 2 ]
    Saturation:  Id = (mu Cox / 2) (W/L) (Vgs - Vth)^2 (1 + lambda Vds)

Velocity saturation (Toh/Ko/Meyer style compact model):
    Id_triode = mu_eff Cox (W/L) [ (Vgs-Vth) Vds - Vds^2/2 ] / (1 + Vds / (Ec L))
    Vdsat     = (Vgs - Vth) Ec L / (Vgs - Vth + Ec L)
    with Ec = 2 vsat / mu_eff. As Ec L -> infinity this recovers the square law.

Subthreshold conduction:
    Id = I0 exp((Vgs - Vth) / (n VT)) (1 - exp(-Vds / VT))
    with n = 1 + Cdep/Cox the ideality (subthreshold slope) factor and
    I0 = mu Cox (W/L) (n - 1) VT^2.
"""

import numpy as np

from .constants import VT


class MosfetParams:
    """Parameter container for the compact NMOS model."""

    def __init__(self, W=1e-6, L=1e-6, mu=0.04, Cox=8.6e-3, Vth=0.4,
                 n=1.3, lam=0.05, vsat=1e5, theta=0.0):
        self.W = W            # channel width, m
        self.L = L            # channel length, m
        self.mu = mu          # low-field mobility, m^2/V/s
        self.Cox = Cox        # oxide capacitance per area, F/m^2
        self.Vth = Vth        # threshold voltage, V
        self.n = n            # subthreshold ideality factor
        self.lam = lam        # channel length modulation, 1/V
        self.vsat = vsat      # saturation velocity, m/s
        self.theta = theta    # vertical-field mobility degradation, 1/V

    @property
    def k(self):
        """Transconductance parameter mu Cox W/L (A/V^2)."""
        return self.mu * self.Cox * self.W / self.L

    def mu_eff(self, Vgs):
        """Effective mobility with vertical-field degradation."""
        Vov = np.maximum(np.asarray(Vgs) - self.Vth, 0.0)
        return self.mu / (1.0 + self.theta * Vov)


def id_square_law(p, Vgs, Vds):
    """Long-channel square-law drain current (above-threshold part only)."""
    Vgs = np.asarray(Vgs, dtype=float)
    Vds = np.asarray(Vds, dtype=float)
    Vov = Vgs - p.Vth
    Id = np.zeros(np.broadcast(Vgs, Vds).shape)
    Vov_b, Vds_b = np.broadcast_arrays(Vov, Vds)
    on = Vov_b > 0
    triode = on & (Vds_b < Vov_b)
    sat = on & ~triode
    k = p.k
    Id = np.where(triode, k * (Vov_b * Vds_b - 0.5 * Vds_b**2), Id)
    Id = np.where(sat, 0.5 * k * Vov_b**2 * (1 + p.lam * Vds_b), Id)
    return Id


def vdsat_velocity_sat(p, Vgs):
    """Saturation voltage with velocity saturation."""
    Vov = np.maximum(np.asarray(Vgs, dtype=float) - p.Vth, 0.0)
    EcL = 2.0 * p.vsat / p.mu_eff(Vgs) * p.L
    return np.where(Vov > 0, Vov * EcL / (Vov + EcL + 1e-30), 0.0)


def id_velocity_sat(p, Vgs, Vds):
    """Drain current with velocity saturation (short-channel compact model)."""
    Vgs = np.asarray(Vgs, dtype=float)
    Vds = np.asarray(Vds, dtype=float)
    Vov = np.maximum(Vgs - p.Vth, 0.0)
    mu_eff = p.mu_eff(Vgs)
    EcL = 2.0 * p.vsat / mu_eff * p.L
    Vdsat = np.where(Vov > 0, Vov * EcL / (Vov + EcL + 1e-30), 0.0)
    beta = mu_eff * p.Cox * p.W / p.L

    Vov_b, Vds_b, Vdsat_b, beta_b, EcL_b = np.broadcast_arrays(
        Vov, Vds, Vdsat, beta, EcL)
    Vde = np.minimum(Vds_b, Vdsat_b)
    Id = beta_b * (Vov_b * Vde - 0.5 * Vde**2) / (1.0 + Vde / EcL_b)
    Id = np.where(Vds_b > Vdsat_b, Id * (1 + p.lam * (Vds_b - Vdsat_b)), Id)
    return np.where(Vov_b > 0, Id, 0.0)


def id_subthreshold(p, Vgs, Vds, T_vt=VT):
    """Subthreshold (weak inversion) diffusion current."""
    Vgs = np.asarray(Vgs, dtype=float)
    Vds = np.asarray(Vds, dtype=float)
    I0 = p.mu * p.Cox * (p.W / p.L) * (p.n - 1.0) * T_vt**2
    return (I0 * np.exp((Vgs - p.Vth) / (p.n * T_vt))
            * (1.0 - np.exp(-Vds / T_vt)))


def id_total(p, Vgs, Vds, model="vsat"):
    """Smoothly combined subthreshold + above-threshold current.

    The two asymptotes are joined by simple addition. The weak-inversion
    exponential is clamped at its Vgs = Vth value, so it carries the current
    below threshold, stays continuous through Vth, and becomes a negligible
    constant once the strong-inversion branch takes over.
    """
    strong = id_velocity_sat(p, Vgs, Vds) if model == "vsat" \
        else id_square_law(p, Vgs, Vds)
    Vgs_c = np.minimum(np.asarray(Vgs, dtype=float), p.Vth)
    weak = id_subthreshold(p, Vgs_c, np.asarray(Vds, dtype=float))
    return strong + weak


def subthreshold_swing(p, T_vt=VT):
    """Subthreshold swing S = n VT ln(10) in V/decade."""
    return p.n * T_vt * np.log(10.0)


def extract_vth_linear_extrapolation(Vgs, Id, Vds):
    """Threshold by linear extrapolation at the maximum-gm point.

    Fits the tangent of Id(Vgs) at max transconductance and extrapolates to
    Id = 0; Vth = intercept - Vds/2 (triode-region correction).
    """
    Vgs = np.asarray(Vgs, dtype=float)
    Id = np.asarray(Id, dtype=float)
    gm = np.gradient(Id, Vgs)
    i = int(np.argmax(gm))
    v_int = Vgs[i] - Id[i] / gm[i]
    return v_int - Vds / 2.0


def extract_vth_constant_current(Vgs, Id, W, L, Iref_per_square=1e-7):
    """Threshold at the gate voltage where Id = Iref (W/L), industry practice.

    Interpolates log10(Id) versus Vgs so the fit behaves well across decades.
    """
    Vgs = np.asarray(Vgs, dtype=float)
    Id = np.asarray(Id, dtype=float)
    Icrit = Iref_per_square * W / L
    good = Id > 0
    return float(np.interp(np.log10(Icrit),
                           np.log10(Id[good]), Vgs[good]))
