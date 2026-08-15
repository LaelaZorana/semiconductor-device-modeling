"""1D PN junction: analytic depletion theory and a drift-diffusion solver.

Analytic (depletion approximation) results used for validation:
    Built-in potential:  Vbi = VT ln(Na Nd / ni^2)
    Depletion width:     W   = sqrt( 2 eps (Vbi - Va) / q * (1/Na + 1/Nd) )
    Ideal diode:         J   = J0 (exp(Va/VT) - 1)

Numerical solver: coupled Poisson + electron/hole continuity equations on a
uniform 1D grid, discretized with the Scharfetter-Gummel exponential-fitting
scheme and solved self-consistently by Gummel iteration. All internal
quantities are normalized: potential by VT, densities by ni, length by the
intrinsic Debye length LDi = sqrt(eps VT / (q ni)).
"""

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

from .constants import (Q, EPS_SI, NI_SI, VT, MU_N_SI, MU_P_SI,
                        NC_SI, NV_SI, EG_SI)


# ----------------------------- analytic theory -----------------------------

def built_in_potential(Na, Nd, ni=NI_SI, Vt=VT):
    """Built-in potential Vbi (V) of an abrupt junction."""
    return Vt * np.log(Na * Nd / ni**2)


def depletion_width(Na, Nd, Va=0.0, ni=NI_SI, Vt=VT):
    """Total depletion width (m) and its n/p-side split (xn, xp)."""
    Vbi = built_in_potential(Na, Nd, ni, Vt)
    W = np.sqrt(2 * EPS_SI * (Vbi - Va) / Q * (1 / Na + 1 / Nd))
    xn = W * Na / (Na + Nd)
    xp = W * Nd / (Na + Nd)
    return W, xn, xp


def ideal_diode_current(Va, Na, Nd, tau_n=1e-6, tau_p=1e-6,
                        ni=NI_SI, Vt=VT):
    """Ideal (Shockley) diode current density J (A/m^2).

    J0 = q ni^2 (Dn / (Ln Na) + Dp / (Lp Nd)) for a long-base diode.
    """
    Dn = MU_N_SI * Vt
    Dp = MU_P_SI * Vt
    Ln = np.sqrt(Dn * tau_n)
    Lp = np.sqrt(Dp * tau_p)
    J0 = Q * ni**2 * (Dn / (Ln * Na) + Dp / (Lp * Nd))
    return J0 * (np.exp(np.asarray(Va) / Vt) - 1.0)


# --------------------------- numerical utilities ---------------------------

def bernoulli(x):
    """Bernoulli function B(x) = x / (exp(x) - 1), numerically safe."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    small = np.abs(x) < 1e-10
    out[small] = 1.0 - x[small] / 2.0
    xs = np.clip(x[~small], -500, 500)
    out[~small] = xs / np.expm1(xs)
    return out


class PNJunction1D:
    """Drift-diffusion solver for an abrupt 1D PN junction (p side at x<0).

    Parameters
    ----------
    Na, Nd : acceptor / donor densities (1/m^3)
    length : total device length (m), junction at the center
    N : number of grid points
    tau : SRH lifetime (s) for both carriers
    """

    def __init__(self, Na=1e23, Nd=1e23, length=4e-6, N=601, tau=1e-7):
        self.Na, self.Nd, self.tau = Na, Nd, tau
        self.ni, self.Vt = NI_SI, VT
        self.LDi = np.sqrt(EPS_SI * VT / (Q * NI_SI))
        self.x = np.linspace(-length / 2, length / 2, N)   # m
        self.xn = self.x / self.LDi                        # normalized
        self.h = self.xn[1] - self.xn[0]
        # Net doping (normalized by ni): +Nd on the n side (x>0)
        self.C = np.where(self.x < 0, -Na / self.ni, Nd / self.ni)
        # Normalized mobilities (only their ratio and Vt scaling matter)
        self.mun = MU_N_SI
        self.mup = MU_P_SI
        self.tau_n = tau / (self.LDi**2 / (MU_N_SI * VT))  # in units of LDi^2/Dn
        # Solution state (normalized): psi, n, p
        self.psi = None
        self.n = None
        self.p = None

    # -- boundary values from charge neutrality + Boltzmann statistics ------
    def _equilibrium_boundaries(self):
        C = self.C
        # Charge neutrality solved for the majority carrier to avoid
        # catastrophic cancellation when |C| >> 1
        s = 0.5 * (np.abs(C) + np.sqrt(C**2 + 4.0))  # majority density / ni
        nb = np.where(C >= 0, s, 1.0 / s)
        pb = np.where(C >= 0, 1.0 / s, s)
        psib = np.log(nb)
        return psib, nb, pb

    def solve_equilibrium(self, tol=1e-10, maxiter=200):
        """Solve the nonlinear Poisson equation at zero bias by Newton."""
        psib, nb, pb = self._equilibrium_boundaries()
        psi = psib.copy()
        h2 = self.h**2
        N = len(psi)
        for _ in range(maxiter):
            n = np.exp(psi)
            p = np.exp(-psi)
            F = np.zeros(N)
            F[1:-1] = (psi[:-2] - 2 * psi[1:-1] + psi[2:]) / h2 \
                - (n[1:-1] - p[1:-1] - self.C[1:-1])
            main = -2.0 / h2 - (n + p)
            J = diags([np.ones(N - 1) / h2, main, np.ones(N - 1) / h2],
                      [-1, 0, 1], format="csc").tolil()
            J[0, :] = 0; J[0, 0] = 1.0
            J[-1, :] = 0; J[-1, -1] = 1.0
            F[0] = psi[0] - psib[0]
            F[-1] = psi[-1] - psib[-1]
            dpsi = spsolve(J.tocsc(), -F)
            psi += np.clip(dpsi, -2, 2)
            if np.max(np.abs(dpsi)) < tol:
                break
        self.psi, self.n, self.p = psi, np.exp(psi), np.exp(-psi)
        return psi

    # -- Scharfetter-Gummel continuity matrices -----------------------------
    def _continuity_solve(self, psi, carrier, R_lin, R_const, bc):
        """Solve one SG-discretized continuity equation with SRH source.

        div J = R;  R is linearized as R_lin * u + R_const where u is the
        unknown density. bc = (u_left, u_right).
        """
        N = len(psi)
        d = np.diff(psi)
        if carrier == "n":
            Bp, Bm = bernoulli(d), bernoulli(-d)      # J_{i+1/2} ~ Bp n_{i+1} - Bm n_i
        else:
            Bp, Bm = bernoulli(-d), bernoulli(d)
        h2 = self.h**2
        lower = np.zeros(N - 1)
        upper = np.zeros(N - 1)
        main = np.ones(N)
        lower[:-1] = Bm[:-1] / h2       # A[i, i-1] for i = 1..N-2
        upper[1:] = Bp[1:] / h2         # A[i, i+1] for i = 1..N-2
        main[1:-1] = -(Bp[:-1] + Bm[1:]) / h2
        A = diags([lower, main, upper], [-1, 0, 1], format="csc").tolil()
        rhs = np.zeros(N)
        rhs[1:-1] = R_const[1:-1]
        for i in range(1, N - 1):
            A[i, i] -= R_lin[i]
        A[0, :] = 0; A[0, 0] = 1.0; rhs[0] = bc[0]
        A[-1, :] = 0; A[-1, -1] = 1.0; rhs[-1] = bc[1]
        return spsolve(A.tocsc(), rhs)

    def solve_bias(self, Va, tol=1e-8, maxiter=300, damping=1.0):
        """Gummel iteration at applied bias Va (V, forward positive).

        The bias is applied to the p-side contact; potentials are normalized.
        Returns the current density J (A/m^2).
        """
        if self.psi is None:
            self.solve_equilibrium()
        va = Va / self.Vt
        psib, nb, pb = self._equilibrium_boundaries()
        # Contact potentials: p side raised by va (forward bias)
        psi_l = psib[0] + va
        psi_r = psib[-1]
        psi = self.psi + va * (self.x < 0)  # initial guess: shift p side
        psi[0], psi[-1] = psi_l, psi_r
        n, p = self.n.copy(), self.p.copy()
        # Quasi-Fermi levels (normalized): phin, phip
        phin = np.zeros_like(psi)
        phip = np.zeros_like(psi)
        phin[:] = va * (self.x < 0)
        phip[:] = va * (self.x < 0)

        h2 = self.h**2
        N = len(psi)
        for it in range(maxiter):
            # --- Poisson with Boltzmann densities at fixed quasi-Fermi levels
            for _ in range(50):
                n = np.exp(psi - phin)
                p = np.exp(phip - psi)
                F = np.zeros(N)
                F[1:-1] = (psi[:-2] - 2 * psi[1:-1] + psi[2:]) / h2 \
                    - (n[1:-1] - p[1:-1] - self.C[1:-1])
                main = -2.0 / h2 - (n + p)
                Jm = diags([np.ones(N - 1) / h2, main, np.ones(N - 1) / h2],
                           [-1, 0, 1], format="csc").tolil()
                Jm[0, :] = 0; Jm[0, 0] = 1.0
                Jm[-1, :] = 0; Jm[-1, -1] = 1.0
                F[0] = psi[0] - psi_l
                F[-1] = psi[-1] - psi_r
                dpsi = spsolve(Jm.tocsc(), -F)
                psi += np.clip(dpsi, -1, 1)
                if np.max(np.abs(dpsi)) < 1e-10:
                    break

            # --- SRH recombination, linearized in the solved carrier
            # R = (n p - 1) / (tau (n + p + 2)) (normalized, ni=1)
            denom = self.tau_n * (n + p + 2.0)
            # electron continuity: R_lin * n + R_const
            n_new = self._continuity_solve(
                psi, "n",
                R_lin=p / denom, R_const=-1.0 / denom,
                bc=(nb[0], nb[-1]))
            p_new = self._continuity_solve(
                psi, "p",
                R_lin=(self.mun / self.mup) * n / denom,
                R_const=-(self.mun / self.mup) / denom,
                bc=(pb[0], pb[-1]))
            n_new = np.maximum(n_new, 1e-30)
            p_new = np.maximum(p_new, 1e-30)

            dn = np.max(np.abs(n_new - n) / (np.abs(n) + 1))
            dp = np.max(np.abs(p_new - p) / (np.abs(p) + 1))
            n = n + damping * (n_new - n)
            p = p + damping * (p_new - p)
            phin = psi - np.log(np.maximum(n, 1e-30))
            phip = psi + np.log(np.maximum(p, 1e-30))
            if max(dn, dp) < tol:
                break

        self.psi, self.n, self.p = psi, n, p
        return self.current_density()

    def current_density(self):
        """Total current density J (A/m^2) from Scharfetter-Gummel fluxes."""
        psi, n, p = self.psi, self.n, self.p
        d = np.diff(psi)
        h = self.h
        # Normalized SG fluxes on edges
        Jn = (bernoulli(d) * n[1:] - bernoulli(-d) * n[:-1]) / h
        Jp = -(bernoulli(-d) * p[1:] - bernoulli(d) * p[:-1]) / h
        # Denormalize: J = q Dn ni / LDi * Jn_hat (Dn = mu_n VT)
        scale_n = Q * self.mun * self.Vt * self.ni / self.LDi
        scale_p = Q * self.mup * self.Vt * self.ni / self.LDi
        Jtot = scale_n * Jn + scale_p * Jp
        # Total current is constant; take the median to suppress edge noise
        return float(np.median(Jtot))

    # -- post-processing ----------------------------------------------------
    def band_diagram(self):
        """Return (x [m], Ec, Ev, Efn, Efp) in eV relative to intrinsic level."""
        psiV = self.psi * self.Vt
        phin_V = (self.psi - np.log(np.maximum(self.n, 1e-30))) * self.Vt
        phip_V = (self.psi + np.log(np.maximum(self.p, 1e-30))) * self.Vt
        # Intrinsic level Ei = -q psi (reference); bands offset by Eg/2
        Ei = -psiV
        dEc = 0.5 * EG_SI + 0.5 * VT * np.log(NC_SI / NV_SI)
        Ec = Ei + dEc
        Ev = Ei - (EG_SI - dEc)
        Efn = -phin_V
        Efp = -phip_V
        return self.x, Ec, Ev, Efn, Efp

    def carrier_densities(self):
        """Return (x [m], n, p) in 1/m^3."""
        return self.x, self.n * self.ni, self.p * self.ni

    def depletion_width_numeric(self, frac=0.5):
        """Estimate depletion width as the region where |net charge| exceeds
        frac * |doping| (space-charge criterion)."""
        rho = self.C - (self.n - self.p)   # normalized net (uncompensated)
        depleted = np.abs(rho) > frac * np.abs(self.C)
        if not depleted.any():
            return 0.0
        idx = np.where(depleted)[0]
        return float(self.x[idx[-1]] - self.x[idx[0]])
