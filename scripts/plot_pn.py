"""Run the 1D drift-diffusion PN junction solver: band diagram, carriers, I-V."""

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from devmod import pn_junction as pn

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)


def main():
    Na, Nd = 1e23, 1e23  # 1e17 cm^-3 each side
    dev = pn.PNJunction1D(Na=Na, Nd=Nd, length=4e-6, N=801, tau=1e-7)
    dev.solve_equilibrium()

    Vbi = pn.built_in_potential(Na, Nd)
    W, xn, xp = pn.depletion_width(Na, Nd)
    print(f"Analytic Vbi = {Vbi:.4f} V, depletion width = {W*1e9:.1f} nm")
    print(f"Numeric depletion width = {dev.depletion_width_numeric()*1e9:.1f} nm")

    # Band diagram and carrier profiles at equilibrium
    x, Ec, Ev, Efn, Efp = dev.band_diagram()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    um = x * 1e6
    ax[0].plot(um, Ec, label="Ec")
    ax[0].plot(um, Ev, label="Ev")
    ax[0].plot(um, Efn, "--", color="gray", label="EF")
    ax[0].set_xlabel("x (um)")
    ax[0].set_ylabel("Energy (eV)")
    ax[0].set_title(f"Equilibrium band diagram (Vbi = {Vbi:.3f} V)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    _, n, p = dev.carrier_densities()
    ax[1].semilogy(um, n * 1e-6, label="n")
    ax[1].semilogy(um, p * 1e-6, label="p")
    ax[1].set_xlabel("x (um)")
    ax[1].set_ylabel("Carrier density (cm$^{-3}$)")
    ax[1].set_title("Carrier profiles")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "pn_equilibrium.png"), dpi=150)

    # Forward bias band diagram (quasi-Fermi splitting)
    devf = pn.PNJunction1D(Na=Na, Nd=Nd, length=4e-6, N=801, tau=1e-7)
    devf.solve_equilibrium()
    for step in [0.1, 0.2, 0.3, 0.4]:
        devf.solve_bias(step)
    x, Ec, Ev, Efn, Efp = devf.band_diagram()
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.plot(x * 1e6, Ec, label="Ec")
    ax.plot(x * 1e6, Ev, label="Ev")
    ax.plot(x * 1e6, Efn, "--", label="Efn")
    ax.plot(x * 1e6, Efp, "--", label="Efp")
    ax.set_xlabel("x (um)")
    ax.set_ylabel("Energy (eV)")
    ax.set_title("Band diagram at Va = 0.4 V forward bias")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "pn_forward_bias_bands.png"), dpi=150)

    # I-V curve with bias stepping for convergence
    dev_iv = pn.PNJunction1D(Na=Na, Nd=Nd, length=4e-6, N=601, tau=1e-7)
    dev_iv.solve_equilibrium()
    Va_arr = np.arange(0.025, 0.501, 0.025)
    J = []
    for Va in Va_arr:
        J.append(dev_iv.solve_bias(Va))
    J = np.array(J)
    J_ideal = pn.ideal_diode_current(Va_arr, Na, Nd)
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.semilogy(Va_arr, np.abs(J) * 1e-4, "o-", label="drift-diffusion solver")
    ax.semilogy(Va_arr, np.abs(J_ideal) * 1e-4, "--",
                label="ideal diode (Shockley)")
    ax.set_xlabel("Va (V)")
    ax.set_ylabel("|J| (A/cm$^2$)")
    ax.set_title("PN junction forward I-V")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "pn_iv_curve.png"), dpi=150)
    print("I-V sweep complete; final J =", J[-1], "A/m^2")


if __name__ == "__main__":
    main()
