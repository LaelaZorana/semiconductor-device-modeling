"""Generate MOSFET characteristic plots and threshold extraction figures."""

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from devmod import mosfet
from devmod.mosfet import MosfetParams

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)


def main():
    p = MosfetParams(W=10e-6, L=1e-6, Vth=0.4, lam=0.05, theta=0.3)
    p_short = MosfetParams(W=10e-6, L=0.1e-6, Vth=0.4, lam=0.08, theta=0.3)

    # Output characteristics: long channel vs velocity saturated
    Vds = np.linspace(0, 1.8, 200)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for Vgs in [0.6, 0.9, 1.2, 1.5, 1.8]:
        ax[0].plot(Vds, 1e3 * mosfet.id_square_law(p, Vgs, Vds),
                   label=f"Vgs = {Vgs:.1f} V")
        ax[1].plot(Vds, 1e3 * mosfet.id_velocity_sat(p_short, Vgs, Vds),
                   label=f"Vgs = {Vgs:.1f} V")
    ax[0].set_title("Long channel (square law), L = 1 um")
    ax[1].set_title("Velocity saturated, L = 0.1 um")
    for a in ax:
        a.set_xlabel("Vds (V)")
        a.set_ylabel("Id (mA)")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "mosfet_output_characteristics.png"), dpi=150)

    # Transfer characteristics with subthreshold region
    Vgs = np.linspace(0, 1.8, 400)
    Id_lin = mosfet.id_total(p, Vgs, 0.05)
    Id_sat = mosfet.id_total(p, Vgs, 1.5)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(Vgs, 1e3 * Id_lin, label="Vds = 0.05 V")
    ax[0].plot(Vgs, 1e3 * Id_sat, label="Vds = 1.5 V")
    ax[0].set_ylabel("Id (mA)")
    ax[1].semilogy(Vgs, np.maximum(Id_lin, 1e-15), label="Vds = 0.05 V")
    ax[1].semilogy(Vgs, np.maximum(Id_sat, 1e-15), label="Vds = 1.5 V")
    ax[1].set_ylabel("Id (A)")
    S = mosfet.subthreshold_swing(p) * 1e3
    ax[1].set_title(f"Subthreshold swing = {S:.0f} mV/dec")
    for a in ax:
        a.set_xlabel("Vgs (V)")
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "mosfet_transfer_characteristics.png"), dpi=150)

    # Threshold extraction demonstration on generated data with noise
    rng = np.random.default_rng(7)
    Vds_meas = 0.05
    Id_meas = mosfet.id_total(p, Vgs, Vds_meas) * (1 + 0.002 * rng.standard_normal(Vgs.size))
    # Light smoothing before differentiation, as done with measured data
    kernel = np.ones(9) / 9.0
    Id_smooth = np.convolve(Id_meas, kernel, mode="same")
    Id_smooth[:4] = Id_meas[:4]
    Id_smooth[-4:] = Id_meas[-4:]
    vth_le = mosfet.extract_vth_linear_extrapolation(Vgs[5:-5], Id_smooth[5:-5], Vds_meas)
    vth_cc = mosfet.extract_vth_constant_current(Vgs, np.maximum(Id_meas, 1e-15), p.W, p.L)

    gm = np.gradient(Id_smooth, Vgs)
    i = int(np.argmax(gm))
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.plot(Vgs, 1e3 * Id_meas, label="generated Id data")
    tang = gm[i] * (Vgs - Vgs[i]) + Id_meas[i]
    ax.plot(Vgs, 1e3 * np.maximum(tang, 0), "--",
            label=f"max-gm tangent, Vth = {vth_le:.3f} V")
    ax.axvline(vth_cc, color="gray", ls=":",
               label=f"constant current, Vth = {vth_cc:.3f} V")
    ax.set_xlabel("Vgs (V)")
    ax.set_ylabel("Id (mA)")
    ax.set_ylim(0, None)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title("Threshold voltage extraction (true Vth = 0.400 V)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "mosfet_vth_extraction.png"), dpi=150)
    print(f"Vth linear extrapolation: {vth_le:.4f} V")
    print(f"Vth constant current:     {vth_cc:.4f} V")


if __name__ == "__main__":
    main()
