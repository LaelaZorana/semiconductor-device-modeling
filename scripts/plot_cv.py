"""MOS capacitor C-V curves and parameter extraction demonstration."""

import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from devmod import mos_cv
from devmod.constants import EPS_OX

RESULTS = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS, exist_ok=True)


def main():
    Na = 5e23          # 5e17 cm^-3
    tox = 4e-9         # 4 nm
    Vfb = -0.9

    Vg = np.linspace(-2.5, 2.5, 600)
    _, C_lf = mos_cv.cv_curve(Na, tox, Vfb, Vg=Vg, mode="lf")
    _, C_hf = mos_cv.cv_curve(Na, tox, Vfb, Vg=Vg, mode="hf")
    Cox = EPS_OX / tox

    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.plot(Vg, C_lf / Cox, label="low frequency")
    ax.plot(Vg, C_hf / Cox, label="high frequency")
    ax.axhline(1.0, color="gray", ls=":", lw=0.8)
    ax.set_xlabel("Vg (V)")
    ax.set_ylabel("C / Cox")
    ax.set_title(f"MOS C-V, tox = {tox*1e9:.0f} nm, Na = {Na*1e-6:.0e} cm$^{{-3}}$")
    for label, xpos in [("accumulation", -2.0), ("depletion", -0.2),
                        ("inversion", 1.8)]:
        ax.annotate(label, xy=(xpos, 0.15), fontsize=8, ha="center")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "mos_cv_curves.png"), dpi=150)

    # Extraction from the generated high-frequency curve
    C_acc = C_hf[np.argmin(Vg)]          # strong accumulation value
    C_acc = C_hf[0]
    Cmin = C_hf.min()
    tox_x = mos_cv.extract_tox(C_acc)
    Na_x = mos_cv.extract_doping_from_cmin(Cmin, Cox)
    print(f"Extracted tox = {tox_x*1e9:.2f} nm (true {tox*1e9:.2f} nm)")
    print(f"Extracted Na  = {Na_x*1e-6:.3e} cm^-3 (true {Na*1e-6:.3e} cm^-3)")

    with open(os.path.join(RESULTS, "cv_extraction.txt"), "w") as f:
        f.write(f"tox extracted {tox_x*1e9:.3f} nm, true {tox*1e9:.3f} nm\n")
        f.write(f"Na extracted {Na_x:.4e} m^-3, true {Na:.4e} m^-3\n")


if __name__ == "__main__":
    main()
