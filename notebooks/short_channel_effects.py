# %% [markdown]
# # Short channel effects: Vth roll-off and DIBL
# Runnable notebook, with the longer writeup in docs/scaling_and_reliability.md.
#
# It's tempting to treat Vth as a device constant, but at short channel
# lengths it isn't. Two classic effects move it. The first is charge sharing
# (Yau's model), where the source and drain junctions support part of the
# depletion charge under the gate, so Vth falls as L shrinks. The second is
# drain induced barrier lowering, where the drain field reaches back and pulls
# down the source barrier. I model that as delta Vth = -sigma Vds, and sigma
# grows exponentially once L drops below a characteristic scale length.

# %%
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from devmod import mosfet, mos_cv
from devmod.constants import Q, EPS_SI, EPS_OX

RESULTS = os.path.join(HERE, "..", "results")
os.makedirs(RESULTS, exist_ok=True)

Na = 5e23
tox = 3e-9
Cox = EPS_OX / tox
Vth_long = mos_cv.threshold_voltage_mos(Na, tox, Vfb=-0.9)
xj = 30e-9  # junction depth
Wm = mos_cv.max_depletion_width(Na)

# %% [markdown]
# Yau's charge sharing expression, which I apply directly:
# delta Vth = -(q Na Wm / Cox) (xj / L) (sqrt(1 + 2 Wm / xj) - 1)

# %%
L = np.logspace(np.log10(30e-9), np.log10(1e-6), 60)
dVth_cs = -(Q * Na * Wm / Cox) * (xj / L) * (np.sqrt(1 + 2 * Wm / xj) - 1)
Vth_L = Vth_long + dVth_cs

# DIBL: sigma(L) = sigma0 exp(-L / l_c), characteristic length from the
# scale-length model l_c ~ sqrt(eps_si tox Wm / eps_ox)
l_c = np.sqrt(EPS_SI / EPS_OX * tox * Wm)
sigma = 0.6 * np.exp(-L / (2.5 * l_c))
Vds_hi, Vds_lo = 1.2, 0.05
DIBL_mV_V = sigma * 1e3  # mV per V

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].semilogx(L * 1e9, Vth_L, label="Vth (Vds = 0.05 V)")
ax[0].semilogx(L * 1e9, Vth_L - sigma * (Vds_hi - Vds_lo), "--",
               label="Vth (Vds = 1.2 V)")
ax[0].set_xlabel("L (nm)")
ax[0].set_ylabel("Vth (V)")
ax[0].set_title("Vth roll-off and DIBL shift")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3, which="both")
ax[1].semilogx(L * 1e9, DIBL_mV_V)
ax[1].set_xlabel("L (nm)")
ax[1].set_ylabel("DIBL (mV/V)")
ax[1].set_title(f"DIBL vs channel length (l_c = {l_c*1e9:.1f} nm)")
ax[1].grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "short_channel_effects.png"), dpi=150)

# %% [markdown]
# You can see DIBL directly in transfer curves. The short device's
# subthreshold curve slides left as Vds rises, while the long device barely
# moves.

# %%
Vgs = np.linspace(0, 1.0, 300)
fig, ax = plt.subplots(figsize=(6.2, 4.4))
for L_pick, style in [(1e-6, "-"), (60e-9, "--")]:
    i = np.argmin(np.abs(L - L_pick))
    for Vds in [0.05, 1.2]:
        p = mosfet.MosfetParams(W=1e-6, L=L_pick, Cox=Cox,
                                Vth=Vth_L[i] - sigma[i] * (Vds - Vds_lo),
                                n=1.25 if L_pick > 100e-9 else 1.45)
        Id = mosfet.id_total(p, Vgs, Vds)
        ax.semilogy(Vgs, np.maximum(Id, 1e-16), style,
                    label=f"L = {L_pick*1e9:.0f} nm, Vds = {Vds} V")
ax.set_xlabel("Vgs (V)")
ax.set_ylabel("Id (A)")
ax.set_title("DIBL in subthreshold transfer characteristics")
ax.legend(fontsize=7)
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "dibl_transfer_curves.png"), dpi=150)
print(f"DIBL at L = 60 nm: {DIBL_mV_V[np.argmin(np.abs(L-60e-9))]:.0f} mV/V")
