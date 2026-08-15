# %% [markdown]
# # Reliability models: electromigration, NBTI, hot carrier injection
# Runnable notebook, with the longer writeup in docs/scaling_and_reliability.md.
#
# You might think reliability is a qualification detail that comes after
# design, but lifetime models set real limits on current density and voltage
# that circuit designers have to respect from day one. Three workhorse models
# carry most of that load.
#
# 1. Electromigration follows Black's equation,
#    MTTF = A J^(-n) exp(Ea / kT), with n near 2 and Ea about 0.7 eV for Al
#    or about 0.9 eV for Cu.
# 2. NBTI degradation follows a reaction diffusion power law,
#    delta Vth(t) = A exp(-Ea/kT) Eox^gamma t^n, with n near 1/6.
# 3. Hot carrier lifetime follows the lucky electron substrate current model,
#    tau = C (Isub/W)^(-m), with m near 3.

# %%
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KB_EV = 8.617333262e-5  # eV/K

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(RESULTS, exist_ok=True)

# %% [markdown]
# ## Black's equation for electromigration
# I plot MTTF against current density at several temperatures for a Cu line
# with Ea = 0.9 eV and n = 2, and I calibrate the prefactor so that
# 1 MA/cm^2 at 105 C gives a ten year median lifetime. That's the usual
# anchoring convention.

# %%
Ea_em, n_em = 0.9, 2.0
J = np.logspace(5.5, 7.5, 100)  # A/cm^2
T_cal = 105 + 273.15
A_em = (10 * 365 * 24) / (1e6 ** -n_em * np.exp(Ea_em / (KB_EV * T_cal)))

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for Tc in [85, 105, 125]:
    T = Tc + 273.15
    mttf = A_em * J ** -n_em * np.exp(Ea_em / (KB_EV * T))
    ax[0].loglog(J, mttf / (365 * 24), label=f"T = {Tc} C")
ax[0].axhline(10, color="gray", ls=":", lw=0.8)
ax[0].set_xlabel("J (A/cm$^2$)")
ax[0].set_ylabel("MTTF (years)")
ax[0].set_title("Black's equation, Cu (Ea = 0.9 eV, n = 2)")
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3, which="both")

# Arrhenius acceleration factor between stress (150 C) and use (105 C)
T_use, T_stress = 105 + 273.15, 150 + 273.15
AF = np.exp(Ea_em / KB_EV * (1 / T_use - 1 / T_stress))
print(f"EM thermal acceleration 150C vs 105C: {AF:.1f}x")

# %% [markdown]
# ## NBTI power law degradation
# The shift follows delta Vth(t) = A exp(-Ea/kT) Eox^gamma t^n with n = 1/6,
# which is the H2 diffusion signature, and I define lifetime as the time to
# reach a 50 mV shift. Bias and temperature both accelerate it hard.

# %%
Ea_nbti, gamma, n_nbti = 0.12, 2.5, 1.0 / 6.0
t = np.logspace(0, 9, 200)  # seconds
tox = 2e-9
A_nbti = 3.0e-5  # prefactor at the 105 C reference, gives multi-year lifetimes
for Vg, Tc in [(1.0, 105), (1.2, 105), (1.2, 125)]:
    Eox = Vg / tox / 1e8  # MV/cm
    # Arrhenius factor referenced to 105 C so A_nbti is the 105 C prefactor
    arrh = np.exp(-Ea_nbti / KB_EV * (1 / (Tc + 273.15) - 1 / 378.15))
    dvth = A_nbti * arrh * Eox ** gamma * t ** n_nbti
    ax[1].loglog(t, dvth * 1e3, label=f"Vg = {Vg} V, T = {Tc} C")
    tlife = t[np.searchsorted(dvth, 0.05)] if dvth[-1] > 0.05 else np.inf
    print(f"NBTI lifetime to 50 mV at Vg={Vg}, T={Tc}C: {tlife/3.15e7:.2f} yr"
          if np.isfinite(tlife) else f"NBTI: >30 yr at Vg={Vg}, T={Tc}C")
ax[1].axhline(50, color="gray", ls=":", lw=0.8)
ax[1].set_xlabel("Stress time (s)")
ax[1].set_ylabel("|delta Vth| (mV)")
ax[1].set_title("NBTI power law (n = 1/6), 50 mV criterion")
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "reliability_em_nbti.png"), dpi=150)

# %% [markdown]
# ## Hot carrier injection lifetime
# The lucky electron model gives tau = C (Isub / W)^(-m), and because Isub
# depends exponentially on Vds, lifetime plotted against 1/Vds comes out as a
# straight line on a semilog scale. That's exactly how stress data get
# extrapolated to use bias in practice.

# %%
m_hci = 3.0
Vds = np.linspace(0.9, 2.0, 50)
# Empirical substrate current: Isub ~ Id exp(-phi_i / (lambda Em)), Em ~ Vds
Isub_per_W = 1e-3 * np.exp(-6.0 / Vds)  # A/m, illustrative
C_hci = 5e-9  # calibrated so use-condition lifetime is about ten years
tau = C_hci * Isub_per_W ** -m_hci

fig, ax = plt.subplots(figsize=(6.2, 4.4))
ax.semilogy(1 / Vds, tau / (365 * 24 * 3600), "o-")
ax.set_xlabel("1 / Vds (1/V)")
ax.set_ylabel("HCI lifetime (years)")
ax.set_title("Hot-carrier lifetime extrapolation (m = 3)")
ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "reliability_hci.png"), dpi=150)
i_use = np.argmin(np.abs(Vds - 1.0))
print(f"HCI lifetime at Vds = 1.0 V: {tau[i_use]/3.15e7:.1f} years")
