# %% [markdown]
# # Dennard scaling trends
# Runnable as a plain script or in Jupyter through jupytext style cells, and
# the longer writeup lives in docs/scaling_and_reliability.md.
#
# People often assume Moore's law and Dennard scaling are the same thing, but
# they're not. Dennard's rule says you shrink every dimension and voltage by a
# factor kappa while raising doping by kappa, so delay drops as 1/kappa, power
# per device drops as 1/kappa^2, and power density holds constant. That last
# part broke around the 90 nm node when Vdd stopped scaling. The result was
# the power wall.

# %%
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
os.makedirs(RESULTS, exist_ok=True)

# Representative CMOS nodes: (node nm, Vdd V, approx year)
nodes = np.array([
    [1000, 5.0, 1985], [800, 5.0, 1989], [500, 3.3, 1993], [350, 3.3, 1995],
    [250, 2.5, 1997], [180, 1.8, 1999], [130, 1.3, 2001], [90, 1.2, 2004],
    [65, 1.1, 2006], [45, 1.0, 2008], [32, 0.95, 2010], [22, 0.9, 2012],
    [14, 0.8, 2014], [10, 0.75, 2017], [7, 0.7, 2019], [5, 0.7, 2021],
    [3, 0.7, 2023],
])
L, Vdd, year = nodes[:, 0], nodes[:, 1], nodes[:, 2]

# %% [markdown]
# Here I project ideal Dennard scaling from the 1000 nm node, where Vdd stays
# proportional to L and power density stays flat, and compare it with what
# actually happened. Below roughly 1 V the industry stopped scaling Vdd
# because Vth can't follow it down. Subthreshold leakage is pinned by the
# 60 mV per decade swing, which doesn't scale, so power density climbed
# instead.

# %%
Vdd_dennard = 5.0 * L / 1000.0
# Relative dynamic power density ~ C V^2 f / A ~ (1/k)(V^2)(k)(k^2) = k^2 V^2 with C/A~k...
# Use P_density ~ V^2 * f / (L^2 scaling of area per device) with f ~ 1/L:
Pd_hist = (Vdd ** 2) / (Vdd[0] ** 2) * (L[0] / L)
Pd_dennard = np.ones_like(L)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].loglog(L, Vdd, "o-", label="historical Vdd")
ax[0].loglog(L, Vdd_dennard, "--", label="ideal Dennard (Vdd ~ L)")
ax[0].set_xlabel("Node (nm)")
ax[0].set_ylabel("Vdd (V)")
ax[0].invert_xaxis()
ax[0].legend(fontsize=8)
ax[0].grid(alpha=0.3, which="both")
ax[1].loglog(L, Pd_hist, "o-", label="power density (normalized)")
ax[1].loglog(L, Pd_dennard, "--", label="Dennard limit (constant)")
ax[1].set_xlabel("Node (nm)")
ax[1].invert_xaxis()
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3, which="both")
fig.suptitle("End of Dennard scaling: the power wall")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "dennard_scaling.png"), dpi=150)
print("Power density at 3 nm relative to 1 um node: "
      f"{Pd_hist[-1]:.0f}x (Dennard ideal: 1x)")
