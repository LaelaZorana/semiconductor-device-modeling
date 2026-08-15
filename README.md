# Semiconductor device modeling

Device physics from first principles in pure Python, with numpy, scipy and
matplotlib and nothing else. The repo covers compact MOSFET I-V models with
threshold extraction, a self consistent 1D drift-diffusion solver for a PN
junction, MOS capacitor electrostatics with C-V parameter extraction, and
runnable notebooks on scaling and reliability. Everything is validated against
analytic limits by a pytest suite, so the physics isn't just plotted, it's
checked.

## What's inside

```
src/devmod/          the models (constants, mosfet, pn_junction, mos_cv)
scripts/             figure generators, write PNGs into results/
notebooks/           runnable .py notebooks (scaling, SCE, reliability)
docs/                longer writeups for the notebooks
tests/               30 pytest cases against analytic limits
results/             generated figures
```

## Physics background and key equations

### MOSFET I-V

You'd expect one I-V equation to cover a transistor, but you really need
three regimes. Above threshold and long channel, the gradual channel
approximation gives the square law:

$$I_D = \mu C_{ox}\frac{W}{L}\left[(V_{GS}-V_{th})V_{DS} - \frac{V_{DS}^2}{2}\right]
\quad\text{(triode)}, \qquad
I_D = \frac{\mu C_{ox}}{2}\frac{W}{L}(V_{GS}-V_{th})^2(1+\lambda V_{DS})
\quad\text{(saturation)}$$

Short devices saturate by carrier velocity, not pinch off, so the model adds
a lateral field degradation term and a reduced saturation voltage:

$$I_D = \frac{\mu_{eff} C_{ox}\frac{W}{L}\left[(V_{GS}-V_{th})V_{DS} - \frac{V_{DS}^2}{2}\right]}{1 + V_{DS}/(E_c L)},
\qquad
V_{Dsat} = \frac{(V_{GS}-V_{th})\,E_c L}{V_{GS}-V_{th} + E_c L},
\qquad E_c = \frac{2 v_{sat}}{\mu_{eff}}$$

Below threshold the device is a barrier controlled diffusion current:

$$I_D = I_0\,e^{(V_{GS}-V_{th})/nV_T}\left(1 - e^{-V_{DS}/V_T}\right),
\qquad S = n V_T \ln 10 \approx 60\,n\ \text{mV/dec}$$

Threshold voltage is extracted from generated I-V data two ways, by linear
extrapolation at the maximum transconductance point and by the constant
current criterion at $I_D = 10^{-7}\,W/L$ A, and both come back within a few
tens of millivolts of the model's true Vth.

### PN junction drift-diffusion solver

The solver couples Poisson's equation with electron and hole continuity,

$$\frac{d^2\psi}{dx^2} = -\frac{q}{\varepsilon}\,(p - n + N_D^+ - N_A^-),
\qquad
\frac{dJ_{n,p}}{dx} = \pm qR$$

and discretizes the fluxes with the Scharfetter-Gummel exponential fitting
scheme, which stays stable when the potential drops many $kT/q$ per mesh cell:

$$J_{n,i+1/2} = \frac{qD_n}{h}\left[B(\Delta\psi_i)\,n_{i+1} - B(-\Delta\psi_i)\,n_i\right],
\qquad B(x) = \frac{x}{e^x - 1}$$

The outer loop is a Gummel iteration with Boltzmann quasi Fermi statistics
inside the Poisson solve and SRH recombination in the continuity equations.
It produces equilibrium and forward bias band diagrams, carrier profiles and
a forward I-V curve, and the tests check it against the analytic depletion
results

$$V_{bi} = V_T \ln\frac{N_A N_D}{n_i^2}, \qquad
W = \sqrt{\frac{2\varepsilon V_{bi}}{q}\left(\frac{1}{N_A}+\frac{1}{N_D}\right)}$$

plus a flat equilibrium Fermi level, exact $np = n_i^2$ in neutral regions,
and a forward ideality factor between 1 and 2.

### MOS electrostatics and C-V

Surface charge comes from the exact integral of Poisson's equation with
Boltzmann statistics rather than the depletion approximation:

$$Q_s = -\,\mathrm{sgn}(\psi_s)\,\frac{\sqrt{2}\,\varepsilon_{si} V_T}{L_D}\,F(\psi_s),
\qquad
F = \sqrt{e^{-u}+u-1+\tfrac{n_i^2}{N_A^2}\left(e^{u}-u-1\right)},\quad u = \psi_s/V_T$$

The gate voltage follows from $V_G = V_{FB} + \psi_s - Q_s/C_{ox}$ and the
capacitance from the series combination of $C_{ox}$ with $C_s = |dQ_s/d\psi_s|$.
Both low and high frequency curves are modeled, and the extraction utilities
recover $t_{ox}$ from the accumulation capacitance and $N_A$ from the high
frequency minimum through the maximum depletion width relation
$W_m = \sqrt{4\varepsilon\phi_F/qN_A}$. On generated curves the round trip
comes back within about 4 percent on tox and well inside 10 percent on doping.

### Scaling and reliability

The notebooks cover the end of Dennard scaling, Vth roll-off and DIBL built
from the compact models above, and quantitative lifetime models for
electromigration (Black's equation), NBTI (t^1/6 power law) and hot carrier
injection (lucky electron model). The full writeup with equations is in
[docs/scaling_and_reliability.md](docs/scaling_and_reliability.md).

## Result gallery

| Figure | File |
|---|---|
| MOSFET output characteristics, long channel vs velocity saturated | `results/mosfet_output_characteristics.png` |
| Transfer curves, linear and log, with subthreshold swing | `results/mosfet_transfer_characteristics.png` |
| Vth extraction, max gm tangent and constant current | `results/mosfet_vth_extraction.png` |
| PN junction equilibrium bands and carrier profiles | `results/pn_equilibrium.png` |
| Forward bias band diagram with quasi Fermi splitting | `results/pn_forward_bias_bands.png` |
| Drift-diffusion I-V against the Shockley diode | `results/pn_iv_curve.png` |
| MOS C-V, low and high frequency | `results/mos_cv_curves.png` |
| Dennard scaling and the power wall | `results/dennard_scaling.png` |
| Vth roll-off and DIBL | `results/short_channel_effects.png`, `results/dibl_transfer_curves.png` |
| EM, NBTI and HCI lifetime models | `results/reliability_em_nbti.png`, `results/reliability_hci.png` |

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                          # 30 tests, all against analytic limits

python scripts/plot_mosfet.py   # MOSFET characteristics and Vth extraction
python scripts/plot_pn.py       # drift-diffusion solve, bands, carriers, I-V
python scripts/plot_cv.py       # C-V curves plus tox and Na extraction
python notebooks/scaling_trends.py
python notebooks/short_channel_effects.py
python notebooks/reliability_models.py
```

The PN solver script takes a minute or so because it Gummel iterates a 20
point bias sweep. Everything else finishes in seconds.

## License

MIT, see [LICENSE](LICENSE).
