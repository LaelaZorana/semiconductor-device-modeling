# Scaling and reliability writeup

This is the companion to the three runnable notebooks in `notebooks/`. Each one
executes as a plain Python script and drops its figures into `results/`, so you
don't need Jupyter to reproduce anything here.

## Dennard scaling and where it broke

People tend to use Moore's law and Dennard scaling interchangeably, but they
answer different questions. Moore's law is about transistor count. Dennard's
1974 result is about what happens to the physics when you shrink, and it's the
reason shrinking was ever worth doing.

Scale every dimension and voltage by $1/\kappa$ and raise doping by $\kappa$,
and you get

$$\text{delay} \propto \frac{1}{\kappa}, \qquad
P_{\text{device}} \propto \frac{1}{\kappa^2}, \qquad
\frac{P}{A} = \text{const.}$$

That constant power density is the miracle, because it meant faster chips at
the same cooling budget. It held for about three decades. Then Vdd stopped
scaling near 1 V because Vth can't keep dropping with it. Subthreshold leakage
grows as $\exp(-V_{th}/nV_T)$ and the swing $S = nV_T\ln 10$ is thermodynamic,
about 60 mV per decade at room temperature no matter how clever the process
is. So Vth hit a floor, Vdd followed, and power density started climbing. The
notebook `scaling_trends.py` plots the historical Vdd trajectory against the
ideal Dennard line and shows the resulting power density gap, which is why
clock frequencies flattened around 2005 and the industry went multicore.

## Short channel effects

A long channel MOSFET has a Vth set purely by vertical electrostatics. Once L
becomes comparable to the junction and depletion dimensions, the drain starts
to compete with the gate for control of the barrier, and two measurable things
happen.

Charge sharing lowers Vth as L shrinks. The source and drain junctions support
part of the depletion charge that the gate would otherwise have to image, and
Yau's geometric model captures it:

$$\Delta V_{th} = -\frac{q N_a W_m}{C_{ox}}\,\frac{x_j}{L}
\left(\sqrt{1 + \frac{2W_m}{x_j}} - 1\right)$$

DIBL is the drain reaching back and pulling the source barrier down, which
shows up as a Vth that depends on Vds:

$$\Delta V_{th} = -\sigma\,V_{ds}, \qquad
\sigma \propto e^{-L/\ell_c}, \qquad
\ell_c \sim \sqrt{\tfrac{\varepsilon_{si}}{\varepsilon_{ox}}\,t_{ox} W_m}$$

The exponential in $\ell_c$ is the important part. DIBL is negligible until L
crosses a few scale lengths, and then it explodes. `short_channel_effects.py`
plots both the roll-off curve and the subthreshold transfer curves at low and
high Vds, where you can watch a 60 nm device slide left while the 1 um device
stays put.

## Reliability lifetime models

Reliability looks like a back end qualification topic, but the lifetime models
below set the current density and voltage limits that circuits are designed
against from the start. All three are in `reliability_models.py` with
calibrated numbers.

### Electromigration and Black's equation

Momentum transfer from electrons slowly moves metal atoms, which opens voids
at flux divergence points. Black's 1969 empirical law still anchors every
design rule:

$$\text{MTTF} = A\,J^{-n}\,\exp\!\left(\frac{E_a}{kT}\right)$$

with $n \approx 2$ and $E_a$ about 0.9 eV for Cu. The notebook calibrates A so
that 1 MA/cm2 at 105 C gives a ten year median life, then shows the strong
thermal acceleration: moving stress from 105 C to 150 C buys about a 19x
acceleration factor, which is what makes accelerated testing feasible at all.

### NBTI

Negative bias on a PMOS gate at temperature breaks Si-H bonds at the
interface, and the released hydrogen diffuses into the oxide. The reaction
diffusion picture predicts a power law:

$$\Delta V_{th}(t) = A\,e^{-E_a/kT}\,E_{ox}^{\gamma}\,t^{n}, \qquad n \approx \tfrac{1}{6}$$

The tiny exponent is why NBTI is sneaky. Degradation looks flat on a linear
scale but never stops, so the lifetime criterion is a fixed shift, 50 mV here.
The notebook shows how raising Vg from 1.0 V to 1.2 V cuts the projected life
from about 23 years to under 2, which is why burn in voltages are chosen so
carefully.

### Hot carrier injection

Carriers that gain more than the impact ionization threshold near the drain
create electron hole pairs, and some carriers go into the oxide instead. The
substrate current is the standard monitor because it measures the same hot
population, so lifetime follows

$$\tau = C\left(\frac{I_{sub}}{W}\right)^{-m}, \qquad m \approx 3$$

Since $I_{sub}$ rises exponentially with Vds, plotting log lifetime against
1/Vds gives a straight line, and that's the extrapolation used to project
stress measurements down to use conditions. The notebook reproduces the plot
and arrives at about 12 years for a 1.0 V use bias with the chosen calibration.
