import numpy as np
import pytest

from devmod import pn_junction as pn
from devmod.constants import NI_SI, VT, EPS_SI, Q


def test_built_in_potential_value():
    """Vbi = VT ln(Na Nd / ni^2); symmetric 1e17 junction ~ 0.83 V at 300 K."""
    Vbi = pn.built_in_potential(1e23, 1e23)
    assert Vbi == pytest.approx(VT * np.log(1e46 / NI_SI**2), rel=1e-12)
    assert 0.80 < Vbi < 0.90


def test_depletion_width_analytic():
    Na, Nd = 1e23, 1e23
    W, xn, xp = pn.depletion_width(Na, Nd)
    Vbi = pn.built_in_potential(Na, Nd)
    assert W == pytest.approx(
        np.sqrt(2 * EPS_SI * Vbi / Q * (1 / Na + 1 / Nd)), rel=1e-12)
    assert xn + xp == pytest.approx(W, rel=1e-12)
    assert xn == pytest.approx(xp)  # symmetric junction


def test_bernoulli_limits():
    assert pn.bernoulli(np.array([0.0]))[0] == pytest.approx(1.0)
    assert pn.bernoulli(np.array([1e-14]))[0] == pytest.approx(1.0, abs=1e-10)
    x = np.array([0.1, 1.0, 10.0])
    np.testing.assert_allclose(pn.bernoulli(x), x / np.expm1(x), rtol=1e-12)
    # Identity B(-x) = B(x) + x
    np.testing.assert_allclose(pn.bernoulli(-x), pn.bernoulli(x) + x,
                               rtol=1e-12)


@pytest.fixture(scope="module")
def dev():
    d = pn.PNJunction1D(Na=1e23, Nd=1e23, length=4e-6, N=601, tau=1e-7)
    d.solve_equilibrium()
    return d


def test_solver_built_in_potential(dev):
    """Total potential drop at equilibrium equals the analytic Vbi."""
    Vbi_num = (dev.psi[-1] - dev.psi[0]) * dev.Vt
    Vbi_an = pn.built_in_potential(dev.Na, dev.Nd)
    assert Vbi_num == pytest.approx(Vbi_an, rel=1e-3)


def test_solver_depletion_width(dev):
    """Numeric space-charge width matches the depletion approximation
    within the accuracy expected of the abrupt-depletion model (~15%)."""
    W_num = dev.depletion_width_numeric()
    W_an, _, _ = pn.depletion_width(dev.Na, dev.Nd)
    assert W_num == pytest.approx(W_an, rel=0.15)


def test_solver_neutral_regions(dev):
    """Far from the junction, majority density equals doping and pn = ni^2."""
    x, n, p = dev.carrier_densities()
    assert n[-1] == pytest.approx(dev.Nd, rel=1e-3)
    assert p[0] == pytest.approx(dev.Na, rel=1e-3)
    np.testing.assert_allclose(n * p, NI_SI**2, rtol=1e-6)


def test_solver_forward_iv_ideality():
    """Forward I-V slope should show ideality factor between 1 and 2
    (diffusion plus SRH recombination current)."""
    d = pn.PNJunction1D(Na=1e23, Nd=1e23, length=4e-6, N=401, tau=1e-7)
    d.solve_equilibrium()
    Va = np.arange(0.05, 0.451, 0.05)
    J = np.array([d.solve_bias(v) for v in Va])
    assert np.all(J > 0)
    assert np.all(np.diff(J) > 0)
    # Ideality from the upper part of the sweep (diffusion dominated)
    slope = np.polyfit(Va[-4:], np.log(J[-4:]), 1)[0]
    n_ideal = 1.0 / (slope * VT)
    assert 0.9 < n_ideal < 2.1


def test_solver_forward_current_magnitude():
    """Drift-diffusion current at 0.45 V within an order of magnitude of the
    long-base Shockley diode (short-base geometry raises it somewhat)."""
    d = pn.PNJunction1D(Na=1e23, Nd=1e23, length=4e-6, N=401, tau=1e-7)
    d.solve_equilibrium()
    for v in (0.15, 0.3, 0.45):
        J = d.solve_bias(v)
    J_ideal = pn.ideal_diode_current(0.45, 1e23, 1e23, tau_n=1e-7, tau_p=1e-7)
    assert 0.1 < J / J_ideal < 50


def test_band_diagram_flat_fermi_at_equilibrium(dev):
    """At equilibrium the Fermi level must be flat across the device."""
    _, _, _, Efn, Efp = dev.band_diagram()
    assert np.ptp(Efn) < 1e-6
    assert np.ptp(Efp) < 1e-6
