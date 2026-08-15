import numpy as np
import pytest

from devmod import mosfet
from devmod.constants import VT
from devmod.mosfet import MosfetParams


@pytest.fixture
def p():
    return MosfetParams(W=10e-6, L=1e-6, Vth=0.4, lam=0.0, theta=0.0)


def test_square_law_saturation_value(p):
    """Id_sat = k/2 (Vgs - Vth)^2 exactly, lambda = 0."""
    Vgs, Vds = 1.0, 1.5
    expected = 0.5 * p.k * (Vgs - p.Vth) ** 2
    assert mosfet.id_square_law(p, Vgs, Vds) == pytest.approx(expected)


def test_square_law_off_below_threshold(p):
    assert mosfet.id_square_law(p, 0.3, 1.0) == 0.0


def test_square_law_triode_linear_limit(p):
    """For small Vds, Id ~ k (Vgs - Vth) Vds (linear resistor)."""
    Vgs, Vds = 1.0, 1e-4
    Id = mosfet.id_square_law(p, Vgs, Vds)
    assert Id == pytest.approx(p.k * (Vgs - p.Vth) * Vds, rel=1e-3)


def test_square_law_continuous_at_vdsat(p):
    Vgs = 1.0
    Vov = Vgs - p.Vth
    below = mosfet.id_square_law(p, Vgs, Vov - 1e-9)
    above = mosfet.id_square_law(p, Vgs, Vov + 1e-9)
    assert below == pytest.approx(above, rel=1e-6)


def test_velocity_sat_recovers_square_law_for_large_vsat(p):
    """With vsat -> infinity the velocity-saturated model must converge to
    the long-channel square law."""
    p_inf = MosfetParams(W=p.W, L=p.L, Vth=p.Vth, lam=0.0, theta=0.0,
                         vsat=1e12)
    Vgs = np.linspace(0.5, 1.8, 20)
    for Vds in [0.05, 0.5, 1.5]:
        np.testing.assert_allclose(
            mosfet.id_velocity_sat(p_inf, Vgs, Vds),
            mosfet.id_square_law(p, Vgs, Vds), rtol=1e-4)


def test_velocity_sat_reduces_current(p):
    """Velocity saturation must reduce saturation current for short L."""
    p_short = MosfetParams(W=10e-6, L=0.1e-6, Vth=0.4, lam=0.0, vsat=1e5)
    p_short_ideal = MosfetParams(W=10e-6, L=0.1e-6, Vth=0.4, lam=0.0)
    Id_vs = mosfet.id_velocity_sat(p_short, 1.5, 1.5)
    Id_sq = mosfet.id_square_law(p_short_ideal, 1.5, 1.5)
    assert Id_vs < Id_sq


def test_vdsat_below_vov(p):
    """Vdsat with velocity saturation is always below the long-channel Vov."""
    p_short = MosfetParams(W=10e-6, L=0.1e-6, Vth=0.4, vsat=1e5)
    Vgs = 1.5
    assert mosfet.vdsat_velocity_sat(p_short, Vgs) < Vgs - p_short.Vth


def test_subthreshold_slope():
    """Log Id vs Vgs slope must equal 1/(n VT ln10) decades per volt."""
    p = MosfetParams(n=1.3)
    Vgs = np.linspace(0.0, 0.3, 50)
    Id = mosfet.id_subthreshold(p, Vgs, 1.0)
    slope = np.polyfit(Vgs, np.log10(Id), 1)[0]
    assert slope == pytest.approx(1.0 / (p.n * VT * np.log(10)), rel=1e-6)
    assert mosfet.subthreshold_swing(p) == pytest.approx(1.0 / slope, rel=1e-6)


def test_subthreshold_vds_dependence():
    """Subthreshold current saturates for Vds >> VT (barrier controlled)."""
    p = MosfetParams()
    I1 = mosfet.id_subthreshold(p, 0.2, 5 * VT)
    I2 = mosfet.id_subthreshold(p, 0.2, 20 * VT)
    assert I2 / I1 == pytest.approx(1.0, abs=0.01)


def test_vth_extraction_linear_extrapolation():
    p = MosfetParams(W=10e-6, L=1e-6, Vth=0.45, lam=0.0, theta=0.0)
    Vgs = np.linspace(0, 1.5, 601)
    Vds = 0.05
    Id = mosfet.id_total(p, Vgs, Vds)
    vth = mosfet.extract_vth_linear_extrapolation(Vgs, Id, Vds)
    assert vth == pytest.approx(p.Vth, abs=0.03)


def test_vth_extraction_constant_current():
    p = MosfetParams(W=10e-6, L=1e-6, Vth=0.45)
    Vgs = np.linspace(0, 1.5, 601)
    Id = mosfet.id_total(p, Vgs, 1.0)
    vth = mosfet.extract_vth_constant_current(Vgs, Id, p.W, p.L)
    assert vth == pytest.approx(p.Vth, abs=0.06)
