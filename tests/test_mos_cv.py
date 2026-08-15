import numpy as np
import pytest

from devmod import mos_cv
from devmod.constants import EPS_OX, EPS_SI, NI_SI, VT, Q


NA = 5e23
TOX = 4e-9
COX = EPS_OX / TOX


def test_bulk_potential():
    phiF = mos_cv.bulk_potential(NA)
    assert phiF == pytest.approx(VT * np.log(NA / NI_SI), rel=1e-12)
    assert 0.4 < phiF < 0.5


def test_flatband_surface_charge_zero():
    assert mos_cv.surface_charge(0.0, NA) == pytest.approx(0.0)


def test_depletion_charge_matches_depletion_approximation():
    """In depletion (0 < psi_s < 2 phiF), Qs ~ -sqrt(2 eps q Na psi_s)."""
    psi_s = 0.3
    Qs = mos_cv.surface_charge(psi_s, NA)
    Q_dep = -np.sqrt(2 * EPS_SI * Q * NA * psi_s)
    assert Qs == pytest.approx(Q_dep, rel=0.05)


def test_flatband_capacitance_limit():
    """Cs at flat band equals eps_si / LD (extrinsic Debye length)."""
    LD = np.sqrt(EPS_SI * VT / (Q * NA))
    assert mos_cv.semiconductor_capacitance(0.0, NA) == pytest.approx(
        EPS_SI / LD, rel=1e-6)


def test_cv_accumulation_approaches_cox():
    Vg = np.array([-3.0])
    _, C = mos_cv.cv_curve(NA, TOX, Vfb=-0.9, Vg=Vg, mode="lf")
    assert C[0] == pytest.approx(COX, rel=0.05)


def test_cv_lf_inversion_returns_to_cox():
    Vg = np.array([3.0])
    _, C = mos_cv.cv_curve(NA, TOX, Vfb=-0.9, Vg=Vg, mode="lf")
    assert C[0] == pytest.approx(COX, rel=0.05)


def test_cv_hf_min_matches_max_depletion():
    """HF Cmin must equal series combination of Cox and eps/Wm."""
    Vg = np.linspace(-2.5, 2.5, 800)
    _, C = mos_cv.cv_curve(NA, TOX, Vfb=-0.9, Vg=Vg, mode="hf")
    Cdm = EPS_SI / mos_cv.max_depletion_width(NA)
    Cmin_expected = COX * Cdm / (COX + Cdm)
    assert C.min() == pytest.approx(Cmin_expected, rel=0.03)


def test_extract_tox_roundtrip():
    Vg = np.linspace(-3.0, 2.5, 800)
    _, C = mos_cv.cv_curve(NA, TOX, Vfb=-0.9, Vg=Vg, mode="hf")
    tox_x = mos_cv.extract_tox(C[0])
    assert tox_x == pytest.approx(TOX, rel=0.05)


def test_extract_doping_roundtrip():
    Vg = np.linspace(-2.5, 2.5, 800)
    _, C = mos_cv.cv_curve(NA, TOX, Vfb=-0.9, Vg=Vg, mode="hf")
    Na_x = mos_cv.extract_doping_from_cmin(C.min(), COX)
    assert Na_x == pytest.approx(NA, rel=0.10)


def test_threshold_voltage_formula():
    phiF = mos_cv.bulk_potential(NA)
    vth = mos_cv.threshold_voltage_mos(NA, TOX, Vfb=-0.9)
    expected = -0.9 + 2 * phiF + np.sqrt(4 * EPS_SI * Q * NA * phiF) / COX
    assert vth == pytest.approx(expected, rel=1e-12)
