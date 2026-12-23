import math
import pytest

from engineering.compressible import calculate_isentropic_flow
from engineering.normal_shock import (
    calculate_normal_shock,
    classify_shock_regime,
)


def test_acoustic_limit_mach_1():
    res = calculate_normal_shock(1.0, gamma=1.4)
    assert res["regime"] == "Acoustic Limit (M1 = 1)"
    assert res["mach2"] == pytest.approx(1.0, abs=1e-6)
    assert res["p2_over_p1"] == pytest.approx(1.0, abs=1e-6)
    assert res["rho2_over_rho1"] == pytest.approx(1.0, abs=1e-6)
    assert res["u1_over_u2"] == pytest.approx(1.0, abs=1e-6)
    assert res["t2_over_t1"] == pytest.approx(1.0, abs=1e-6)
    assert res["a2_over_a1"] == pytest.approx(1.0, abs=1e-6)
    assert res["p02_over_p01"] == pytest.approx(1.0, abs=1e-6)
    assert res["t02_over_t01"] == pytest.approx(1.0, abs=1e-6)
    assert res["entropy_rise_ds_over_r"] == pytest.approx(0.0, abs=1e-6)
    assert res["shock_strength"] == pytest.approx(0.0, abs=1e-6)


def test_supersonic_normal_shock_mach_2():
    res = calculate_normal_shock(2.0, gamma=1.4)
    assert res["regime"] == "Supersonic Normal Shock"
    assert res["mach2"] == pytest.approx(0.577350, abs=1e-5)
    assert res["p2_over_p1"] == pytest.approx(4.5, rel=1e-6)
    assert res["rho2_over_rho1"] == pytest.approx(2.666667, rel=1e-5)
    assert res["u1_over_u2"] == pytest.approx(2.666667, rel=1e-5)
    assert res["t2_over_t1"] == pytest.approx(1.6875, rel=1e-6)
    assert res["a2_over_a1"] == pytest.approx(1.299038, rel=1e-5)
    assert res["p02_over_p01"] == pytest.approx(0.720874, rel=1e-5)
    assert res["p02_over_p1"] == pytest.approx(5.640441, rel=1e-5)
    assert res["t02_over_t01"] == pytest.approx(1.0, abs=1e-9)
    assert res["entropy_rise_ds_over_r"] == pytest.approx(0.327291, abs=1e-4)
    assert res["shock_strength"] == pytest.approx(3.5, rel=1e-6)


def test_hypersonic_asymptotic_limits():
    res = calculate_normal_shock(50.0, gamma=1.4)
    assert res["regime"] == "Hypersonic Normal Shock"
    assert res["rho2_over_rho1"] == pytest.approx(5.988024, rel=1e-5)
    assert res["rho2_over_rho1"] < 6.0
    assert res["mach2"] > math.sqrt((1.4 - 1.0) / (2.0 * 1.4))
    assert 0.0 < res["p02_over_p01"] < 1e-4


def test_monatomic_gamma_1_67():
    res = calculate_normal_shock(2.0, gamma=1.67)
    assert res["rho2_over_rho1"] == pytest.approx(2.282051, rel=1e-5)
    assert res["p2_over_p1"] == pytest.approx(4.752809, rel=1e-5)
    assert res["t02_over_t01"] == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("mach1", [1.2, 2.0, 3.5, 8.0])
def test_rayleigh_pitot_and_thermodynamic_identities(mach1):
    ns = calculate_normal_shock(mach1, gamma=1.4)
    iso = calculate_isentropic_flow(mach1, gamma=1.4)
    assert ns["mach2"] < 1.0
    assert ns["p02_over_p01"] < 1.0
    assert ns["entropy_rise_ds_over_r"] > 0.0
    assert ns["p02_over_p1"] == pytest.approx(
        ns["p02_over_p01"] * iso["p0_over_p"], rel=1e-6
    )
    assert ns["t2_over_t1"] == pytest.approx(
        ns["p2_over_p1"] / ns["rho2_over_rho1"], rel=1e-5
    )
    assert ns["a2_over_a1"] == pytest.approx(math.sqrt(ns["t2_over_t1"]), rel=1e-5)


def test_entropy_increases_with_mach1():
    mach_list = [1.0, 1.3, 2.0, 3.5, 6.0]
    entropies = [calculate_normal_shock(m)["entropy_rise_ds_over_r"] for m in mach_list]
    assert all(s1 < s2 for s1, s2 in zip(entropies, entropies[1:]))


@pytest.mark.parametrize(
    "mach1,expected",
    [
        (1.0, "Acoustic Limit (M1 = 1)"),
        (1.1, "Transonic Normal Shock"),
        (2.0, "Supersonic Normal Shock"),
        (5.0, "Hypersonic Normal Shock"),
    ],
)
def test_shock_regime_classification(mach1, expected):
    assert classify_shock_regime(mach1) == expected


@pytest.mark.parametrize("bad_mach1", [0.0, 0.99, -1.5, 50.1, float("nan"), float("inf")])
def test_invalid_mach1_raises(bad_mach1):
    with pytest.raises(ValueError):
        calculate_normal_shock(bad_mach1)


@pytest.mark.parametrize("bad_gamma", [1.0, 2.1, float("nan")])
def test_invalid_gamma_raises(bad_gamma):
    with pytest.raises(ValueError):
        calculate_normal_shock(2.0, gamma=bad_gamma)