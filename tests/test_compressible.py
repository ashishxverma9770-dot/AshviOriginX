import pytest

from engineering.compressible import (
    calculate_isentropic_flow,
    classify_flow_regime,
)


def test_stagnation_conditions():
    res = calculate_isentropic_flow(0.0, gamma=1.4)
    assert res["regime"] == "Stagnation (M = 0)"
    assert res["t_over_t0"] == pytest.approx(1.0, abs=1e-6)
    assert res["p_over_p0"] == pytest.approx(1.0, abs=1e-6)
    assert res["rho_over_rho0"] == pytest.approx(1.0, abs=1e-6)
    assert res["a_over_a0"] == pytest.approx(1.0, abs=1e-6)
    assert res["q_over_p"] == pytest.approx(0.0, abs=1e-6)
    assert res["area_ratio_A_over_Astar"] is None
    assert res["mach_angle_deg"] is None
    assert res["prandtl_meyer_deg"] is None


def test_sonic_conditions_air():
    res = calculate_isentropic_flow(1.0, gamma=1.4)
    assert res["regime"] == "Sonic (M = 1)"
    assert res["t_over_t0"] == pytest.approx(0.833333, abs=1e-5)
    assert res["p_over_p0"] == pytest.approx(0.528282, rel=1e-4)
    assert res["rho_over_rho0"] == pytest.approx(0.633938, rel=1e-4)
    assert res["area_ratio_A_over_Astar"] == pytest.approx(1.0, abs=1e-6)
    assert res["mach_angle_deg"] == pytest.approx(90.0, abs=1e-4)
    assert res["prandtl_meyer_deg"] == pytest.approx(0.0, abs=1e-4)


def test_subsonic_mach_0_5():
    res = calculate_isentropic_flow(0.5, gamma=1.4)
    assert res["regime"] == "Subsonic"
    assert res["t_over_t0"] == pytest.approx(0.952381, abs=1e-5)
    assert res["p_over_p0"] == pytest.approx(0.843019, rel=1e-4)
    assert res["rho_over_rho0"] == pytest.approx(0.885170, rel=1e-4)
    assert res["area_ratio_A_over_Astar"] == pytest.approx(1.339844, rel=1e-5)
    assert res["mach_angle_deg"] is None
    assert res["prandtl_meyer_deg"] is None


def test_supersonic_mach_2_0():
    res = calculate_isentropic_flow(2.0, gamma=1.4)
    assert res["regime"] == "Supersonic"
    assert res["t0_over_t"] == pytest.approx(1.8, abs=1e-6)
    assert res["t_over_t0"] == pytest.approx(0.555556, abs=1e-5)
    assert res["p_over_p0"] == pytest.approx(0.127805, rel=1e-4)
    assert res["rho_over_rho0"] == pytest.approx(0.230048, rel=1e-4)
    assert res["area_ratio_A_over_Astar"] == pytest.approx(1.6875, abs=1e-6)
    assert res["mach_angle_deg"] == pytest.approx(30.0, abs=1e-4)
    assert res["prandtl_meyer_deg"] == pytest.approx(26.3798, abs=0.01)


@pytest.mark.parametrize(
    "mach,expected",
    [
        (0.0, "Stagnation (M = 0)"),
        (0.5, "Subsonic"),
        (0.9, "Transonic"),
        (1.0, "Sonic (M = 1)"),
        (2.5, "Supersonic"),
        (5.0, "Hypersonic"),
    ],
)
def test_flow_regime_classification(mach, expected):
    assert classify_flow_regime(mach) == expected


def test_non_air_gamma_consistency():
    res = calculate_isentropic_flow(1.0, gamma=1.67)
    assert res["t0_over_t"] == pytest.approx(1.335, abs=1e-6)
    assert res["area_ratio_A_over_Astar"] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("mach", [0.3, 1.0, 2.0, 5.0])
def test_inverse_ratio_identities(mach):
    res = calculate_isentropic_flow(mach, gamma=1.4)
    assert res["p_over_p0"] * res["p0_over_p"] == pytest.approx(1.0, rel=1e-9)
    assert res["rho_over_rho0"] * res["rho0_over_rho"] == pytest.approx(1.0, rel=1e-9)
    assert res["rho_over_rho0"] == pytest.approx(
        res["p_over_p0"] / res["t_over_t0"], rel=1e-5
    )


@pytest.mark.parametrize("bad_mach", [-0.1, 50.1, float("nan"), float("inf")])
def test_invalid_mach_raises(bad_mach):
    with pytest.raises(ValueError):
        calculate_isentropic_flow(bad_mach)


@pytest.mark.parametrize("bad_gamma", [1.0, 2.1, float("nan")])
def test_invalid_gamma_raises(bad_gamma):
    with pytest.raises(ValueError):
        calculate_isentropic_flow(2.0, gamma=bad_gamma)