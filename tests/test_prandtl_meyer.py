import math
import pytest

from engineering.compressible import calculate_isentropic_flow
from engineering.prandtl_meyer import (
    calculate_prandtl_meyer,
    mach_from_prandtl_meyer_rad,
    max_prandtl_meyer_rad,
    prandtl_meyer_rad,
)


def test_zero_deflection_mach_wave_limit():
    res = calculate_prandtl_meyer(2.0, theta_deg=0.0, gamma=1.4)
    assert res["within_limit"] is True
    assert res["regime"] == "Zero-Deflection Limit (Mach Wave)"
    assert res["message"] is None
    assert res["mu1_deg"] == pytest.approx(30.0, abs=1e-4)
    assert res["mu2_deg"] == pytest.approx(30.0, abs=1e-4)
    assert res["leading_wave_deg"] == pytest.approx(30.0, abs=1e-4)
    assert res["trailing_wave_deg"] == pytest.approx(30.0, abs=1e-4)
    assert res["fan_spread_deg"] == pytest.approx(0.0, abs=1e-4)
    assert res["nu1_deg"] == pytest.approx(26.3798, abs=1e-3)
    assert res["nu2_deg"] == pytest.approx(26.3798, abs=1e-3)
    assert res["mach2"] == pytest.approx(2.0, abs=1e-6)
    assert res["t2_over_t1"] == pytest.approx(1.0, abs=1e-6)
    assert res["p2_over_p1"] == pytest.approx(1.0, abs=1e-6)
    assert res["rho2_over_rho1"] == pytest.approx(1.0, abs=1e-6)
    assert res["a2_over_a1"] == pytest.approx(1.0, abs=1e-6)
    assert res["v2_over_v1"] == pytest.approx(1.0, abs=1e-6)
    assert res["q2_over_q1"] == pytest.approx(1.0, abs=1e-6)
    assert res["t02_over_t01"] == pytest.approx(1.0, abs=1e-9)
    assert res["p02_over_p01"] == pytest.approx(1.0, abs=1e-9)
    assert res["entropy_rise_ds_over_r"] == pytest.approx(0.0, abs=1e-9)


def test_sonic_upstream_expansion_mach_1():
    res = calculate_prandtl_meyer(1.0, theta_deg=10.0, gamma=1.4)
    assert res["within_limit"] is True
    assert res["mu1_deg"] == pytest.approx(90.0, abs=1e-4)
    assert res["nu1_deg"] == pytest.approx(0.0, abs=1e-4)
    assert res["nu2_deg"] == pytest.approx(10.0, abs=1e-4)
    assert res["nu_max_deg"] == pytest.approx(130.4541, abs=1e-3)
    assert res["theta_max_deg"] == pytest.approx(130.4541, abs=1e-3)
    assert 1.4 < res["mach2"] < 1.5
    assert math.degrees(prandtl_meyer_rad(res["mach2"], 1.4)) == pytest.approx(
        10.0, abs=1e-3
    )
    assert res["leading_wave_deg"] == pytest.approx(90.0, abs=1e-4)
    assert res["trailing_wave_deg"] == pytest.approx(res["mu2_deg"] - 10.0, abs=1e-3)
    assert res["fan_spread_deg"] == pytest.approx(
        10.0 + 90.0 - res["mu2_deg"], abs=1e-3
    )
    assert res["p2_over_p1"] < 1.0
    assert res["t2_over_t1"] < 1.0
    assert res["rho2_over_rho1"] < 1.0
    assert res["v2_over_v1"] > 1.0


def test_prandtl_meyer_mach_2_theta_10():
    res = calculate_prandtl_meyer(2.0, theta_deg=10.0, gamma=1.4)
    assert res["within_limit"] is True
    assert res["regime"] == "Supersonic Expansion Fan"
    assert res["message"] is None
    assert res["mu1_deg"] == pytest.approx(30.0, abs=1e-4)
    assert res["nu1_deg"] == pytest.approx(26.3798, abs=1e-3)
    assert res["nu2_deg"] == pytest.approx(36.3798, abs=1e-3)
    assert res["nu_max_deg"] == pytest.approx(130.4541, abs=1e-3)
    assert res["theta_max_deg"] == pytest.approx(104.0743, abs=1e-3)
    assert res["mach2"] == pytest.approx(2.385, abs=0.005)
    assert res["t2_over_t1"] == pytest.approx(0.8421, abs=0.005)
    assert res["p2_over_p1"] == pytest.approx(0.5480, abs=0.005)
    assert res["rho2_over_rho1"] == pytest.approx(0.6507, abs=0.005)

    expected_mu2 = math.degrees(math.asin(1.0 / res["mach2"]))
    assert res["mu2_deg"] == pytest.approx(expected_mu2, abs=1e-3)
    assert res["leading_wave_deg"] == pytest.approx(30.0, abs=1e-4)
    assert res["trailing_wave_deg"] == pytest.approx(expected_mu2 - 10.0, abs=1e-3)
    assert res["fan_spread_deg"] == pytest.approx(
        10.0 + 30.0 - expected_mu2, abs=1e-3
    )


def test_hypersonic_regime_classification():
    res = calculate_prandtl_meyer(5.0, theta_deg=25.0, gamma=1.4)
    assert res["within_limit"] is True
    assert res["regime"] == "Hypersonic Expansion Fan"
    assert res["mach2"] > 5.0


def test_gamma_five_thirds_exact_identities():
    gamma = 5.0 / 3.0
    assert math.degrees(max_prandtl_meyer_rad(gamma)) == pytest.approx(90.0, abs=1e-9)
    # At gamma = 5/3 (k = 2) and M = sqrt(5): nu = 2*atan(1) - atan(2) = atan(1/2)
    nu_exact = math.atan(0.5)
    assert prandtl_meyer_rad(math.sqrt(5.0), gamma) == pytest.approx(
        nu_exact, abs=1e-12
    )
    assert mach_from_prandtl_meyer_rad(nu_exact, gamma) == pytest.approx(
        math.sqrt(5.0), rel=1e-10
    )
    assert mach_from_prandtl_meyer_rad(0.0, gamma) == 1.0


def test_max_turning_limit_vacuum_detection():
    res = calculate_prandtl_meyer(2.0, theta_deg=110.0, gamma=1.4)
    assert res["within_limit"] is False
    assert res["regime"] == "Exceeds Maximum Turning Limit (Vacuum Limit)"
    assert "vacuum" in res["message"].lower()
    assert res["leading_wave_deg"] == pytest.approx(30.0, abs=1e-4)
    for key in (
        "nu2_deg",
        "mach2",
        "mu2_deg",
        "trailing_wave_deg",
        "fan_spread_deg",
        "t2_over_t1",
        "p2_over_p1",
        "rho2_over_rho1",
        "a2_over_a1",
        "v2_over_v1",
        "q2_over_q1",
    ):
        assert res[key] is None
    assert res["t02_over_t01"] == 1.0
    assert res["p02_over_p01"] == 1.0
    assert res["entropy_rise_ds_over_r"] == 0.0


def test_exact_vacuum_boundary_triggers_limit():
    theta_max_deg = math.degrees(
        max_prandtl_meyer_rad(1.4) - prandtl_meyer_rad(2.0, 1.4)
    )
    res = calculate_prandtl_meyer(2.0, theta_deg=theta_max_deg, gamma=1.4)
    assert res["within_limit"] is False
    assert res["mach2"] is None


@pytest.mark.parametrize(
    "mach1,theta_deg,gamma",
    [
        (1.0, 10.0, 1.4),
        (2.0, 10.0, 1.4),
        (3.0, 15.0, 1.4),
        (2.5, 12.0, 1.67),
    ],
)
def test_prandtl_meyer_roundtrip_and_isentropic_consistency(mach1, theta_deg, gamma):
    res = calculate_prandtl_meyer(mach1, theta_deg=theta_deg, gamma=gamma)
    assert res["within_limit"] is True

    recovered_theta_deg = math.degrees(
        prandtl_meyer_rad(res["mach2"], gamma) - prandtl_meyer_rad(mach1, gamma)
    )
    assert recovered_theta_deg == pytest.approx(theta_deg, abs=1e-3)

    half_gm1 = 0.5 * (gamma - 1.0)
    expected_t = (1.0 + half_gm1 * mach1 * mach1) / (
        1.0 + half_gm1 * res["mach2"] * res["mach2"]
    )
    expected_p = expected_t ** (gamma / (gamma - 1.0))
    expected_rho = expected_t ** (1.0 / (gamma - 1.0))

    assert res["t2_over_t1"] == pytest.approx(expected_t, rel=1e-4)
    assert res["p2_over_p1"] == pytest.approx(expected_p, rel=1e-4)
    assert res["rho2_over_rho1"] == pytest.approx(expected_rho, rel=1e-4)
    assert res["a2_over_a1"] == pytest.approx(math.sqrt(expected_t), rel=1e-4)
    assert res["v2_over_v1"] == pytest.approx(
        (res["mach2"] / mach1) * math.sqrt(expected_t), rel=1e-4
    )
    assert res["q2_over_q1"] == pytest.approx(
        expected_p * (res["mach2"] / mach1) ** 2, rel=1e-4
    )

    iso1 = calculate_isentropic_flow(mach1, gamma=gamma)
    iso2 = calculate_isentropic_flow(res["mach2"], gamma=gamma)
    assert res["nu1_deg"] == pytest.approx(iso1["prandtl_meyer_deg"], abs=1e-3)
    assert res["nu2_deg"] == pytest.approx(iso2["prandtl_meyer_deg"], abs=1e-3)
    assert res["p2_over_p1"] == pytest.approx(
        iso2["p_over_p0"] / iso1["p_over_p0"], rel=1e-3
    )


def test_expansion_decreases_pressure_temp_density_increases_mach():
    thetas = [0.0, 5.0, 15.0, 30.0, 50.0]
    results = [calculate_prandtl_meyer(2.0, t, gamma=1.4) for t in thetas]

    assert all(r1["mach2"] < r2["mach2"] for r1, r2 in zip(results, results[1:]))
    assert all(
        r1["v2_over_v1"] < r2["v2_over_v1"] for r1, r2 in zip(results, results[1:])
    )
    assert all(
        r1["fan_spread_deg"] < r2["fan_spread_deg"]
        for r1, r2 in zip(results, results[1:])
    )
    assert all(
        r1["p2_over_p1"] > r2["p2_over_p1"] for r1, r2 in zip(results, results[1:])
    )
    assert all(
        r1["t2_over_t1"] > r2["t2_over_t1"] for r1, r2 in zip(results, results[1:])
    )
    assert all(
        r1["rho2_over_rho1"] > r2["rho2_over_rho1"]
        for r1, r2 in zip(results, results[1:])
    )
    assert all(r1["mu2_deg"] > r2["mu2_deg"] for r1, r2 in zip(results, results[1:]))


@pytest.mark.parametrize("bad_mach1", [0.0, 0.99, -2.0, 50.1, float("nan"), float("inf")])
def test_invalid_mach1_raises(bad_mach1):
    with pytest.raises(ValueError):
        calculate_prandtl_meyer(bad_mach1, theta_deg=10.0)


@pytest.mark.parametrize("bad_theta", [-0.1, 360.0, 400.0, float("nan"), float("inf")])
def test_invalid_theta_raises(bad_theta):
    with pytest.raises(ValueError):
        calculate_prandtl_meyer(2.0, theta_deg=bad_theta)


@pytest.mark.parametrize("bad_gamma", [1.0, 2.1, float("nan")])
def test_invalid_gamma_raises(bad_gamma):
    with pytest.raises(ValueError):
        calculate_prandtl_meyer(2.0, theta_deg=10.0, gamma=bad_gamma)


@pytest.mark.parametrize(
    "bad_nu",
    [-0.01, max_prandtl_meyer_rad(1.4), float("nan"), float("inf")],
)
def test_inverse_nu_invalid_inputs_raise(bad_nu):
    with pytest.raises(ValueError):
        mach_from_prandtl_meyer_rad(bad_nu, gamma=1.4)