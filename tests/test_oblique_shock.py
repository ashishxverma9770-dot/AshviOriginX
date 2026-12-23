import math
import pytest

from engineering.normal_shock import calculate_normal_shock
from engineering.oblique_shock import (
    calculate_oblique_shock,
    max_deflection_point,
    theta_from_beta_rad,
)


def test_zero_deflection_limits_mach_2():
    res = calculate_oblique_shock(2.0, theta_deg=0.0, gamma=1.4)
    assert res["attached"] is True
    assert res["is_max_deflection"] is False
    assert res["regime"] == "Zero-Deflection Limits (Mach Wave / Normal Shock)"
    assert res["mach_angle_deg"] == pytest.approx(30.0, abs=1e-4)

    weak = res["weak_solution"]
    assert weak["beta_deg"] == pytest.approx(30.0, abs=1e-4)
    assert weak["mn1"] == pytest.approx(1.0, abs=1e-6)
    assert weak["mach2"] == pytest.approx(2.0, abs=1e-5)
    assert weak["p2_over_p1"] == pytest.approx(1.0, abs=1e-6)
    assert weak["rho2_over_rho1"] == pytest.approx(1.0, abs=1e-6)
    assert weak["p02_over_p01"] == pytest.approx(1.0, abs=1e-6)
    assert weak["v2_over_v1"] == pytest.approx(1.0, abs=1e-6)
    assert weak["entropy_rise_ds_over_r"] == pytest.approx(0.0, abs=1e-6)

    strong = res["strong_solution"]
    ns = calculate_normal_shock(2.0, gamma=1.4)
    assert strong["beta_deg"] == pytest.approx(90.0, abs=1e-4)
    assert strong["mn1"] == pytest.approx(2.0, abs=1e-6)
    assert strong["mach2"] == pytest.approx(ns["mach2"], abs=1e-5)
    assert strong["p2_over_p1"] == pytest.approx(ns["p2_over_p1"], rel=1e-6)
    assert strong["rho2_over_rho1"] == pytest.approx(ns["rho2_over_rho1"], rel=1e-5)
    assert strong["p02_over_p01"] == pytest.approx(ns["p02_over_p01"], rel=1e-5)
    assert strong["v2_over_v1"] == pytest.approx(1.0 / ns["u1_over_u2"], rel=1e-5)


def test_attached_oblique_shock_mach_2_theta_10():
    res = calculate_oblique_shock(2.0, theta_deg=10.0, gamma=1.4)
    assert res["attached"] is True
    assert res["is_max_deflection"] is False
    assert res["regime"] == "Attached Oblique Shock"
    assert res["message"] is None

    weak = res["weak_solution"]
    strong = res["strong_solution"]

    assert weak["beta_deg"] == pytest.approx(39.314, abs=0.05)
    assert strong["beta_deg"] == pytest.approx(83.70, abs=0.05)
    assert weak["mach2"] > 1.0
    assert strong["mach2"] < 1.0

    # Weak shock produces smaller pressure jump and lower stagnation loss than strong shock
    assert weak["p2_over_p1"] < strong["p2_over_p1"]
    assert weak["p02_over_p01"] > strong["p02_over_p01"]
    assert weak["entropy_rise_ds_over_r"] < strong["entropy_rise_ds_over_r"]
    assert weak["t02_over_t01"] == pytest.approx(1.0, abs=1e-9)
    assert strong["t02_over_t01"] == pytest.approx(1.0, abs=1e-9)


def test_sonic_mach_1_zero_and_nonzero_theta():
    attached = calculate_oblique_shock(1.0, theta_deg=0.0, gamma=1.4)
    assert attached["attached"] is True
    assert attached["is_max_deflection"] is True
    assert attached["mach_angle_deg"] == pytest.approx(90.0, abs=1e-4)
    assert attached["theta_max_deg"] == pytest.approx(0.0, abs=1e-4)
    assert attached["weak_solution"]["mach2"] == pytest.approx(1.0, abs=1e-6)
    assert attached["weak_solution"]["p2_over_p1"] == pytest.approx(1.0, abs=1e-6)

    detached = calculate_oblique_shock(1.0, theta_deg=1.0, gamma=1.4)
    assert detached["attached"] is False
    assert detached["weak_solution"] is None
    assert detached["strong_solution"] is None


def test_max_deflection_merges_branches():
    beta_max_rad, theta_max_rad = max_deflection_point(2.0, gamma=1.4)
    theta_max_deg = math.degrees(theta_max_rad)
    assert math.degrees(beta_max_rad) == pytest.approx(64.67, abs=0.05)
    assert theta_max_deg == pytest.approx(22.97, abs=0.02)

    res = calculate_oblique_shock(2.0, theta_deg=theta_max_deg, gamma=1.4)
    assert res["attached"] is True
    assert res["is_max_deflection"] is True
    assert res["regime"] == "Attached Oblique Shock (Maximum Deflection)"
    assert res["weak_solution"]["branch"] == "Max Deflection"
    assert res["weak_solution"] == res["strong_solution"]


def test_detached_bow_shock_detection():
    res = calculate_oblique_shock(2.0, theta_deg=25.0, gamma=1.4)
    assert res["attached"] is False
    assert res["is_max_deflection"] is False
    assert res["regime"] == "Detached Bow Shock (theta > theta_max)"
    assert "detached bow shock" in res["message"].lower()
    assert res["weak_solution"] is None
    assert res["strong_solution"] is None


@pytest.mark.parametrize(
    "mach1,theta_deg,gamma",
    [
        (2.0, 10.0, 1.4),
        (3.0, 15.0, 1.4),
        (5.0, 20.0, 1.4),
        (2.5, 10.0, 1.67),
    ],
)
def test_oblique_consistency_with_normal_shock_component(mach1, theta_deg, gamma):
    res = calculate_oblique_shock(mach1, theta_deg=theta_deg, gamma=gamma)
    assert res["attached"] is True
    theta_rad = math.radians(theta_deg)

    for key in ("weak_solution", "strong_solution"):
        sol = res[key]
        beta_rad = math.radians(sol["beta_deg"])

        # Round-trip theta-beta-M check
        recovered_theta_deg = math.degrees(theta_from_beta_rad(beta_rad, mach1, gamma))
        assert recovered_theta_deg == pytest.approx(theta_deg, abs=0.01)

        # Normal Mach component & jump ratio equivalence
        expected_mn1 = mach1 * math.sin(beta_rad)
        assert sol["mn1"] == pytest.approx(expected_mn1, rel=1e-4)

        ns = calculate_normal_shock(sol["mn1"], gamma=gamma)
        assert sol["p2_over_p1"] == pytest.approx(ns["p2_over_p1"], rel=1e-4)
        assert sol["rho2_over_rho1"] == pytest.approx(ns["rho2_over_rho1"], rel=1e-4)
        assert sol["t2_over_t1"] == pytest.approx(ns["t2_over_t1"], rel=1e-4)
        assert sol["p02_over_p01"] == pytest.approx(ns["p02_over_p01"], rel=1e-4)

        expected_v_ratio = math.cos(beta_rad) / math.cos(beta_rad - theta_rad)
        assert sol["v2_over_v1"] == pytest.approx(expected_v_ratio, rel=1e-4)


def test_theta_max_increases_with_mach():
    mach_list = [1.0, 1.5, 2.0, 3.0, 5.0]
    theta_max_list = [
        math.degrees(max_deflection_point(m, gamma=1.4)[1]) for m in mach_list
    ]
    assert all(t1 < t2 for t1, t2 in zip(theta_max_list, theta_max_list[1:]))


@pytest.mark.parametrize("bad_mach1", [0.0, 0.99, -2.0, 50.1, float("nan"), float("inf")])
def test_invalid_mach1_raises(bad_mach1):
    with pytest.raises(ValueError):
        calculate_oblique_shock(bad_mach1, theta_deg=10.0)


@pytest.mark.parametrize("bad_theta", [-0.1, 90.0, 120.0, float("nan"), float("inf")])
def test_invalid_theta_raises(bad_theta):
    with pytest.raises(ValueError):
        calculate_oblique_shock(2.0, theta_deg=bad_theta)


@pytest.mark.parametrize("bad_gamma", [1.0, 2.1, float("nan")])
def test_invalid_gamma_raises(bad_gamma):
    with pytest.raises(ValueError):
        calculate_oblique_shock(2.0, theta_deg=10.0, gamma=bad_gamma)