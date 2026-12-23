import math
import pytest

from engineering.atmosphere import calculate_isa_1976
from engineering.compressible import calculate_isentropic_flow
from engineering.curves import (
    generate_atmosphere_curve,
    generate_fanno_curve,
    generate_isentropic_curve,
    generate_normal_shock_curve,
    generate_oblique_polar_curve,
    generate_prandtl_meyer_curve,
    generate_rayleigh_curve,
)
from engineering.fanno import calculate_fanno_flow
from engineering.normal_shock import calculate_normal_shock
from engineering.oblique_shock import theta_from_beta_rad
from engineering.prandtl_meyer import calculate_prandtl_meyer
from engineering.rayleigh import calculate_rayleigh_flow


def test_atmosphere_curve_structure_and_sea_level():
    res = generate_atmosphere_curve(max_alt_m=86000.0, points=87)
    assert res["max_alt_m"] == 86000.0

    for key in (
        "altitude_m",
        "altitude_ft",
        "temperature_K",
        "pressure_Pa",
        "density_kg_m3",
        "speed_of_sound_m_s",
        "temperature_ratio",
        "pressure_ratio",
        "density_ratio",
    ):
        assert len(res[key]) == 87

    assert res["altitude_m"][0] == 0.0
    assert res["altitude_m"][-1] == 86000.0
    assert res["altitude_ft"][-1] == pytest.approx(86000.0 / 0.3048, rel=1e-4)
    assert res["temperature_K"][0] == pytest.approx(288.15, abs=1e-2)
    assert res["pressure_Pa"][0] == pytest.approx(101325.0, abs=1.0)
    assert res["temperature_ratio"][0] == pytest.approx(1.0, abs=1e-5)
    assert res["pressure_ratio"][0] == pytest.approx(1.0, abs=1e-5)
    assert res["density_ratio"][0] == pytest.approx(1.0, abs=1e-5)


def test_atmosphere_curve_monotonic_decrease_and_consistency():
    res = generate_atmosphere_curve(max_alt_m=50000.0, points=51)
    assert all(p1 > p2 for p1, p2 in zip(res["pressure_Pa"], res["pressure_Pa"][1:]))
    assert all(
        r1 > r2 for r1, r2 in zip(res["density_kg_m3"], res["density_kg_m3"][1:])
    )

    idx_11km = res["altitude_m"].index(11000.0)
    exact = calculate_isa_1976(11000.0)
    assert res["temperature_K"][idx_11km] == pytest.approx(
        exact["temperature_K"], rel=1e-6
    )
    assert res["pressure_Pa"][idx_11km] == pytest.approx(
        exact["pressure_Pa"], rel=1e-6
    )
    assert res["density_kg_m3"][idx_11km] == pytest.approx(
        exact["density_kg_m3"], rel=1e-6
    )


@pytest.mark.parametrize("bad_max_alt", [50.0, 86001.0, float("nan"), float("inf")])
def test_atmosphere_curve_invalid_max_alt(bad_max_alt):
    with pytest.raises(ValueError):
        generate_atmosphere_curve(max_alt_m=bad_max_alt)


def test_isentropic_curve_stagnation_sonic_and_consistency():
    res = generate_isentropic_curve(gamma=1.4, max_mach=5.0, points=101)
    assert res["gamma"] == 1.4
    assert res["max_mach"] == 5.0
    assert len(res["mach"]) == 101
    assert res["mach"][0] == 0.0
    assert res["mach"][-1] == 5.0

    # Stagnation conditions at M = 0
    assert res["t_over_t0"][0] == pytest.approx(1.0, abs=1e-6)
    assert res["p_over_p0"][0] == pytest.approx(1.0, abs=1e-6)
    assert res["rho_over_rho0"][0] == pytest.approx(1.0, abs=1e-6)
    assert res["area_ratio_A_over_Astar"][0] is None
    assert res["mach_angle_deg"][0] is None
    assert res["prandtl_meyer_deg"][0] is None

    # Exact sonic point at M = 1
    sonic_idx = res["mach"].index(1.0)
    assert res["area_ratio_A_over_Astar"][sonic_idx] == pytest.approx(1.0, abs=1e-6)
    assert res["mach_angle_deg"][sonic_idx] == pytest.approx(90.0, abs=1e-4)
    assert res["prandtl_meyer_deg"][sonic_idx] == pytest.approx(0.0, abs=1e-4)
    assert all(v is None for v in res["mach_angle_deg"][:sonic_idx])
    assert all(v is not None for v in res["mach_angle_deg"][sonic_idx:])
    assert all(v is None for v in res["prandtl_meyer_deg"][:sonic_idx])
    assert all(v is not None for v in res["prandtl_meyer_deg"][sonic_idx:])

    # Monotonic decay of stagnation ratios & exact match at M = 2.0
    assert all(t1 > t2 for t1, t2 in zip(res["t_over_t0"], res["t_over_t0"][1:]))
    assert all(p1 > p2 for p1, p2 in zip(res["p_over_p0"], res["p_over_p0"][1:]))

    idx_2 = res["mach"].index(2.0)
    exact = calculate_isentropic_flow(2.0, gamma=1.4)
    assert res["area_ratio_A_over_Astar"][idx_2] == pytest.approx(
        exact["area_ratio_A_over_Astar"], rel=1e-6
    )
    assert res["mach_angle_deg"][idx_2] == pytest.approx(
        exact["mach_angle_deg"], abs=1e-4
    )
    assert res["prandtl_meyer_deg"][idx_2] == pytest.approx(
        exact["prandtl_meyer_deg"], abs=1e-4
    )


def test_isentropic_curve_subsonic_only_window():
    res = generate_isentropic_curve(gamma=1.4, max_mach=0.8, points=21)
    assert len(res["mach"]) == 21
    assert 1.0 not in res["mach"]
    assert all(v is None for v in res["mach_angle_deg"])
    assert all(v is None for v in res["prandtl_meyer_deg"])


def test_isentropic_curve_inserts_exact_sonic_off_grid():
    res = generate_isentropic_curve(gamma=1.4, max_mach=5.0, points=100)
    assert len(res["mach"]) == 101
    assert 1.0 in res["mach"]
    assert all(m1 < m2 for m1, m2 in zip(res["mach"], res["mach"][1:]))


@pytest.mark.parametrize(
    "gamma,max_mach",
    [
        (1.0, 5.0),
        (2.1, 5.0),
        (1.4, 0.4),
        (1.4, 50.1),
    ],
)
def test_isentropic_curve_invalid_inputs(gamma, max_mach):
    with pytest.raises(ValueError):
        generate_isentropic_curve(gamma=gamma, max_mach=max_mach)


def test_normal_shock_curve_limits_and_consistency():
    res = generate_normal_shock_curve(gamma=1.4, max_mach1=5.0, points=81)
    for key in (
        "mach1",
        "mach2",
        "p2_over_p1",
        "rho2_over_rho1",
        "t2_over_t1",
        "p02_over_p01",
        "p02_over_p1",
        "entropy_rise_ds_over_r",
    ):
        assert len(res[key]) == 81

    assert res["mach1"][0] == 1.0
    assert res["mach1"][-1] == 5.0
    assert res["mach2"][0] == pytest.approx(1.0, abs=1e-6)
    assert res["p2_over_p1"][0] == pytest.approx(1.0, abs=1e-6)
    assert res["rho2_over_rho1"][0] == pytest.approx(1.0, abs=1e-6)
    assert res["p02_over_p01"][0] == pytest.approx(1.0, abs=1e-6)
    assert res["entropy_rise_ds_over_r"][0] == pytest.approx(0.0, abs=1e-6)

    idx_2 = res["mach1"].index(2.0)
    exact = calculate_normal_shock(2.0, gamma=1.4)
    assert res["mach2"][idx_2] == pytest.approx(exact["mach2"], rel=1e-6)
    assert res["p2_over_p1"][idx_2] == pytest.approx(exact["p2_over_p1"], rel=1e-6)
    assert res["p02_over_p01"][idx_2] == pytest.approx(exact["p02_over_p01"], rel=1e-6)
    assert res["p02_over_p1"][idx_2] == pytest.approx(exact["p02_over_p1"], rel=1e-6)


def test_normal_shock_curve_monotonicity_and_hypersonic_limit():
    res = generate_normal_shock_curve(gamma=1.4, max_mach1=50.0, points=50)
    assert all(p1 < p2 for p1, p2 in zip(res["p2_over_p1"], res["p2_over_p1"][1:]))
    assert all(
        s1 < s2
        for s1, s2 in zip(res["entropy_rise_ds_over_r"], res["entropy_rise_ds_over_r"][1:])
    )
    assert all(m1 > m2 for m1, m2 in zip(res["mach2"], res["mach2"][1:]))
    assert all(p1 > p2 for p1, p2 in zip(res["p02_over_p01"], res["p02_over_p01"][1:]))
    assert res["rho2_over_rho1"][-1] < 6.0
    assert 0.0 < res["p02_over_p01"][-1] < 1e-4


@pytest.mark.parametrize("max_mach1", [1.0, 50.1, float("nan")])
def test_normal_shock_curve_invalid_max_mach1(max_mach1):
    with pytest.raises(ValueError):
        generate_normal_shock_curve(gamma=1.4, max_mach1=max_mach1)


def test_oblique_polar_curve_mach_2_branches_and_peak():
    res = generate_oblique_polar_curve(mach1=2.0, gamma=1.4, points=121)
    betas = res["beta_deg"]
    thetas = res["theta_deg"]
    branches = res["branch"]

    assert len(betas) == len(thetas) == len(branches)
    assert len(betas) in (121, 122)
    assert res["mach_angle_deg"] == pytest.approx(30.0, abs=1e-4)
    assert res["theta_max_deg"] == pytest.approx(22.97, abs=0.02)
    assert res["beta_at_theta_max_deg"] == pytest.approx(64.67, abs=0.05)

    assert all(b1 < b2 for b1, b2 in zip(betas, betas[1:]))
    assert betas[0] == pytest.approx(30.0, abs=1e-4)
    assert betas[-1] == pytest.approx(90.0, abs=1e-4)
    assert thetas[0] == pytest.approx(0.0, abs=1e-4)
    assert thetas[-1] == pytest.approx(0.0, abs=1e-4)

    assert branches.count("max") == 1
    max_idx = branches.index("max")
    assert betas[max_idx] == pytest.approx(res["beta_at_theta_max_deg"], abs=1e-3)
    assert thetas[max_idx] == pytest.approx(res["theta_max_deg"], abs=1e-3)
    assert thetas[max_idx] == pytest.approx(max(thetas), abs=1e-6)
    assert all(br == "weak" for br in branches[:max_idx])
    assert all(br == "strong" for br in branches[max_idx + 1 :])


def test_oblique_polar_curve_sonic_limit():
    res = generate_oblique_polar_curve(mach1=1.0, gamma=1.4, points=50)
    assert res["mach_angle_deg"] == 90.0
    assert res["theta_max_deg"] == 0.0
    assert res["beta_at_theta_max_deg"] == 90.0
    assert res["beta_deg"] == [90.0]
    assert res["theta_deg"] == [0.0]
    assert res["branch"] == ["max"]


def test_oblique_polar_curve_matches_theta_beta_m_equation():
    res = generate_oblique_polar_curve(mach1=3.0, gamma=1.4, points=61)
    for beta_deg, theta_deg in zip(res["beta_deg"], res["theta_deg"]):
        recovered_deg = math.degrees(
            theta_from_beta_rad(math.radians(beta_deg), mach1=3.0, gamma=1.4)
        )
        assert recovered_deg == pytest.approx(theta_deg, abs=1e-3)


@pytest.mark.parametrize("bad_mach1", [0.99, 50.1, float("nan")])
def test_oblique_polar_curve_invalid_mach1(bad_mach1):
    with pytest.raises(ValueError):
        generate_oblique_polar_curve(mach1=bad_mach1)


def test_prandtl_meyer_curve_defaults_and_consistency():
    res = generate_prandtl_meyer_curve(mach1=2.0, gamma=1.4, max_theta_deg=None, points=101)
    for key in (
        "theta_deg",
        "mach2",
        "mu2_deg",
        "nu2_deg",
        "p2_over_p1",
        "t2_over_t1",
        "rho2_over_rho1",
        "v2_over_v1",
        "fan_spread_deg",
    ):
        assert len(res[key]) == 101

    assert res["mach1"] == 2.0
    assert res["gamma"] == 1.4
    assert res["mu1_deg"] == pytest.approx(30.0, abs=1e-4)
    assert res["nu1_deg"] == pytest.approx(26.3798, abs=1e-3)
    assert res["nu_max_deg"] == pytest.approx(130.4541, abs=1e-3)
    assert res["theta_max_deg"] == pytest.approx(104.0743, abs=1e-3)
    assert res["max_theta_deg"] == pytest.approx(60.0, abs=1e-4)

    # Zero-deflection start
    assert res["theta_deg"][0] == 0.0
    assert res["theta_deg"][-1] == pytest.approx(60.0, abs=1e-4)
    assert res["mach2"][0] == pytest.approx(2.0, abs=1e-6)
    assert res["mu2_deg"][0] == pytest.approx(30.0, abs=1e-4)
    assert res["p2_over_p1"][0] == pytest.approx(1.0, abs=1e-6)
    assert res["t2_over_t1"][0] == pytest.approx(1.0, abs=1e-6)
    assert res["rho2_over_rho1"][0] == pytest.approx(1.0, abs=1e-6)
    assert res["v2_over_v1"][0] == pytest.approx(1.0, abs=1e-6)
    assert res["fan_spread_deg"][0] == pytest.approx(0.0, abs=1e-4)

    # Monotonic behavior across expansion
    assert all(m1 < m2 for m1, m2 in zip(res["mach2"], res["mach2"][1:]))
    assert all(mu1 > mu2 for mu1, mu2 in zip(res["mu2_deg"], res["mu2_deg"][1:]))
    assert all(p1 > p2 for p1, p2 in zip(res["p2_over_p1"], res["p2_over_p1"][1:]))
    assert all(t1 > t2 for t1, t2 in zip(res["t2_over_t1"], res["t2_over_t1"][1:]))
    assert all(r1 > r2 for r1, r2 in zip(res["rho2_over_rho1"], res["rho2_over_rho1"][1:]))
    assert all(v1 < v2 for v1, v2 in zip(res["v2_over_v1"], res["v2_over_v1"][1:]))
    assert all(
        s1 < s2 for s1, s2 in zip(res["fan_spread_deg"], res["fan_spread_deg"][1:])
    )

    # Exact midpoint match at theta = 30.0 deg
    assert res["theta_deg"][50] == pytest.approx(30.0, abs=1e-6)
    exact = calculate_prandtl_meyer(2.0, 30.0, gamma=1.4)
    assert res["mach2"][50] == pytest.approx(exact["mach2"], rel=1e-6)
    assert res["p2_over_p1"][50] == pytest.approx(exact["p2_over_p1"], rel=1e-6)
    assert res["t2_over_t1"][50] == pytest.approx(exact["t2_over_t1"], rel=1e-6)
    assert res["fan_spread_deg"][50] == pytest.approx(exact["fan_spread_deg"], abs=1e-4)


def test_prandtl_meyer_curve_custom_max_theta_and_sonic_start():
    res = generate_prandtl_meyer_curve(mach1=1.0, gamma=1.4, max_theta_deg=25.0, points=51)
    assert res["mu1_deg"] == pytest.approx(90.0, abs=1e-4)
    assert res["nu1_deg"] == pytest.approx(0.0, abs=1e-4)
    assert res["max_theta_deg"] == pytest.approx(25.0, abs=1e-4)
    assert res["theta_deg"][-1] == pytest.approx(25.0, abs=1e-4)
    assert res["mach2"][0] == pytest.approx(1.0, abs=1e-6)
    assert res["mach2"][-1] > 1.5
    assert all(v is not None for v in res["mach2"])


def test_prandtl_meyer_curve_auto_caps_below_60_for_high_mach():
    res = generate_prandtl_meyer_curve(mach1=5.0, gamma=1.4, max_theta_deg=None, points=41)
    assert res["max_theta_deg"] < 60.0
    assert res["max_theta_deg"] == pytest.approx(res["theta_max_deg"] * 0.90, abs=1e-3)
    assert all(m is not None for m in res["mach2"])


@pytest.mark.parametrize(
    "mach1,gamma,max_theta_deg",
    [
        (0.99, 1.4, None),
        (50.1, 1.4, None),
        (float("nan"), 1.4, None),
        (2.0, 1.0, None),
        (2.0, 2.1, None),
        (2.0, 1.4, 0.05),
        (2.0, 1.4, 105.0),
        (2.0, 1.4, float("inf")),
    ],
)
def test_prandtl_meyer_curve_invalid_inputs(mach1, gamma, max_theta_deg):
    with pytest.raises(ValueError):
        generate_prandtl_meyer_curve(
            mach1=mach1, gamma=gamma, max_theta_deg=max_theta_deg
        )


def test_fanno_curve_inserts_sonic_and_consistency():
    res = generate_fanno_curve(gamma=1.4, min_mach=0.1, max_mach=5.0, points=101)
    for key in (
        "mach",
        "t_over_tstar",
        "p_over_pstar",
        "rho_over_rhostar",
        "v_over_vstar",
        "p0_over_p0star",
        "impulse_over_istar",
        "fld_star",
        "entropy_to_sonic_ds_over_r",
    ):
        assert len(res[key]) == 102

    assert res["gamma"] == 1.4
    assert res["min_mach"] == 0.1
    assert res["max_mach"] == 5.0
    assert res["mach"][0] == 0.1
    assert res["mach"][-1] == 5.0
    assert res["fld_max_supersonic"] == pytest.approx(0.821508, abs=1e-5)
    assert all(m1 < m2 for m1, m2 in zip(res["mach"], res["mach"][1:]))

    sonic_idx = res["mach"].index(1.0)
    assert res["t_over_tstar"][sonic_idx] == pytest.approx(1.0, abs=1e-9)
    assert res["p_over_pstar"][sonic_idx] == pytest.approx(1.0, abs=1e-9)
    assert res["rho_over_rhostar"][sonic_idx] == pytest.approx(1.0, abs=1e-9)
    assert res["v_over_vstar"][sonic_idx] == pytest.approx(1.0, abs=1e-9)
    assert res["p0_over_p0star"][sonic_idx] == pytest.approx(1.0, abs=1e-9)
    assert res["impulse_over_istar"][sonic_idx] == pytest.approx(1.0, abs=1e-9)
    assert res["fld_star"][sonic_idx] == pytest.approx(0.0, abs=1e-9)
    assert res["entropy_to_sonic_ds_over_r"][sonic_idx] == pytest.approx(0.0, abs=1e-9)

    assert all(v >= 1.0 for v in res["p0_over_p0star"])
    assert all(v >= 0.0 for v in res["fld_star"])
    assert all(v < res["fld_max_supersonic"] for v in res["fld_star"][sonic_idx:])


def test_fanno_curve_on_grid_and_window_monotonicity():
    grid = generate_fanno_curve(gamma=1.4, min_mach=0.1, max_mach=5.0, points=50)
    assert len(grid["mach"]) == 50
    for target_m in (0.3, 2.0):
        idx = grid["mach"].index(target_m)
        exact = calculate_fanno_flow(target_m, gamma=1.4)
        assert grid["fld_star"][idx] == pytest.approx(exact["fld_star"], rel=1e-6)
        assert grid["p_over_pstar"][idx] == pytest.approx(exact["p_over_pstar"], rel=1e-6)
        assert grid["t_over_tstar"][idx] == pytest.approx(exact["t_over_tstar"], rel=1e-6)
        assert grid["p0_over_p0star"][idx] == pytest.approx(
            exact["p0_over_p0star"], rel=1e-6
        )

    sub = generate_fanno_curve(gamma=1.4, min_mach=0.1, max_mach=0.8, points=21)
    assert len(sub["mach"]) == 21
    assert 1.0 not in sub["mach"]
    assert all(f1 > f2 for f1, f2 in zip(sub["fld_star"], sub["fld_star"][1:]))
    assert all(
        p1 > p2 for p1, p2 in zip(sub["p0_over_p0star"], sub["p0_over_p0star"][1:])
    )

    sup = generate_fanno_curve(gamma=1.4, min_mach=1.5, max_mach=5.0, points=21)
    assert len(sup["mach"]) == 21
    assert 1.0 not in sup["mach"]
    assert all(f1 < f2 for f1, f2 in zip(sup["fld_star"], sup["fld_star"][1:]))
    assert all(
        p1 < p2 for p1, p2 in zip(sup["p0_over_p0star"], sup["p0_over_p0star"][1:])
    )


@pytest.mark.parametrize(
    "gamma,min_mach,max_mach",
    [
        (1.0, 0.1, 5.0),
        (2.1, 0.1, 5.0),
        (1.4, 0.005, 5.0),
        (1.4, 49.95, 50.0),
        (1.4, 0.1, 0.05),
        (1.4, 0.1, 50.1),
        (1.4, 2.0, 2.0),
        (1.4, float("nan"), 5.0),
    ],
)
def test_fanno_curve_invalid_inputs(gamma, min_mach, max_mach):
    with pytest.raises(ValueError):
        generate_fanno_curve(gamma=gamma, min_mach=min_mach, max_mach=max_mach)


def test_rayleigh_curve_inserts_sonic_and_temp_peak():
    res = generate_rayleigh_curve(gamma=1.4, min_mach=0.1, max_mach=5.0, points=101)
    for key in (
        "mach",
        "t0_over_t0star",
        "t_over_tstar",
        "p_over_pstar",
        "rho_over_rhostar",
        "v_over_vstar",
        "p0_over_p0star",
        "impulse_over_istar",
        "entropy_to_sonic_ds_over_r",
    ):
        assert len(res[key]) == 103

    assert res["gamma"] == 1.4
    assert res["min_mach"] == 0.1
    assert res["max_mach"] == 5.0
    assert res["mach"][0] == 0.1
    assert res["mach"][-1] == 5.0
    assert res["t_max_mach"] == pytest.approx(1.0 / math.sqrt(1.4), abs=1e-5)
    assert res["t_over_tstar_max"] == pytest.approx(36.0 / 35.0, abs=1e-6)
    assert res["t0_over_t0star_min_supersonic"] == pytest.approx(24.0 / 49.0, abs=1e-6)
    assert all(m1 < m2 for m1, m2 in zip(res["mach"], res["mach"][1:]))

    sonic_idx = res["mach"].index(1.0)
    assert res["t0_over_t0star"][sonic_idx] == pytest.approx(1.0, abs=1e-9)
    assert res["t_over_tstar"][sonic_idx] == pytest.approx(1.0, abs=1e-9)
    assert res["p_over_pstar"][sonic_idx] == pytest.approx(1.0, abs=1e-9)
    assert res["rho_over_rhostar"][sonic_idx] == pytest.approx(1.0, abs=1e-9)
    assert res["v_over_vstar"][sonic_idx] == pytest.approx(1.0, abs=1e-9)
    assert res["p0_over_p0star"][sonic_idx] == pytest.approx(1.0, abs=1e-9)
    assert res["entropy_to_sonic_ds_over_r"][sonic_idx] == pytest.approx(0.0, abs=1e-9)

    peak_idx = res["mach"].index(res["t_max_mach"])
    assert res["t_over_tstar"][peak_idx] == pytest.approx(36.0 / 35.0, abs=1e-6)
    assert res["t_over_tstar"][peak_idx] == pytest.approx(
        max(res["t_over_tstar"]), abs=1e-9
    )
    assert all(v == 1.0 for v in res["impulse_over_istar"])
    assert all(v <= 1.0 for v in res["t0_over_t0star"])
    assert all(v >= 1.0 for v in res["p0_over_p0star"])


def test_rayleigh_curve_on_grid_and_window_monotonicity():
    grid = generate_rayleigh_curve(gamma=1.4, min_mach=0.1, max_mach=5.0, points=50)
    assert len(grid["mach"]) == 51
    for target_m in (0.3, 2.0):
        idx = grid["mach"].index(target_m)
        exact = calculate_rayleigh_flow(target_m, gamma=1.4)
        assert grid["t0_over_t0star"][idx] == pytest.approx(
            exact["t0_over_t0star"], rel=1e-6
        )
        assert grid["t_over_tstar"][idx] == pytest.approx(
            exact["t_over_tstar"], rel=1e-6
        )
        assert grid["p_over_pstar"][idx] == pytest.approx(
            exact["p_over_pstar"], rel=1e-6
        )
        assert grid["p0_over_p0star"][idx] == pytest.approx(
            exact["p0_over_p0star"], rel=1e-6
        )

    sub = generate_rayleigh_curve(gamma=1.4, min_mach=0.1, max_mach=0.7, points=21)
    assert len(sub["mach"]) == 21
    assert 1.0 not in sub["mach"]
    assert sub["t_max_mach"] not in sub["mach"]
    assert all(
        t1 < t2 for t1, t2 in zip(sub["t0_over_t0star"], sub["t0_over_t0star"][1:])
    )
    assert all(t1 < t2 for t1, t2 in zip(sub["t_over_tstar"], sub["t_over_tstar"][1:]))

    sup = generate_rayleigh_curve(gamma=1.4, min_mach=1.5, max_mach=5.0, points=21)
    assert len(sup["mach"]) == 21
    assert 1.0 not in sup["mach"]
    assert sup["t_max_mach"] not in sup["mach"]
    assert all(
        t1 > t2 for t1, t2 in zip(sup["t0_over_t0star"], sup["t0_over_t0star"][1:])
    )
    assert all(
        v > sup["t0_over_t0star_min_supersonic"] for v in sup["t0_over_t0star"]
    )


@pytest.mark.parametrize(
    "gamma,min_mach,max_mach",
    [
        (1.0, 0.1, 5.0),
        (2.1, 0.1, 5.0),
        (1.4, 0.005, 5.0),
        (1.4, 49.95, 50.0),
        (1.4, 0.1, 0.05),
        (1.4, 0.1, 50.1),
        (1.4, 3.0, 2.0),
        (1.4, 0.1, float("inf")),
    ],
)
def test_rayleigh_curve_invalid_inputs(gamma, min_mach, max_mach):
    with pytest.raises(ValueError):
        generate_rayleigh_curve(gamma=gamma, min_mach=min_mach, max_mach=max_mach)


@pytest.mark.parametrize("bad_points", [9, 501, True, 50.5])
def test_curves_invalid_points_raises(bad_points):
    with pytest.raises(ValueError):
        generate_atmosphere_curve(points=bad_points)
    with pytest.raises(ValueError):
        generate_isentropic_curve(points=bad_points)
    with pytest.raises(ValueError):
        generate_normal_shock_curve(points=bad_points)
    with pytest.raises(ValueError):
        generate_oblique_polar_curve(points=bad_points)
    with pytest.raises(ValueError):
        generate_prandtl_meyer_curve(points=bad_points)
    with pytest.raises(ValueError):
        generate_fanno_curve(points=bad_points)
    with pytest.raises(ValueError):
        generate_rayleigh_curve(points=bad_points)