import math
import pytest

from engineering.fanno import (
    calculate_fanno_flow,
    fanno_parameter,
    mach_from_fanno_parameter,
    max_supersonic_fanno_parameter,
)
from engineering.rayleigh import (
    calculate_rayleigh_flow,
    mach_from_rayleigh_t0_ratio,
    max_temp_mach,
    max_temp_ratio,
    min_supersonic_t0_ratio,
    rayleigh_t0_ratio,
)


# --- FANNO FLOW TESTS ---


def test_fanno_sonic_state():
    res = calculate_fanno_flow(1.0, gamma=1.4)
    assert res["regime"] == "Sonic Choked State (M = 1)"
    assert res["t_over_tstar"] == pytest.approx(1.0, abs=1e-9)
    assert res["p_over_pstar"] == pytest.approx(1.0, abs=1e-9)
    assert res["rho_over_rhostar"] == pytest.approx(1.0, abs=1e-9)
    assert res["v_over_vstar"] == pytest.approx(1.0, abs=1e-9)
    assert res["p0_over_p0star"] == pytest.approx(1.0, abs=1e-9)
    assert res["impulse_over_istar"] == pytest.approx(1.0, abs=1e-9)
    assert res["fld_star"] == pytest.approx(0.0, abs=1e-9)
    assert res["entropy_to_sonic_ds_over_r"] == pytest.approx(0.0, abs=1e-9)
    assert res["duct_analysis"] is None
    assert max_supersonic_fanno_parameter(1.4) == pytest.approx(0.821508, abs=1e-5)


def test_fanno_mach_0_3_and_2_references():
    sub = calculate_fanno_flow(0.3, gamma=1.4)
    assert sub["regime"] == "Subsonic Fanno Flow (Accelerating)"
    assert sub["fld_star"] == pytest.approx(5.2993, abs=1e-3)
    assert sub["t_over_tstar"] == pytest.approx(1.1788, abs=1e-3)
    assert sub["p_over_pstar"] == pytest.approx(3.6191, abs=1e-3)
    assert sub["rho_over_rhostar"] == pytest.approx(3.0702, abs=1e-3)
    assert sub["v_over_vstar"] == pytest.approx(0.3257, abs=1e-3)
    assert sub["p0_over_p0star"] == pytest.approx(2.0351, abs=1e-3)
    assert sub["entropy_to_sonic_ds_over_r"] == pytest.approx(
        math.log(sub["p0_over_p0star"]), abs=1e-6
    )

    sup = calculate_fanno_flow(2.0, gamma=1.4)
    assert sup["regime"] == "Supersonic Fanno Flow (Decelerating)"
    assert sup["fld_star"] == pytest.approx(0.3050, abs=1e-3)
    assert sup["t_over_tstar"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert sup["p_over_pstar"] == pytest.approx(0.408248, abs=1e-5)
    assert sup["rho_over_rhostar"] == pytest.approx(0.612372, abs=1e-5)
    assert sup["v_over_vstar"] == pytest.approx(1.632993, abs=1e-5)
    assert sup["p0_over_p0star"] == pytest.approx(1.6875, abs=1e-6)
    assert sup["entropy_to_sonic_ds_over_r"] == pytest.approx(
        math.log(1.6875), abs=1e-6
    )

    hyp = calculate_fanno_flow(5.0, gamma=1.4)
    assert hyp["regime"] == "Hypersonic Fanno Flow (Decelerating)"


def test_fanno_duct_subsonic_and_supersonic_exit():
    sub = calculate_fanno_flow(0.3, gamma=1.4, fld_duct=2.0)
    da_sub = sub["duct_analysis"]
    assert da_sub["choked"] is False
    assert da_sub["message"] is None
    assert 0.3 < da_sub["mach2"] < 1.0
    assert da_sub["fld_star_remaining"] == pytest.approx(
        sub["fld_star"] - 2.0, rel=1e-6
    )
    assert fanno_parameter(da_sub["mach2"], 1.4) == pytest.approx(
        da_sub["fld_star_remaining"], abs=1e-4
    )
    assert da_sub["p2_over_p1"] < 1.0
    assert da_sub["t2_over_t1"] < 1.0
    assert da_sub["v2_over_v1"] > 1.0
    assert da_sub["p02_over_p01"] < 1.0
    assert da_sub["entropy_rise_ds_over_r"] > 0.0

    sup = calculate_fanno_flow(2.0, gamma=1.4, fld_duct=0.15)
    da_sup = sup["duct_analysis"]
    assert da_sup["choked"] is False
    assert da_sup["message"] is None
    assert 1.0 < da_sup["mach2"] < 2.0
    assert da_sup["fld_star_remaining"] == pytest.approx(
        sup["fld_star"] - 0.15, rel=1e-6
    )
    assert fanno_parameter(da_sup["mach2"], 1.4) == pytest.approx(
        da_sup["fld_star_remaining"], abs=1e-4
    )
    assert da_sup["p2_over_p1"] > 1.0
    assert da_sup["t2_over_t1"] > 1.0
    assert da_sup["v2_over_v1"] < 1.0
    assert da_sup["p02_over_p01"] < 1.0
    assert da_sup["entropy_rise_ds_over_r"] > 0.0


def test_fanno_duct_zero_exact_and_over_choked():
    zero = calculate_fanno_flow(0.3, gamma=1.4, fld_duct=0.0)["duct_analysis"]
    assert zero["choked"] is False
    assert zero["mach2"] == pytest.approx(0.3, abs=1e-6)
    assert zero["p2_over_p1"] == 1.0
    assert zero["p02_over_p01"] == 1.0
    assert zero["entropy_rise_ds_over_r"] == 0.0

    sonic_zero = calculate_fanno_flow(1.0, gamma=1.4, fld_duct=0.0)["duct_analysis"]
    assert sonic_zero["choked"] is True

    exact_len = calculate_fanno_flow(0.3, gamma=1.4)["fld_star"]
    exact_choke = calculate_fanno_flow(0.3, gamma=1.4, fld_duct=exact_len)["duct_analysis"]
    assert exact_choke["choked"] is True
    assert exact_choke["mach2"] == 1.0
    assert "exact sonic choking" in exact_choke["message"].lower()

    over = calculate_fanno_flow(0.3, gamma=1.4, fld_duct=6.0)["duct_analysis"]
    assert over["choked"] is True
    assert over["mach2"] is None
    assert over["p2_over_p1"] is None
    assert "choking exceeded" in over["message"].lower()


@pytest.mark.parametrize(
    "mach,gamma,branch",
    [
        (0.15, 1.4, "subsonic"),
        (0.65, 1.4, "subsonic"),
        (1.0, 1.4, "subsonic"),
        (1.5, 1.4, "supersonic"),
        (3.5, 1.67, "supersonic"),
    ],
)
def test_fanno_parameter_roundtrip(mach, gamma, branch):
    fld = fanno_parameter(mach, gamma)
    recovered = mach_from_fanno_parameter(fld, gamma=gamma, branch=branch)
    assert recovered == pytest.approx(mach, rel=1e-6)


@pytest.mark.parametrize("bad_mach", [0.0, 0.005, -1.0, 50.1, float("nan"), float("inf")])
def test_fanno_invalid_mach_raises(bad_mach):
    with pytest.raises(ValueError):
        calculate_fanno_flow(bad_mach)


@pytest.mark.parametrize(
    "gamma,fld_duct",
    [
        (1.0, None),
        (2.1, None),
        (1.4, -0.1),
        (1.4, float("nan")),
        (1.4, float("inf")),
    ],
)
def test_fanno_invalid_gamma_and_fld_raises(gamma, fld_duct):
    with pytest.raises(ValueError):
        calculate_fanno_flow(0.3, gamma=gamma, fld_duct=fld_duct)


def test_fanno_inverse_invalid_inputs_raise():
    with pytest.raises(ValueError):
        mach_from_fanno_parameter(-0.1, gamma=1.4, branch="subsonic")
    with pytest.raises(ValueError):
        mach_from_fanno_parameter(0.2, gamma=1.4, branch="invalid")
    with pytest.raises(ValueError):
        mach_from_fanno_parameter(
            max_supersonic_fanno_parameter(1.4), gamma=1.4, branch="supersonic"
        )


# --- RAYLEIGH FLOW TESTS ---


def test_rayleigh_sonic_state_and_limits():
    res = calculate_rayleigh_flow(1.0, gamma=1.4)
    assert res["regime"] == "Sonic Choked State (M = 1)"
    assert res["t0_over_t0star"] == pytest.approx(1.0, abs=1e-9)
    assert res["t_over_tstar"] == pytest.approx(1.0, abs=1e-9)
    assert res["p_over_pstar"] == pytest.approx(1.0, abs=1e-9)
    assert res["rho_over_rhostar"] == pytest.approx(1.0, abs=1e-9)
    assert res["v_over_vstar"] == pytest.approx(1.0, abs=1e-9)
    assert res["p0_over_p0star"] == pytest.approx(1.0, abs=1e-9)
    assert res["impulse_over_istar"] == 1.0
    assert res["entropy_to_sonic_ds_over_r"] == pytest.approx(0.0, abs=1e-9)
    assert res["t02_over_t01_min_cooling"] is None
    assert res["heat_analysis"] is None

    assert min_supersonic_t0_ratio(1.4) == pytest.approx(24.0 / 49.0, abs=1e-9)
    assert max_temp_mach(1.4) == pytest.approx(1.0 / math.sqrt(1.4), abs=1e-9)
    assert max_temp_ratio(1.4) == pytest.approx(36.0 / 35.0, abs=1e-9)


def test_rayleigh_mach_0_3_and_2_references():
    sub = calculate_rayleigh_flow(0.3, gamma=1.4)
    assert sub["regime"] == "Subsonic Rayleigh Flow (Heating: M↑, T↑)"
    assert sub["t0_over_t0star"] == pytest.approx(0.3469, abs=1e-3)
    assert sub["t_over_tstar"] == pytest.approx(0.4089, abs=1e-3)
    assert sub["p_over_pstar"] == pytest.approx(2.1314, abs=1e-3)
    assert sub["rho_over_rhostar"] == pytest.approx(5.2130, abs=1e-3)
    assert sub["v_over_vstar"] == pytest.approx(0.1918, abs=1e-3)
    assert sub["p0_over_p0star"] == pytest.approx(1.1985, abs=1e-3)
    assert sub["impulse_over_istar"] == 1.0

    sup = calculate_rayleigh_flow(2.0, gamma=1.4)
    assert sup["regime"] == "Supersonic Rayleigh Flow (Heating: M↓, T↑)"
    assert sup["t0_over_t0star"] == pytest.approx(96.0 / 121.0, abs=1e-6)
    assert sup["t_over_tstar"] == pytest.approx(64.0 / 121.0, abs=1e-6)
    assert sup["p_over_pstar"] == pytest.approx(4.0 / 11.0, abs=1e-6)
    assert sup["rho_over_rhostar"] == pytest.approx(11.0 / 16.0, abs=1e-6)
    assert sup["v_over_vstar"] == pytest.approx(16.0 / 11.0, abs=1e-6)
    assert sup["p0_over_p0star"] == pytest.approx(1.5031, abs=1e-3)
    assert sup["t02_over_t01_max_choking"] == pytest.approx(121.0 / 96.0, abs=1e-6)
    assert sup["t02_over_t01_min_cooling"] == pytest.approx(121.0 / 196.0, abs=1e-6)

    band = calculate_rayleigh_flow(0.9, gamma=1.4)
    assert band["regime"] == "Subsonic Rayleigh Flow (Heating: M↑, T↓)"

    hyp = calculate_rayleigh_flow(5.0, gamma=1.4)
    assert hyp["regime"] == "Hypersonic Rayleigh Flow (Heating: M↓, T↑)"


def test_rayleigh_heating_cooling_and_temp_drop_band():
    sub_heat = calculate_rayleigh_flow(0.3, gamma=1.4, t02_over_t01=1.5)
    ha = sub_heat["heat_analysis"]
    assert ha["heat_mode"] == "Heat Addition (Heating)"
    assert ha["choked"] is False
    assert ha["cooling_limit_exceeded"] is False
    assert 0.3 < ha["mach2"] < 0.845
    assert ha["t0_over_t0star_exit"] == pytest.approx(
        sub_heat["t0_over_t0star"] * 1.5, rel=1e-6
    )
    assert ha["t2_over_t1"] > 1.0
    assert ha["p2_over_p1"] < 1.0
    assert ha["v2_over_v1"] > 1.0
    assert ha["p02_over_p01"] < 1.0
    assert ha["impulse2_over_impulse1"] == 1.0
    assert ha["entropy_change_ds_over_r"] > 0.0

    # Between 1/sqrt(gamma) and 1.0, adding heat lowers static temperature
    band_heat = calculate_rayleigh_flow(0.85, gamma=1.4, t02_over_t01=1.005)["heat_analysis"]
    assert 0.85 < band_heat["mach2"] < 1.0
    assert band_heat["t2_over_t1"] < 1.0

    sub_cool = calculate_rayleigh_flow(0.3, gamma=1.4, t02_over_t01=0.7)["heat_analysis"]
    assert sub_cool["heat_mode"] == "Heat Rejection (Cooling)"
    assert sub_cool["mach2"] < 0.3
    assert sub_cool["t2_over_t1"] < 1.0
    assert sub_cool["p2_over_p1"] > 1.0
    assert sub_cool["p02_over_p01"] > 1.0
    assert sub_cool["entropy_change_ds_over_r"] < 0.0

    sup_heat = calculate_rayleigh_flow(2.0, gamma=1.4, t02_over_t01=1.15)["heat_analysis"]
    assert 1.0 < sup_heat["mach2"] < 2.0
    assert sup_heat["t2_over_t1"] > 1.0
    assert sup_heat["p2_over_p1"] > 1.0
    assert sup_heat["v2_over_v1"] < 1.0
    assert sup_heat["p02_over_p01"] < 1.0
    assert sup_heat["entropy_change_ds_over_r"] > 0.0


def test_rayleigh_adiabatic_choking_and_cooling_limits():
    ad = calculate_rayleigh_flow(0.3, gamma=1.4, t02_over_t01=1.0)["heat_analysis"]
    assert ad["heat_mode"] == "Adiabatic (No Heat Transfer)"
    assert ad["choked"] is False
    assert ad["mach2"] == pytest.approx(0.3, abs=1e-6)
    assert ad["entropy_change_ds_over_r"] == 0.0

    max_heat = calculate_rayleigh_flow(0.3, gamma=1.4)["t02_over_t01_max_choking"]
    exact_choke = calculate_rayleigh_flow(0.3, gamma=1.4, t02_over_t01=max_heat)[
        "heat_analysis"
    ]
    assert exact_choke["choked"] is True
    assert exact_choke["mach2"] == 1.0
    assert "exact thermal choking" in exact_choke["message"].lower()

    over_heat = calculate_rayleigh_flow(0.3, gamma=1.4, t02_over_t01=3.2)["heat_analysis"]
    assert over_heat["choked"] is True
    assert over_heat["cooling_limit_exceeded"] is False
    assert over_heat["mach2"] is None
    assert "thermal choking" in over_heat["message"].lower()

    cool_limit = calculate_rayleigh_flow(2.0, gamma=1.4, t02_over_t01=0.6)["heat_analysis"]
    assert cool_limit["choked"] is False
    assert cool_limit["cooling_limit_exceeded"] is True
    assert cool_limit["mach2"] is None
    assert "cooling limit" in cool_limit["message"].lower()

    bifurc = calculate_rayleigh_flow(1.0, gamma=1.4, t02_over_t01=0.8)["heat_analysis"]
    assert bifurc["choked"] is False
    assert bifurc["cooling_limit_exceeded"] is False
    assert bifurc["mach2"] is None
    assert "bifurcates" in bifurc["message"].lower()


@pytest.mark.parametrize(
    "mach,gamma,branch",
    [
        (0.15, 1.4, "subsonic"),
        (0.65, 1.4, "subsonic"),
        (1.0, 1.4, "subsonic"),
        (1.5, 1.4, "supersonic"),
        (3.5, 1.67, "supersonic"),
    ],
)
def test_rayleigh_t0_ratio_roundtrip(mach, gamma, branch):
    ratio = rayleigh_t0_ratio(mach, gamma)
    recovered = mach_from_rayleigh_t0_ratio(ratio, gamma=gamma, branch=branch)
    assert recovered == pytest.approx(mach, rel=1e-6)


@pytest.mark.parametrize("bad_mach", [0.0, 0.005, -1.0, 50.1, float("nan"), float("inf")])
def test_rayleigh_invalid_mach_raises(bad_mach):
    with pytest.raises(ValueError):
        calculate_rayleigh_flow(bad_mach)


@pytest.mark.parametrize(
    "gamma,t02_over_t01",
    [
        (1.0, None),
        (2.1, None),
        (1.4, 0.0),
        (1.4, -0.5),
        (1.4, float("nan")),
        (1.4, float("inf")),
    ],
)
def test_rayleigh_invalid_gamma_and_t0_ratio_raises(gamma, t02_over_t01):
    with pytest.raises(ValueError):
        calculate_rayleigh_flow(0.3, gamma=gamma, t02_over_t01=t02_over_t01)


def test_rayleigh_inverse_invalid_inputs_raise():
    with pytest.raises(ValueError):
        mach_from_rayleigh_t0_ratio(1.01, gamma=1.4, branch="subsonic")
    with pytest.raises(ValueError):
        mach_from_rayleigh_t0_ratio(0.0, gamma=1.4, branch="subsonic")
    with pytest.raises(ValueError):
        mach_from_rayleigh_t0_ratio(0.6, gamma=1.4, branch="invalid")
    with pytest.raises(ValueError):
        mach_from_rayleigh_t0_ratio(
            min_supersonic_t0_ratio(1.4), gamma=1.4, branch="supersonic"
        )