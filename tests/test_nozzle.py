import pytest
from engineering.nozzle import calculate_cd_nozzle, generate_cd_nozzle_curve


def test_nozzle_critical_pressure_ratios():
    res = calculate_cd_nozzle(area_ratio=2.0, pb_over_p0=0.5, gamma=1.4)
    assert res["design_subsonic_mach"] == pytest.approx(0.3059, abs=1e-3)
    assert res["design_supersonic_mach"] == pytest.approx(2.1972, abs=1e-3)
    assert res["critical_pb1_over_p0"] == pytest.approx(0.9372, abs=1e-3)
    assert res["critical_pb2_over_p0"] == pytest.approx(0.5134, abs=1e-3)
    assert res["critical_pb3_over_p0"] == pytest.approx(0.0939, abs=1e-3)


def test_nozzle_subsonic_unchoked():
    res = calculate_cd_nozzle(area_ratio=2.0, pb_over_p0=0.97, gamma=1.4)
    assert res["regime"] == "Subsonic Unchoked"
    assert res["choked"] is False
    assert res["shock_in_nozzle"] is False
    assert 0.0 < res["exit_mach"] < res["throat_mach"] < 1.0
    assert res["pe_over_p0"] == pytest.approx(0.97, abs=1e-6)
    assert res["p0e_over_p0"] == 1.0


def test_nozzle_internal_normal_shock():
    res = calculate_cd_nozzle(area_ratio=2.0, pb_over_p0=0.70, gamma=1.4)
    assert res["regime"] == "Normal Shock Inside Nozzle"
    assert res["choked"] is True
    assert res["shock_in_nozzle"] is True
    assert res["throat_mach"] == 1.0
    assert 0.0 < res["exit_mach"] < 1.0
    assert res["pe_over_p0"] == pytest.approx(0.70, abs=1e-6)
    assert 1.0 < res["shock_area_over_at"] < 2.0
    assert res["shock_m1"] > 1.0
    assert res["shock_m2"] < 1.0
    assert 0.0 < res["p0e_over_p0"] < 1.0
    assert res["entropy_rise_ds_over_r"] > 0.0


def test_nozzle_over_perfect_and_under_expanded():
    over = calculate_cd_nozzle(area_ratio=2.0, pb_over_p0=0.25, gamma=1.4)
    assert "Over-Expanded" in over["regime"]
    assert over["choked"] is True
    assert over["shock_in_nozzle"] is False
    assert over["exit_mach"] == pytest.approx(2.1972, abs=1e-3)
    assert over["pe_over_p0"] < 0.25

    perfect = calculate_cd_nozzle(
        area_ratio=2.0, pb_over_p0=over["critical_pb3_over_p0"], gamma=1.4
    )
    assert "Perfectly Expanded" in perfect["regime"]
    assert perfect["pe_over_p0"] == pytest.approx(perfect["pb_over_p0"], abs=1e-5)

    under = calculate_cd_nozzle(area_ratio=2.0, pb_over_p0=0.04, gamma=1.4)
    assert "Under-Expanded" in under["regime"]
    assert under["exit_mach"] == pytest.approx(2.1972, abs=1e-3)
    assert under["pe_over_p0"] > 0.04


def test_nozzle_curve_generation_with_shock():
    curve = generate_cd_nozzle_curve(area_ratio=2.0, pb_over_p0=0.70, gamma=1.4, points=81)
    assert len(curve["x_norm"]) >= 81
    assert curve["x_shock"] is not None
    assert 0.35 < curve["x_shock"] < 1.0
    assert curve["p0_over_p01"][0] == pytest.approx(1.0, abs=1e-9)
    assert curve["p0_over_p01"][-1] < 1.0


@pytest.mark.parametrize(
    "area_ratio,pb_over_p0,gamma",
    [
        (1.0, 0.5, 1.4),
        (0.5, 0.5, 1.4),
        (2.0, 0.0, 1.4),
        (2.0, 1.2, 1.4),
        (2.0, 0.5, 1.0),
        (2.0, 0.5, 2.5),
    ],
)
def test_nozzle_invalid_inputs_raise(area_ratio, pb_over_p0, gamma):
    with pytest.raises(ValueError):
        calculate_cd_nozzle(area_ratio, pb_over_p0, gamma)