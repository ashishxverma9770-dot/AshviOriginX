import pytest

from engineering.atmosphere import (
    EARTH_RADIUS,
    calculate_isa_1976,
    geometric_to_geopotential,
)


def geopotential_to_geometric(h_m: float) -> float:
    return (EARTH_RADIUS * h_m) / (EARTH_RADIUS - h_m)


def test_sea_level_standard_conditions():
    res = calculate_isa_1976(0.0)
    assert res["temperature_K"] == pytest.approx(288.15, abs=0.01)
    assert res["temperature_C"] == pytest.approx(15.0, abs=0.01)
    assert res["pressure_Pa"] == pytest.approx(101325.0, rel=1e-4)
    assert res["density_kg_m3"] == pytest.approx(1.225, rel=1e-3)
    assert res["speed_of_sound_m_s"] == pytest.approx(340.294, rel=1e-3)
    assert res["dynamic_viscosity_Pa_s"] == pytest.approx(1.789e-5, rel=2e-3)
    assert res["density_ratio"] == pytest.approx(1.0, rel=1e-4)


def test_tropopause_11km_geopotential():
    z = geopotential_to_geometric(11000.0)
    res = calculate_isa_1976(z)
    assert geometric_to_geopotential(z) == pytest.approx(11000.0, abs=0.01)
    assert res["temperature_K"] == pytest.approx(216.65, abs=0.01)
    assert res["pressure_Pa"] == pytest.approx(22632.06, rel=1e-3)
    assert res["density_kg_m3"] == pytest.approx(0.363918, rel=1e-3)
    assert res["speed_of_sound_m_s"] == pytest.approx(295.07, rel=1e-3)


def test_stratosphere_20km_geopotential():
    z = geopotential_to_geometric(20000.0)
    res = calculate_isa_1976(z)
    assert res["temperature_K"] == pytest.approx(216.65, abs=0.01)
    assert res["pressure_Pa"] == pytest.approx(5474.89, rel=1e-3)
    assert res["density_kg_m3"] == pytest.approx(0.088035, rel=1e-3)


def test_pressure_decreases_with_altitude():
    altitudes = [0.0, 5000.0, 15000.0, 30000.0, 50000.0, 80000.0]
    pressures = [calculate_isa_1976(z)["pressure_Pa"] for z in altitudes]
    assert all(p1 > p2 for p1, p2 in zip(pressures, pressures[1:]))


def test_layer_boundary_continuity():
    z_tropopause = geopotential_to_geometric(11000.0)
    below = calculate_isa_1976(z_tropopause - 0.5)
    above = calculate_isa_1976(z_tropopause + 0.5)
    assert below["temperature_K"] == pytest.approx(above["temperature_K"], abs=0.01)
    assert below["pressure_Pa"] == pytest.approx(above["pressure_Pa"], rel=1e-3)
    assert below["density_kg_m3"] == pytest.approx(above["density_kg_m3"], rel=1e-3)


@pytest.mark.parametrize("bad_alt", [-1.0, 86001.0, float("nan"), float("inf")])
def test_invalid_altitude_raises(bad_alt):
    with pytest.raises(ValueError):
        calculate_isa_1976(bad_alt)