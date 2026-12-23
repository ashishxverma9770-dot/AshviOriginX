import math
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from engineering.performance import (
    compute_aircraft_performance,
    compute_performance_curves,
    isa_atmosphere,
)

client = TestClient(app)


# --- ISA Atmosphere helper tests ---

def test_isa_sea_level():
    atm = isa_atmosphere(0.0)
    assert math.isclose(atm["temperature_k"], 288.15, rel_tol=1e-6)
    assert math.isclose(atm["pressure_pa"], 101325.0, rel_tol=1e-6)
    assert math.isclose(atm["density_kg_m3"], 1.225, rel_tol=1e-3)
    assert math.isclose(atm["speed_of_sound_m_s"], 340.294, rel_tol=1e-3)


def test_isa_isothermal_stratosphere():
    atm = isa_atmosphere(15000.0)
    assert math.isclose(atm["temperature_k"], 216.65, rel_tol=1e-6)
    assert atm["pressure_pa"] < 20000.0
    assert atm["density_kg_m3"] < 0.25


def test_isa_altitude_bounds():
    with pytest.raises(ValueError):
        isa_atmosphere(-10.0)
    with pytest.raises(ValueError):
        isa_atmosphere(90000.0)


# --- Core Aircraft Performance physics tests ---

def test_default_prop_performance():
    res = compute_aircraft_performance()
    assert res["propulsion_type"] == "prop"
    assert res["is_stalled"] is False
    assert res["v_stall_m_s"] < res["velocity_m_s"]
    assert res["rate_of_climb_m_s"] > 0.0
    assert res["range_km"] > 0.0
    assert res["endurance_hr"] > 0.0
    assert res["max_range_km"] >= res["range_km"] - 1e-6
    assert res["max_endurance_hr"] >= res["endurance_hr"] - 1e-6


def test_characteristic_speed_ratios():
    res = compute_aircraft_performance()
    v_md = res["v_min_drag_m_s"]
    v_mp = res["v_min_power_m_s"]
    v_mr_jet = res["v_max_range_jet_m_s"]

    # Classical Anderson relations: V_mp = V_md / 3^(1/4), V_mr_jet = V_md * 3^(1/4)
    assert math.isclose(v_mp / v_md, 3.0 ** (-0.25), rel_tol=1e-6)
    assert math.isclose(v_mr_jet / v_md, 3.0 ** 0.25, rel_tol=1e-6)


def test_prop_optimum_range_and_endurance():
    base = compute_aircraft_performance(propulsion_type="prop")

    at_vmd = compute_aircraft_performance(
        propulsion_type="prop",
        velocity_m_s=base["v_min_drag_m_s"],
    )
    assert math.isclose(at_vmd["l_over_d"], at_vmd["ld_max"], rel_tol=1e-6)
    assert math.isclose(at_vmd["cd_induced"], 0.025, rel_tol=1e-6)
    assert math.isclose(at_vmd["range_km"], at_vmd["max_range_km"], rel_tol=1e-6)

    at_vmp = compute_aircraft_performance(
        propulsion_type="prop",
        velocity_m_s=base["v_min_power_m_s"],
    )
    assert math.isclose(at_vmp["endurance_hr"], at_vmp["max_endurance_hr"], rel_tol=1e-6)


def test_jet_optimum_range_and_endurance():
    jet_kwargs = dict(
        propulsion_type="jet",
        mass_kg=8500.0,
        wing_area_m2=24.0,
        aspect_ratio=8.5,
        oswald_e=0.82,
        cd0=0.020,
        cl_max=1.8,
        altitude_m=10000.0,
        fuel_mass_kg=2400.0,
        thrust_avail_n=16000.0,
        sfc=0.65,
    )
    base = compute_aircraft_performance(velocity_m_s=210.0, **jet_kwargs)
    assert base["propulsion_type"] == "jet"
    assert base["is_stalled"] is False

    # Jet max endurance occurs at V_md (max L/D)
    at_vmd = compute_aircraft_performance(velocity_m_s=base["v_min_drag_m_s"], **jet_kwargs)
    assert math.isclose(at_vmd["endurance_hr"], at_vmd["max_endurance_hr"], rel_tol=1e-6)

    # Jet max range occurs at V_mr_jet (max CL^(1/2)/CD)
    at_vmr = compute_aircraft_performance(velocity_m_s=base["v_max_range_jet_m_s"], **jet_kwargs)
    assert math.isclose(at_vmr["range_km"], at_vmr["max_range_km"], rel_tol=1e-6)


def test_stall_and_negative_excess_power_regimes():
    stalled = compute_aircraft_performance(velocity_m_s=15.0)
    assert stalled["is_stalled"] is True
    assert "STALL WARNING" in stalled["regime_note"]

    low_power = compute_aircraft_performance(velocity_m_s=65.0, power_avail_kw=15.0)
    assert low_power["is_stalled"] is False
    assert low_power["rate_of_climb_m_s"] < 0.0
    assert "Negative excess power" in low_power["regime_note"]


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"propulsion_type": "rocket"},
        {"mass_kg": 0.0},
        {"wing_area_m2": -5.0},
        {"oswald_e": 1.5},
        {"fuel_mass_kg": 1150.0},
        {"fuel_mass_kg": 0.0},
        {"prop_efficiency": 1.2},
        {"sfc": -0.1},
        {"propulsion_type": "jet", "thrust_avail_n": 0.0},
        {"propulsion_type": "prop", "power_avail_kw": 0.0},
    ],
)
def test_invalid_inputs_raise_value_error(bad_kwargs):
    with pytest.raises(ValueError):
        compute_aircraft_performance(**bad_kwargs)


def test_performance_curves_generation():
    curve = compute_performance_curves(points=50)
    assert len(curve["velocity_m_s"]) == 50
    assert len(curve["thrust_required_kn"]) == 50
    assert len(curve["power_required_kw"]) == 50
    assert len(curve["rate_of_climb_m_s"]) == 50
    assert curve["velocity_m_s"][0] < curve["velocity_m_s"][-1]

    with pytest.raises(ValueError):
        compute_performance_curves(points=5)


# --- FastAPI endpoint tests ---

def test_api_performance_prop_and_jet():
    r_prop = client.get("/api/v1/performance")
    assert r_prop.status_code == 200
    data_p = r_prop.json()
    assert data_p["propulsion_type"] == "prop"
    assert data_p["range_km"] > 0

    r_jet = client.get(
        "/api/v1/performance",
        params={
            "propulsion_type": "jet",
            "mass_kg": 8500,
            "wing_area_m2": 24,
            "velocity_m_s": 210,
            "altitude_m": 10000,
            "fuel_mass_kg": 2400,
            "thrust_avail_n": 16000,
            "sfc": 0.65,
        },
    )
    assert r_jet.status_code == 200
    assert r_jet.json()["propulsion_type"] == "jet"


def test_api_performance_curves_and_error():
    r_curve = client.get("/api/v1/curves/performance", params={"points": 40})
    assert r_curve.status_code == 200
    body = r_curve.json()
    assert len(body["velocity_m_s"]) == 40
    assert len(body["l_over_d"]) == 40

    r_bad = client.get("/api/v1/performance", params={"propulsion_type": "invalid"})
    assert r_bad.status_code == 400