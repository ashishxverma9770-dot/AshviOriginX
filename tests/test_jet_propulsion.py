import math
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from engineering.jet_propulsion import (
    compute_jet_curves,
    compute_jet_propulsion,
)

client = TestClient(app)


# --- Core Brayton Cycle & Turbofan/Turbojet physics tests ---

def test_default_turbofan_cycle():
    res = compute_jet_propulsion()
    assert res["engine_type"] == "turbofan"
    assert res["net_thrust_kn"] > 0.0
    assert res["bypass_thrust_kn"] > 0.0
    assert res["bypass_thrust_share_pct"] > 50.0
    assert res["tsfc_mg_n_s"] is not None and res["tsfc_mg_n_s"] > 0.0
    assert 0.0 < res["thermal_efficiency"] < 1.0
    assert 0.0 < res["propulsive_efficiency"] < 1.0
    assert math.isclose(
        res["overall_efficiency"],
        res["thermal_efficiency"] * res["propulsive_efficiency"],
        rel_tol=1e-9,
    )
    # Stations: a, 2, 13, 3, 4, 5, 9, 19
    assert len(res["stations"]) == 8
    assert [s["station"] for s in res["stations"]] == ["a", "2", "13", "3", "4", "5", "9", "19"]


def test_turbojet_single_stream():
    res = compute_jet_propulsion(
        engine_type="turbojet",
        altitude_m=12000.0,
        mach=1.60,
        mass_flow_kg_s=85.0,
        compressor_pressure_ratio=18.0,
        turbine_inlet_temp_k=1700.0,
    )
    assert res["engine_type"] == "turbojet"
    assert res["bypass_ratio"] == 0.0
    assert res["bypass_thrust_kn"] == 0.0
    assert math.isclose(res["core_thrust_kn"], res["net_thrust_kn"], rel_tol=1e-9)
    assert res["net_thrust_kn"] > 0.0
    # Stations: a, 2, 3, 4, 5, 9 (no 13 or 19)
    assert [s["station"] for s in res["stations"]] == ["a", "2", "3", "4", "5", "9"]


def test_ideal_cycle_beats_real_cycle():
    real_res = compute_jet_propulsion()
    ideal_res = compute_jet_propulsion(
        eta_diffuser=1.0,
        eta_compressor=1.0,
        eta_fan=1.0,
        eta_burner=1.0,
        burner_pressure_ratio=1.0,
        eta_turbine=1.0,
        eta_nozzle=1.0,
        eta_mech=1.0,
    )
    assert ideal_res["net_thrust_kn"] > real_res["net_thrust_kn"]
    assert ideal_res["tsfc_mg_n_s"] < real_res["tsfc_mg_n_s"]
    assert ideal_res["overall_efficiency"] > real_res["overall_efficiency"]


def test_higher_bypass_ratio_lowers_tsfc_and_specific_thrust():
    low_bpr = compute_jet_propulsion(bypass_ratio=2.0, fan_pressure_ratio=1.65)
    high_bpr = compute_jet_propulsion(bypass_ratio=6.0, fan_pressure_ratio=1.65)
    assert high_bpr["specific_thrust_n_s_kg"] < low_bpr["specific_thrust_n_s_kg"]
    assert high_bpr["tsfc_mg_n_s"] < low_bpr["tsfc_mg_n_s"]
    assert high_bpr["propulsive_efficiency"] > low_bpr["propulsive_efficiency"]


def test_static_ground_test_mach_zero():
    res = compute_jet_propulsion(altitude_m=0.0, mach=0.0)
    assert res["flight_velocity_m_s"] == 0.0
    assert res["net_thrust_kn"] > 0.0
    assert res["propulsive_efficiency"] == 0.0
    assert res["overall_efficiency"] == 0.0
    assert "Static" in res["regime_note"]


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"engine_type": "ramjet"},
        {"altitude_m": -50.0},
        {"mach": -0.1},
        {"mass_flow_kg_s": 0.0},
        {"compressor_pressure_ratio": 1.0},
        {"turbine_inlet_temp_k": 500.0},  # below compressor exit Tt3
        {"bypass_ratio": -1.0},
        {"fan_pressure_ratio": 0.9},
        {"eta_compressor": 1.2},
        {"eta_turbine": 0.0},
    ],
)
def test_invalid_jet_inputs_raise_value_error(bad_kwargs):
    with pytest.raises(ValueError):
        compute_jet_propulsion(**bad_kwargs)


def test_jet_curves_turbofan_and_turbojet():
    fan_curve = compute_jet_curves(engine_type="turbofan", points=20)
    assert fan_curve["engine_type"] == "turbofan"
    assert len(fan_curve["opr_sweep"]["opr"]) > 5
    assert fan_curve["secondary_sweep"]["x_label"] == "Bypass Ratio (BPR)"
    assert len(fan_curve["secondary_sweep"]["x_values"]) > 5

    jet_curve = compute_jet_curves(
        engine_type="turbojet",
        mach=1.4,
        compressor_pressure_ratio=18.0,
        turbine_inlet_temp_k=1700.0,
        points=20,
    )
    assert jet_curve["engine_type"] == "turbojet"
    assert jet_curve["secondary_sweep"]["x_label"] == "Flight Mach Number (M)"
    assert len(jet_curve["secondary_sweep"]["x_values"]) > 5

    with pytest.raises(ValueError):
        compute_jet_curves(points=5)


# --- FastAPI endpoint tests ---

def test_api_jet_propulsion_endpoints():
    r_fan = client.get("/api/v1/jet-propulsion")
    assert r_fan.status_code == 200
    body = r_fan.json()
    assert body["engine_type"] == "turbofan"
    assert body["net_thrust_kn"] > 0.0

    r_jet = client.get(
        "/api/v1/jet-propulsion",
        params={
            "engine_type": "turbojet",
            "altitude_m": 12000,
            "mach": 1.6,
            "compressor_pressure_ratio": 18,
            "turbine_inlet_temp_k": 1700,
        },
    )
    assert r_jet.status_code == 200
    assert r_jet.json()["engine_type"] == "turbojet"

    r_curve = client.get("/api/v1/curves/jet-propulsion", params={"points": 20})
    assert r_curve.status_code == 200
    assert len(r_curve.json()["opr_sweep"]["opr"]) > 5

    r_bad = client.get("/api/v1/jet-propulsion", params={"engine_type": "invalid"})
    assert r_bad.status_code == 400