import math
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from engineering.rocket import (
    G0,
    calculate_rocket_propulsion,
    generate_rocket_altitude_curve,
)

client = TestClient(app)


def test_rocket_ideal_expansion_identity():
    base = calculate_rocket_propulsion(
        pc_mpa=7.0, tc_k=3500.0, throat_area_m2=0.05, area_ratio=15.0, gamma=1.2, molar_mass_g_mol=22.0
    )
    pe_pa = base["exit_pressure_kPa"] * 1000.0
    opt = calculate_rocket_propulsion(
        pc_mpa=7.0, tc_k=3500.0, throat_area_m2=0.05, area_ratio=15.0, gamma=1.2, molar_mass_g_mol=22.0, pa_pa=pe_pa
    )
    assert opt["regime"] == "Ideally Expanded"
    assert opt["separation_risk"] is False
    assert math.isclose(opt["eff_exhaust_vel_m_s"], opt["exit_velocity_m_s"], rel_tol=1e-6)
    assert math.isclose(opt["isp_s"], opt["exit_velocity_m_s"] / G0, rel_tol=1e-6)
    assert math.isclose(opt["cf"] * opt["c_star_m_s"], opt["eff_exhaust_vel_m_s"], rel_tol=1e-6)


def test_rocket_vacuum_and_high_altitude():
    vac = calculate_rocket_propulsion(pa_pa=0.0)
    high = calculate_rocket_propulsion(altitude_m=90000.0)
    assert vac["regime"] == "Vacuum Operation"
    assert math.isclose(vac["thrust_kN"], vac["thrust_vac_kN"], rel_tol=1e-9)
    assert math.isclose(vac["isp_s"], vac["isp_vac_s"], rel_tol=1e-9)
    assert math.isclose(vac["cf"], vac["cf_vac"], rel_tol=1e-9)
    assert math.isclose(high["thrust_kN"], vac["thrust_kN"], rel_tol=1e-9)


def test_rocket_thrust_increases_with_altitude():
    sl = calculate_rocket_propulsion(altitude_m=0.0)
    mid = calculate_rocket_propulsion(altitude_m=15000.0)
    top = calculate_rocket_propulsion(altitude_m=50000.0)
    assert sl["thrust_kN"] < mid["thrust_kN"] < top["thrust_kN"] <= sl["thrust_vac_kN"]
    assert sl["isp_s"] < mid["isp_s"] < top["isp_s"] <= sl["isp_vac_s"]


def test_rocket_separation_risk_and_under_expanded():
    sep = calculate_rocket_propulsion(pc_mpa=5.0, area_ratio=45.0, altitude_m=0.0)
    assert sep["separation_risk"] is True
    assert "Separation" in sep["regime"]

    under = calculate_rocket_propulsion(pc_mpa=10.0, area_ratio=5.0, altitude_m=20000.0)
    assert under["regime"] == "Under-Expanded"
    assert under["separation_risk"] is False


def test_rocket_altitude_curve():
    curve = generate_rocket_altitude_curve(max_alt_m=50000.0, points=26)
    assert len(curve["altitude_km"]) == 26
    assert len(curve["thrust_kN"]) == 26
    assert len(curve["isp_s"]) == 26
    assert curve["altitude_km"][0] == 0.0
    assert math.isclose(curve["altitude_km"][-1], 50.0, rel_tol=1e-9)
    assert curve["thrust_kN"][-1] > curve["thrust_kN"][0]
    assert curve["ambient_pressure_kPa"][-1] < curve["ambient_pressure_kPa"][0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pc_mpa": 0.0},
        {"tc_k": -100.0},
        {"throat_area_m2": 0.0},
        {"area_ratio": 0.8},
        {"gamma": 1.0},
        {"gamma": 2.1},
        {"molar_mass_g_mol": 0.0},
        {"altitude_m": -50.0},
        {"pa_pa": -1.0},
    ],
)
def test_rocket_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        calculate_rocket_propulsion(**kwargs)


def test_rocket_api_endpoints():
    r = client.get("/api/v1/rocket?pc_mpa=7.0&tc_k=3500&throat_area_m2=0.05&area_ratio=15&altitude_m=0")
    assert r.status_code == 200
    d = r.json()
    assert d["thrust_kN"] > 0 and d["isp_s"] > 200 and d["exit_mach"] > 1.0

    rc = client.get("/api/v1/curves/rocket?max_alt_m=60000&points=31")
    assert rc.status_code == 200
    assert len(rc.json()["altitude_km"]) == 31

    bad = [
        "/api/v1/rocket?pc_mpa=-1",
        "/api/v1/rocket?area_ratio=0.5",
        "/api/v1/rocket?gamma=1.0",
        "/api/v1/curves/rocket?points=1",
    ]
    for url in bad:
        assert client.get(url).status_code == 400