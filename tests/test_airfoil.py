import math
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from engineering.airfoil import (
    calculate_airfoil_wing,
    generate_airfoil_polar_curve,
)

client = TestClient(app)


def test_airfoil_symmetric_naca0012():
    res = calculate_airfoil_wing(naca_code="0012", alpha_deg=0.0)
    assert math.isclose(res["alpha_l0_deg"], 0.0, abs_tol=1e-6)
    assert math.isclose(res["cl_2d"], 0.0, abs_tol=1e-6)
    assert math.isclose(res["cl_3d"], 0.0, abs_tol=1e-6)
    assert math.isclose(res["cd_induced"], 0.0, abs_tol=1e-9)
    assert math.isclose(res["cd_total"], res["cd0"] if "cd0" in res else 0.015, rel_tol=1e-6)


def test_airfoil_cambered_naca2412_and_finite_wing():
    res = calculate_airfoil_wing(
        naca_code="2412",
        alpha_deg=5.0,
        aspect_ratio=8.0,
        oswald_e=0.85,
        cd0=0.015,
        velocity_m_s=60.0,
        wing_area_m2=16.0,
        altitude_m=0.0,
    )
    assert res["alpha_l0_deg"] < 0.0
    assert res["cl_3d"] < res["cl_2d"]
    assert res["cd_induced"] > 0.0
    assert res["cd_total"] > res["cd_induced"]
    assert res["lift_kN"] > 0.0
    assert res["drag_kN"] > 0.0
    assert math.isclose(res["l_over_d"], res["cl_3d"] / res["cd_total"], rel_tol=1e-6)


def test_airfoil_polar_curve():
    curve = generate_airfoil_polar_curve(naca_code="2412", alpha_min_deg=-4.0, alpha_max_deg=12.0, points=17)
    assert len(curve["alpha_deg"]) == 17
    assert len(curve["cl_3d"]) == 17
    assert curve["cl_3d"][-1] > curve["cl_3d"][0]
    assert curve["cd_total"][-1] > curve["cd_total"][0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"naca_code": "0000"},
        {"naca_code": "24"},
        {"naca_code": "ABCD"},
        {"alpha_deg": 25.0},
        {"aspect_ratio": 0.0},
        {"oswald_e": 1.2},
        {"cd0": -0.01},
        {"velocity_m_s": 0.0},
        {"wing_area_m2": -5.0},
        {"altitude_m": 90000.0},
    ],
)
def test_airfoil_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        calculate_airfoil_wing(**kwargs)


def test_airfoil_api_endpoints():
    r = client.get("/api/v1/airfoil?naca_code=2412&alpha_deg=5.0&aspect_ratio=8.0")
    assert r.status_code == 200
    d = r.json()
    assert d["lift_kN"] > 0.0 and d["l_over_d"] > 0.0

    rc = client.get("/api/v1/curves/airfoil?naca_code=2412&points=11")
    assert rc.status_code == 200
    assert len(rc.json()["alpha_deg"]) == 11

    bad = client.get("/api/v1/airfoil?naca_code=0000")
    assert bad.status_code == 400