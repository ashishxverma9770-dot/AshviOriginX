from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_api_nozzle_internal_shock():
    res = client.get("/api/v1/nozzle?area_ratio=2.0&pb_over_p0=0.70&gamma=1.4")
    assert res.status_code == 200
    data = res.json()
    assert data["regime"] == "Normal Shock Inside Nozzle"
    assert data["choked"] is True
    assert data["shock_in_nozzle"] is True
    assert data["shock_area_over_at"] is not None


def test_api_nozzle_under_expanded():
    res = client.get("/api/v1/nozzle?area_ratio=2.0&pb_over_p0=0.04&gamma=1.4")
    assert res.status_code == 200
    data = res.json()
    assert "Under-Expanded" in data["regime"]
    assert data["choked"] is True
    assert data["shock_in_nozzle"] is False


def test_api_nozzle_invalid_input_returns_400():
    res = client.get("/api/v1/nozzle?area_ratio=0.5&pb_over_p0=0.5&gamma=1.4")
    assert res.status_code == 400
    assert "detail" in res.json()


def test_api_nozzle_curve_ok():
    res = client.get("/api/v1/curves/nozzle?area_ratio=2.0&pb_over_p0=0.70&gamma=1.4&points=61")
    assert res.status_code == 200
    data = res.json()
    assert len(data["x_norm"]) >= 61
    assert len(data["mach"]) == len(data["x_norm"])
    assert data["x_shock"] is not None


def test_api_nozzle_curve_invalid_points_returns_400():
    res = client.get("/api/v1/curves/nozzle?area_ratio=2.0&pb_over_p0=0.70&points=5")
    assert res.status_code == 400
    assert "detail" in res.json()