import math
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from engineering.atmosphere import calculate_isa_1976

client = TestClient(app)


def test_health_endpoint():
    res = client.get("/api/v1/health")
    assert res.status_code == 200
    data = res.json()
    assert data["project"] == "AshviOriginX"
    assert data["version"] == "0.1.0"
    assert data["status"] == "online"


def test_frontend_index_serving():
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]
    html = res.text
    assert "AshviOriginX" in html
    for tab_id in (
        "tab-btn-isa",
        "tab-btn-iso",
        "tab-btn-ns",
        "tab-btn-obq",
        "tab-btn-pm",
        "tab-btn-fanno",
        "tab-btn-rayleigh",
    ):
        assert tab_id in html


def test_atmosphere_endpoint_si_and_imperial():
    res_si = client.get("/api/v1/atmosphere?altitude=0&unit=m")
    assert res_si.status_code == 200
    si = res_si.json()
    assert si["input_altitude"] == 0.0
    assert si["input_unit"] == "m"
    assert si["temperature_K"] == pytest.approx(288.15, abs=1e-2)
    assert si["pressure_Pa"] == pytest.approx(101325.0, abs=1.0)
    assert si["temperature_R"] == pytest.approx(518.67, abs=0.1)
    assert si["pressure_psi"] == pytest.approx(14.696, abs=0.01)

    res_imp = client.get("/api/v1/atmosphere?altitude=35000&unit=ft")
    assert res_imp.status_code == 200
    imp = res_imp.json()
    expected = calculate_isa_1976(35000.0 * 0.3048)
    assert imp["input_altitude"] == 35000.0
    assert imp["input_unit"] == "ft"
    assert imp["altitude_geometric_m"] == pytest.approx(
        expected["altitude_geometric_m"], rel=1e-5
    )
    assert imp["altitude_geometric_ft"] == pytest.approx(35000.0, abs=0.1)
    assert imp["temperature_K"] == pytest.approx(expected["temperature_K"], rel=1e-6)
    assert imp["pressure_Pa"] == pytest.approx(expected["pressure_Pa"], rel=1e-6)
    assert imp["speed_of_sound_ft_s"] == pytest.approx(
        expected["speed_of_sound_m_s"] / 0.3048, rel=1e-4
    )


def test_isentropic_endpoint():
    res0 = client.get("/api/v1/isentropic?mach=0&gamma=1.4")
    assert res0.status_code == 200
    d0 = res0.json()
    assert d0["t_over_t0"] == pytest.approx(1.0, abs=1e-6)
    assert d0["area_ratio_A_over_Astar"] is None
    assert d0["mach_angle_deg"] is None
    assert d0["prandtl_meyer_deg"] is None

    res2 = client.get("/api/v1/isentropic?mach=2.0&gamma=1.4")
    assert res2.status_code == 200
    d2 = res2.json()
    assert d2["t_over_t0"] == pytest.approx(1.0 / 1.8, rel=1e-4)
    assert d2["p_over_p0"] == pytest.approx((1.0 / 1.8) ** 3.5, rel=1e-4)
    assert d2["mach_angle_deg"] == pytest.approx(30.0, abs=1e-3)
    assert d2["prandtl_meyer_deg"] == pytest.approx(26.3798, abs=1e-2)


def test_normal_shock_endpoint():
    res = client.get("/api/v1/normal-shock?mach1=2.0&gamma=1.4")
    assert res.status_code == 200
    d = res.json()
    assert d["mach2"] == pytest.approx(1.0 / math.sqrt(3.0), rel=1e-4)
    assert d["p2_over_p1"] == pytest.approx(4.5, rel=1e-4)
    assert d["rho2_over_rho1"] == pytest.approx(8.0 / 3.0, rel=1e-4)
    assert d["t2_over_t1"] == pytest.approx(1.6875, rel=1e-4)
    assert d["t02_over_t01"] == pytest.approx(1.0, abs=1e-9)
    assert d["p02_over_p01"] == pytest.approx(
        ((8.0 / 3.0) ** 3.5) * (4.5 ** -2.5), rel=1e-4
    )
    assert d["entropy_rise_ds_over_r"] > 0.0


def test_oblique_shock_endpoint_attached_and_detached():
    res_att = client.get("/api/v1/oblique-shock?mach1=2.0&theta_deg=10&gamma=1.4")
    assert res_att.status_code == 200
    att = res_att.json()
    assert att["attached"] is True
    assert att["is_max_deflection"] is False
    assert att["theta_max_deg"] == pytest.approx(22.97, abs=0.03)
    assert att["mach_angle_deg"] == pytest.approx(30.0, abs=1e-3)
    assert att["weak_solution"] is not None
    assert att["strong_solution"] is not None
    assert att["weak_solution"]["beta_deg"] < att["strong_solution"]["beta_deg"]
    assert att["weak_solution"]["mach2"] > att["strong_solution"]["mach2"]

    res_det = client.get("/api/v1/oblique-shock?mach1=2.0&theta_deg=25&gamma=1.4")
    assert res_det.status_code == 200
    det = res_det.json()
    assert det["attached"] is False
    assert det["weak_solution"] is None
    assert det["strong_solution"] is None
    assert det["message"]


def test_prandtl_meyer_endpoint_valid_and_vacuum_limit():
    res_ok = client.get("/api/v1/prandtl-meyer?mach1=2.0&theta_deg=10&gamma=1.4")
    assert res_ok.status_code == 200
    ok = res_ok.json()
    assert ok["within_limit"] is True
    assert ok["mu1_deg"] == pytest.approx(30.0, abs=1e-3)
    assert ok["mach2"] == pytest.approx(2.385, abs=0.005)
    assert ok["p02_over_p01"] == 1.0
    assert ok["t02_over_t01"] == 1.0
    assert ok["entropy_rise_ds_over_r"] == 0.0

    res_vac = client.get("/api/v1/prandtl-meyer?mach1=2.0&theta_deg=110&gamma=1.4")
    assert res_vac.status_code == 200
    vac = res_vac.json()
    assert vac["within_limit"] is False
    assert vac["mach2"] is None
    assert "vacuum" in vac["message"].lower()


def test_fanno_endpoint_ref_and_duct_analysis():
    res_ref = client.get("/api/v1/fanno?mach=0.3&gamma=1.4")
    assert res_ref.status_code == 200
    ref = res_ref.json()
    assert ref["duct_analysis"] is None
    assert ref["fld_star"] == pytest.approx(5.2993, abs=1e-3)

    res_exit = client.get("/api/v1/fanno?mach=0.3&gamma=1.4&fld_duct=2.0")
    assert res_exit.status_code == 200
    da = res_exit.json()["duct_analysis"]
    assert da["choked"] is False
    assert 0.3 < da["mach2"] < 1.0
    assert da["entropy_rise_ds_over_r"] > 0.0

    res_choke = client.get("/api/v1/fanno?mach=0.3&gamma=1.4&fld_duct=6.0")
    assert res_choke.status_code == 200
    ch = res_choke.json()["duct_analysis"]
    assert ch["choked"] is True
    assert ch["mach2"] is None


def test_rayleigh_endpoint_ref_heat_and_limits():
    res_ref = client.get("/api/v1/rayleigh?mach=0.3&gamma=1.4")
    assert res_ref.status_code == 200
    ref = res_ref.json()
    assert ref["heat_analysis"] is None
    assert ref["t0_over_t0star"] == pytest.approx(0.3469, abs=1e-3)
    assert ref["impulse_over_istar"] == 1.0

    res_heat = client.get("/api/v1/rayleigh?mach=0.3&gamma=1.4&t02_over_t01=1.5")
    assert res_heat.status_code == 200
    ha = res_heat.json()["heat_analysis"]
    assert ha["choked"] is False
    assert ha["cooling_limit_exceeded"] is False
    assert 0.3 < ha["mach2"] < 1.0
    assert ha["entropy_change_ds_over_r"] > 0.0

    res_choke = client.get("/api/v1/rayleigh?mach=0.3&gamma=1.4&t02_over_t01=3.2")
    assert res_choke.status_code == 200
    ch = res_choke.json()["heat_analysis"]
    assert ch["choked"] is True
    assert ch["mach2"] is None

    res_cool = client.get("/api/v1/rayleigh?mach=2.0&gamma=1.4&t02_over_t01=0.6")
    assert res_cool.status_code == 200
    co = res_cool.json()["heat_analysis"]
    assert co["cooling_limit_exceeded"] is True
    assert co["mach2"] is None


def test_curve_atmosphere_endpoint():
    res = client.get("/api/v1/curves/atmosphere?max_alt_m=86000&points=87")
    assert res.status_code == 200
    d = res.json()
    assert len(d["altitude_m"]) == 87
    assert d["altitude_m"][0] == 0.0
    assert d["altitude_m"][-1] == 86000.0


def test_curve_isentropic_endpoint():
    res = client.get("/api/v1/curves/isentropic?gamma=1.4&max_mach=5&points=101")
    assert res.status_code == 200
    d = res.json()
    assert len(d["mach"]) == 101
    assert 1.0 in d["mach"]


def test_curve_normal_shock_endpoint():
    res = client.get("/api/v1/curves/normal-shock?gamma=1.4&max_mach1=5&points=81")
    assert res.status_code == 200
    d = res.json()
    assert len(d["mach1"]) == 81
    assert d["mach1"][0] == 1.0


def test_curve_oblique_polar_endpoint():
    res = client.get("/api/v1/curves/oblique-polar?mach1=2.0&gamma=1.4&points=121")
    assert res.status_code == 200
    d = res.json()
    assert "max" in d["branch"]
    assert d["theta_max_deg"] == pytest.approx(22.97, abs=0.03)


def test_curve_prandtl_meyer_endpoint():
    res_def = client.get("/api/v1/curves/prandtl-meyer?mach1=2.0&gamma=1.4&points=101")
    assert res_def.status_code == 200
    d_def = res_def.json()
    assert len(d_def["theta_deg"]) == 101
    assert d_def["max_theta_deg"] == pytest.approx(60.0, abs=1e-4)

    res_custom = client.get(
        "/api/v1/curves/prandtl-meyer?mach1=2.0&gamma=1.4&max_theta_deg=30&points=51"
    )
    assert res_custom.status_code == 200
    assert res_custom.json()["max_theta_deg"] == pytest.approx(30.0, abs=1e-4)


def test_curve_fanno_endpoint():
    res = client.get("/api/v1/curves/fanno?gamma=1.4&min_mach=0.1&max_mach=5&points=101")
    assert res.status_code == 200
    d = res.json()
    assert len(d["mach"]) == 102
    assert 1.0 in d["mach"]


def test_curve_rayleigh_endpoint():
    res = client.get(
        "/api/v1/curves/rayleigh?gamma=1.4&min_mach=0.1&max_mach=5&points=101"
    )
    assert res.status_code == 200
    d = res.json()
    assert len(d["mach"]) == 103
    assert 1.0 in d["mach"]
    assert d["t_max_mach"] in d["mach"]


@pytest.mark.parametrize(
    "url",
    [
        "/api/v1/atmosphere?altitude=-10",
        "/api/v1/atmosphere?altitude=90000",
        "/api/v1/isentropic?mach=-0.1",
        "/api/v1/isentropic?mach=51",
        "/api/v1/isentropic?gamma=1.0",
        "/api/v1/normal-shock?mach1=0.9",
        "/api/v1/normal-shock?gamma=2.2",
        "/api/v1/oblique-shock?mach1=0.8&theta_deg=10",
        "/api/v1/oblique-shock?mach1=2.0&theta_deg=90",
        "/api/v1/prandtl-meyer?mach1=0.9&theta_deg=10",
        "/api/v1/prandtl-meyer?mach1=2.0&theta_deg=360",
        "/api/v1/fanno?mach=0.0",
        "/api/v1/fanno?mach=0.3&fld_duct=-0.5",
        "/api/v1/rayleigh?mach=0.0",
        "/api/v1/rayleigh?mach=0.3&t02_over_t01=0.0",
        "/api/v1/curves/atmosphere?max_alt_m=90000",
        "/api/v1/curves/atmosphere?points=5",
        "/api/v1/curves/isentropic?max_mach=0.2",
        "/api/v1/curves/normal-shock?max_mach1=1.0",
        "/api/v1/curves/oblique-polar?mach1=0.5",
        "/api/v1/curves/prandtl-meyer?mach1=2.0&max_theta_deg=120",
        "/api/v1/curves/fanno?min_mach=3.0&max_mach=2.0",
        "/api/v1/curves/rayleigh?min_mach=3.0&max_mach=2.0",
    ],
)
def test_api_domain_validation_returns_400(url):
    res = client.get(url)
    assert res.status_code == 400
    assert "detail" in res.json()


@pytest.mark.parametrize(
    "url",
    [
        "/api/v1/atmosphere?unit=km",
        "/api/v1/atmosphere?altitude=abc",
        "/api/v1/isentropic?mach=invalid",
        "/api/v1/fanno?fld_duct=abc",
        "/api/v1/rayleigh?t02_over_t01=abc",
        "/api/v1/curves/fanno?points=abc",
    ],
)
def test_api_query_schema_validation_returns_422(url):
    res = client.get(url)
    assert res.status_code == 422

def test_frontend_has_nozzle_tab():
    res = client.get('/')
    assert res.status_code == 200
    assert 'tab-btn-nozzle' in res.text
    assert 'panel-nozzle' in res.text


def test_nozzle_endpoint_regimes():
    r_sub = client.get('/api/v1/nozzle?area_ratio=2.0&pb_over_p0=0.97&gamma=1.4')
    assert r_sub.status_code == 200
    assert r_sub.json()['shock_in_nozzle'] is False
    r_shk = client.get('/api/v1/nozzle?area_ratio=2.0&pb_over_p0=0.70&gamma=1.4')
    assert r_shk.status_code == 200
    shk = r_shk.json()
    assert shk['shock_in_nozzle'] is True
    assert shk['shock_m1'] > 1.0 and shk['shock_m2'] < 1.0
    r_des = client.get('/api/v1/nozzle?area_ratio=2.0&pb_over_p0=0.0939&gamma=1.4')
    assert r_des.status_code == 200
    assert r_des.json()['shock_in_nozzle'] is False


def test_curve_nozzle_endpoint():
    res = client.get('/api/v1/curves/nozzle?area_ratio=2.0&pb_over_p0=0.70&gamma=1.4&points=51')
    assert res.status_code == 200
    d = res.json()
    assert len(d['x_norm']) >= 50
    assert len(d['mach']) == len(d['x_norm'])
    assert len(d['p_over_p0']) == len(d['x_norm'])


def test_nozzle_validation_returns_400():
    bad = [
        '/api/v1/nozzle?area_ratio=0.5&pb_over_p0=0.7',
        '/api/v1/nozzle?area_ratio=2.0&pb_over_p0=-0.1',
        '/api/v1/nozzle?area_ratio=2.0&pb_over_p0=1.2',
        '/api/v1/nozzle?area_ratio=2.0&pb_over_p0=0.7&gamma=1.0',
        '/api/v1/curves/nozzle?area_ratio=0.5&pb_over_p0=0.7',
    ]
    for u in bad:
        assert client.get(u).status_code == 400
