from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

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
from engineering.nozzle import calculate_cd_nozzle, generate_cd_nozzle_curve
from engineering.oblique_shock import calculate_oblique_shock
from engineering.prandtl_meyer import calculate_prandtl_meyer
from engineering.rayleigh import calculate_rayleigh_flow

app = FastAPI(title="AshviOriginX", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_INDEX = BASE_DIR / "frontend" / "index.html"


@app.get("/")
def serve_frontend():
    return FileResponse(FRONTEND_INDEX)


@app.get("/api/v1/health")
def health_check():
    return {
        "project": "AshviOriginX",
        "version": "0.1.0",
        "status": "online",
    }


@app.get("/api/v1/atmosphere")
def get_atmosphere(altitude: float, unit: str = "m"):
    unit_norm = unit.strip().lower()
    if unit_norm == "m":
        altitude_m = altitude
    elif unit_norm == "ft":
        altitude_m = altitude * 0.3048
    else:
        raise HTTPException(status_code=400, detail="Unit must be 'm' or 'ft'.")
    try:
        res = dict(calculate_isa_1976(altitude_m))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    res["input_altitude"] = altitude
    res["input_unit"] = unit_norm
    res.setdefault("altitude_geometric_ft", res["altitude_geometric_m"] / 0.3048)
    res.setdefault("temperature_R", res["temperature_K"] * 1.8)
    res.setdefault("pressure_psi", res["pressure_Pa"] / 6894.757293168)
    res.setdefault("speed_of_sound_ft_s", res["speed_of_sound_m_s"] / 0.3048)
    if "density_kg_m3" in res:
        res.setdefault("density_slug_ft3", res["density_kg_m3"] / 515.3788184)
    return res


@app.get("/api/v1/isentropic")
def get_isentropic(mach: float = 2.0, gamma: float = 1.4):
    try:
        return calculate_isentropic_flow(mach=mach, gamma=gamma)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/normal-shock")
def get_normal_shock(mach1: float = 2.0, gamma: float = 1.4):
    try:
        return calculate_normal_shock(mach1=mach1, gamma=gamma)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/oblique-shock")
def get_oblique_shock(mach1: float, theta_deg: float, gamma: float = 1.4):
    try:
        return calculate_oblique_shock(mach1=mach1, theta_deg=theta_deg, gamma=gamma)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/prandtl-meyer")
def get_prandtl_meyer(mach1: float, theta_deg: float, gamma: float = 1.4):
    try:
        return calculate_prandtl_meyer(mach1=mach1, theta_deg=theta_deg, gamma=gamma)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/fanno")
def get_fanno(mach: float, gamma: float = 1.4, fld_duct: Optional[float] = None):
    try:
        return calculate_fanno_flow(mach=mach, gamma=gamma, fld_duct=fld_duct)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/rayleigh")
def get_rayleigh(mach: float, gamma: float = 1.4, t02_over_t01: Optional[float] = None):
    try:
        return calculate_rayleigh_flow(mach=mach, gamma=gamma, t02_over_t01=t02_over_t01)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/nozzle")
def get_cd_nozzle(area_ratio: float, pb_over_p0: float, gamma: float = 1.4):
    try:
        return calculate_cd_nozzle(area_ratio=area_ratio, pb_over_p0=pb_over_p0, gamma=gamma)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/curves/atmosphere")
def get_atmosphere_curve(max_alt_m: float = 86000.0, points: int = 87):
    try:
        return generate_atmosphere_curve(max_alt_m=max_alt_m, points=points)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/curves/isentropic")
def get_isentropic_curve(gamma: float = 1.4, max_mach: float = 5.0, points: int = 101):
    try:
        return generate_isentropic_curve(gamma=gamma, max_mach=max_mach, points=points)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/curves/normal-shock")
def get_normal_shock_curve(gamma: float = 1.4, max_mach1: float = 5.0, points: int = 81):
    try:
        return generate_normal_shock_curve(gamma=gamma, max_mach1=max_mach1, points=points)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/curves/oblique-polar")
def get_oblique_polar_curve(mach1: float = 2.0, gamma: float = 1.4, points: int = 121):
    try:
        return generate_oblique_polar_curve(mach1=mach1, gamma=gamma, points=points)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/curves/prandtl-meyer")
def get_prandtl_meyer_curve(
    mach1: float = 2.0,
    gamma: float = 1.4,
    max_theta_deg: Optional[float] = None,
    points: int = 101,
):
    try:
        return generate_prandtl_meyer_curve(
            mach1=mach1,
            gamma=gamma,
            max_theta_deg=max_theta_deg,
            points=points,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/curves/fanno")
def get_fanno_curve(
    gamma: float = 1.4,
    min_mach: float = 0.1,
    max_mach: float = 5.0,
    points: int = 101,
):
    try:
        return generate_fanno_curve(
            gamma=gamma,
            min_mach=min_mach,
            max_mach=max_mach,
            points=points,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/curves/rayleigh")
def get_rayleigh_curve(
    gamma: float = 1.4,
    min_mach: float = 0.1,
    max_mach: float = 5.0,
    points: int = 101,
):
    try:
        return generate_rayleigh_curve(
            gamma=gamma,
            min_mach=min_mach,
            max_mach=max_mach,
            points=points,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/curves/nozzle")
def get_cd_nozzle_curve(
    area_ratio: float,
    pb_over_p0: float,
    gamma: float = 1.4,
    points: int = 101,
):
    try:
        return generate_cd_nozzle_curve(
            area_ratio=area_ratio,
            pb_over_p0=pb_over_p0,
            gamma=gamma,
            points=points,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

from typing import Optional as _RocketOpt
from fastapi import HTTPException as _RocketHTTPException
from engineering.rocket import calculate_rocket_propulsion, generate_rocket_altitude_curve


@app.get('/api/v1/rocket')
def api_rocket(pc_mpa: float = 7.0, tc_k: float = 3500.0, throat_area_m2: float = 0.05, area_ratio: float = 15.0, gamma: float = 1.2, molar_mass_g_mol: float = 22.0, altitude_m: float = 0.0, pa_pa: _RocketOpt[float] = None):
    try:
        return calculate_rocket_propulsion(pc_mpa=pc_mpa, tc_k=tc_k, throat_area_m2=throat_area_m2, area_ratio=area_ratio, gamma=gamma, molar_mass_g_mol=molar_mass_g_mol, altitude_m=altitude_m, pa_pa=pa_pa)
    except ValueError as exc:
        raise _RocketHTTPException(status_code=400, detail=str(exc))


@app.get('/api/v1/curves/rocket')
def api_curve_rocket(pc_mpa: float = 7.0, tc_k: float = 3500.0, throat_area_m2: float = 0.05, area_ratio: float = 15.0, gamma: float = 1.2, molar_mass_g_mol: float = 22.0, max_alt_m: float = 86000.0, points: int = 87):
    try:
        return generate_rocket_altitude_curve(pc_mpa=pc_mpa, tc_k=tc_k, throat_area_m2=throat_area_m2, area_ratio=area_ratio, gamma=gamma, molar_mass_g_mol=molar_mass_g_mol, max_alt_m=max_alt_m, points=points)
    except ValueError as exc:
        raise _RocketHTTPException(status_code=400, detail=str(exc))



from fastapi import HTTPException as _AirHTTPException
from engineering.airfoil import calculate_airfoil_wing, generate_airfoil_polar_curve


@app.get('/api/v1/airfoil')
def api_airfoil(naca_code: str = '2412', alpha_deg: float = 5.0, aspect_ratio: float = 8.0, oswald_e: float = 0.85, cd0: float = 0.015, velocity_m_s: float = 60.0, wing_area_m2: float = 16.0, altitude_m: float = 0.0):
    try:
        return calculate_airfoil_wing(naca_code=naca_code, alpha_deg=alpha_deg, aspect_ratio=aspect_ratio, oswald_e=oswald_e, cd0=cd0, velocity_m_s=velocity_m_s, wing_area_m2=wing_area_m2, altitude_m=altitude_m)
    except ValueError as exc:
        raise _AirHTTPException(status_code=400, detail=str(exc))


@app.get('/api/v1/curves/airfoil')
def api_curve_airfoil(naca_code: str = '2412', aspect_ratio: float = 8.0, oswald_e: float = 0.85, cd0: float = 0.015, velocity_m_s: float = 60.0, wing_area_m2: float = 16.0, altitude_m: float = 0.0, alpha_min_deg: float = -6.0, alpha_max_deg: float = 14.0, points: int = 41):
    try:
        return generate_airfoil_polar_curve(naca_code=naca_code, aspect_ratio=aspect_ratio, oswald_e=oswald_e, cd0=cd0, velocity_m_s=velocity_m_s, wing_area_m2=wing_area_m2, altitude_m=altitude_m, alpha_min_deg=alpha_min_deg, alpha_max_deg=alpha_max_deg, points=points)
    except ValueError as exc:
        raise _AirHTTPException(status_code=400, detail=str(exc))


# --- Module 11: Aircraft Performance ---
from fastapi import HTTPException as _PerfHTTPException
from engineering.performance import (
    compute_aircraft_performance,
    compute_performance_curves,
)


@app.get("/api/v1/performance")
def get_aircraft_performance(
    mass_kg: float = 1150.0,
    wing_area_m2: float = 16.2,
    aspect_ratio: float = 7.4,
    oswald_e: float = 0.80,
    cd0: float = 0.025,
    cl_max: float = 1.6,
    velocity_m_s: float = 55.0,
    altitude_m: float = 1500.0,
    propulsion_type: str = "prop",
    thrust_avail_n: float = 15000.0,
    power_avail_kw: float = 120.0,
    prop_efficiency: float = 0.80,
    fuel_mass_kg: float = 150.0,
    sfc: float = 0.28,
):
    try:
        return compute_aircraft_performance(
            mass_kg=mass_kg,
            wing_area_m2=wing_area_m2,
            aspect_ratio=aspect_ratio,
            oswald_e=oswald_e,
            cd0=cd0,
            cl_max=cl_max,
            velocity_m_s=velocity_m_s,
            altitude_m=altitude_m,
            propulsion_type=propulsion_type,
            thrust_avail_n=thrust_avail_n,
            power_avail_kw=power_avail_kw,
            prop_efficiency=prop_efficiency,
            fuel_mass_kg=fuel_mass_kg,
            sfc=sfc,
        )
    except ValueError as exc:
        raise _PerfHTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/curves/performance")
def get_aircraft_performance_curves(
    mass_kg: float = 1150.0,
    wing_area_m2: float = 16.2,
    aspect_ratio: float = 7.4,
    oswald_e: float = 0.80,
    cd0: float = 0.025,
    cl_max: float = 1.6,
    velocity_m_s: float = 55.0,
    altitude_m: float = 1500.0,
    propulsion_type: str = "prop",
    thrust_avail_n: float = 15000.0,
    power_avail_kw: float = 120.0,
    prop_efficiency: float = 0.80,
    fuel_mass_kg: float = 150.0,
    sfc: float = 0.28,
    points: int = 80,
):
    try:
        return compute_performance_curves(
            mass_kg=mass_kg,
            wing_area_m2=wing_area_m2,
            aspect_ratio=aspect_ratio,
            oswald_e=oswald_e,
            cd0=cd0,
            cl_max=cl_max,
            velocity_m_s=velocity_m_s,
            altitude_m=altitude_m,
            propulsion_type=propulsion_type,
            thrust_avail_n=thrust_avail_n,
            power_avail_kw=power_avail_kw,
            prop_efficiency=prop_efficiency,
            fuel_mass_kg=fuel_mass_kg,
            sfc=sfc,
            points=points,
        )
    except ValueError as exc:
        raise _PerfHTTPException(status_code=400, detail=str(exc)) from exc


# --- Module 12: Turbofan / Jet Propulsion ---
from fastapi import HTTPException as _JetHTTPException
from engineering.jet_propulsion import (
    compute_jet_propulsion,
    compute_jet_curves,
)


@app.get("/api/v1/jet-propulsion")
def get_jet_propulsion(
    engine_type: str = "turbofan",
    altitude_m: float = 10000.0,
    mach: float = 0.80,
    mass_flow_kg_s: float = 300.0,
    compressor_pressure_ratio: float = 30.0,
    turbine_inlet_temp_k: float = 1550.0,
    bypass_ratio: float = 6.0,
    fan_pressure_ratio: float = 1.65,
    fuel_heating_value_mj_kg: float = 43.0,
    eta_diffuser: float = 0.95,
    eta_compressor: float = 0.88,
    eta_fan: float = 0.89,
    eta_burner: float = 0.98,
    burner_pressure_ratio: float = 0.96,
    eta_turbine: float = 0.90,
    eta_nozzle: float = 0.97,
    eta_mech: float = 0.99,
):
    try:
        return compute_jet_propulsion(
            engine_type=engine_type,
            altitude_m=altitude_m,
            mach=mach,
            mass_flow_kg_s=mass_flow_kg_s,
            compressor_pressure_ratio=compressor_pressure_ratio,
            turbine_inlet_temp_k=turbine_inlet_temp_k,
            bypass_ratio=bypass_ratio,
            fan_pressure_ratio=fan_pressure_ratio,
            fuel_heating_value_mj_kg=fuel_heating_value_mj_kg,
            eta_diffuser=eta_diffuser,
            eta_compressor=eta_compressor,
            eta_fan=eta_fan,
            eta_burner=eta_burner,
            burner_pressure_ratio=burner_pressure_ratio,
            eta_turbine=eta_turbine,
            eta_nozzle=eta_nozzle,
            eta_mech=eta_mech,
        )
    except ValueError as exc:
        raise _JetHTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/curves/jet-propulsion")
def get_jet_propulsion_curves(
    engine_type: str = "turbofan",
    altitude_m: float = 10000.0,
    mach: float = 0.80,
    mass_flow_kg_s: float = 300.0,
    compressor_pressure_ratio: float = 30.0,
    turbine_inlet_temp_k: float = 1550.0,
    bypass_ratio: float = 6.0,
    fan_pressure_ratio: float = 1.65,
    fuel_heating_value_mj_kg: float = 43.0,
    eta_diffuser: float = 0.95,
    eta_compressor: float = 0.88,
    eta_fan: float = 0.89,
    eta_burner: float = 0.98,
    burner_pressure_ratio: float = 0.96,
    eta_turbine: float = 0.90,
    eta_nozzle: float = 0.97,
    eta_mech: float = 0.99,
    points: int = 40,
):
    try:
        return compute_jet_curves(
            engine_type=engine_type,
            altitude_m=altitude_m,
            mach=mach,
            mass_flow_kg_s=mass_flow_kg_s,
            compressor_pressure_ratio=compressor_pressure_ratio,
            turbine_inlet_temp_k=turbine_inlet_temp_k,
            bypass_ratio=bypass_ratio,
            fan_pressure_ratio=fan_pressure_ratio,
            fuel_heating_value_mj_kg=fuel_heating_value_mj_kg,
            eta_diffuser=eta_diffuser,
            eta_compressor=eta_compressor,
            eta_fan=eta_fan,
            eta_burner=eta_burner,
            burner_pressure_ratio=burner_pressure_ratio,
            eta_turbine=eta_turbine,
            eta_nozzle=eta_nozzle,
            eta_mech=eta_mech,
            points=points,
        )
    except ValueError as exc:
        raise _JetHTTPException(status_code=400, detail=str(exc)) from exc


# --- Module 13: Aircraft Stability & Control ---
from fastapi import HTTPException as _StabilityHTTPException
from engineering.stability import (
    compute_longitudinal_stability,
    compute_stability_curves,
)


@app.get("/api/v1/stability")
def get_longitudinal_stability(
    x_cg_mac: float = 0.28,
    x_ac_wb_mac: float = 0.25,
    cl_alpha_wb_per_rad: float = 4.8,
    cl_alpha_t_per_rad: float = 3.5,
    tail_volume_ratio: float = 0.55,
    tail_area_ratio: float = 0.20,
    tail_efficiency: float = 0.90,
    downwash_gradient: float = 0.35,
    downwash_zero_deg: float = 0.0,
    cm_ac_wb: float = -0.05,
    tail_incidence_deg: float = -2.5,
    elevator_effectiveness: float = 0.50,
    target_cl: float = 0.45,
):
    try:
        return compute_longitudinal_stability(
            x_cg_mac=x_cg_mac,
            x_ac_wb_mac=x_ac_wb_mac,
            cl_alpha_wb_per_rad=cl_alpha_wb_per_rad,
            cl_alpha_t_per_rad=cl_alpha_t_per_rad,
            tail_volume_ratio=tail_volume_ratio,
            tail_area_ratio=tail_area_ratio,
            tail_efficiency=tail_efficiency,
            downwash_gradient=downwash_gradient,
            downwash_zero_deg=downwash_zero_deg,
            cm_ac_wb=cm_ac_wb,
            tail_incidence_deg=tail_incidence_deg,
            elevator_effectiveness=elevator_effectiveness,
            target_cl=target_cl,
        )
    except ValueError as exc:
        raise _StabilityHTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v1/curves/stability")
def get_stability_curves(
    x_cg_mac: float = 0.28,
    x_ac_wb_mac: float = 0.25,
    cl_alpha_wb_per_rad: float = 4.8,
    cl_alpha_t_per_rad: float = 3.5,
    tail_volume_ratio: float = 0.55,
    tail_area_ratio: float = 0.20,
    tail_efficiency: float = 0.90,
    downwash_gradient: float = 0.35,
    downwash_zero_deg: float = 0.0,
    cm_ac_wb: float = -0.05,
    tail_incidence_deg: float = -2.5,
    elevator_effectiveness: float = 0.50,
    target_cl: float = 0.45,
    points: int = 41,
):
    try:
        return compute_stability_curves(
            x_cg_mac=x_cg_mac,
            x_ac_wb_mac=x_ac_wb_mac,
            cl_alpha_wb_per_rad=cl_alpha_wb_per_rad,
            cl_alpha_t_per_rad=cl_alpha_t_per_rad,
            tail_volume_ratio=tail_volume_ratio,
            tail_area_ratio=tail_area_ratio,
            tail_efficiency=tail_efficiency,
            downwash_gradient=downwash_gradient,
            downwash_zero_deg=downwash_zero_deg,
            cm_ac_wb=cm_ac_wb,
            tail_incidence_deg=tail_incidence_deg,
            elevator_effectiveness=elevator_effectiveness,
            target_cl=target_cl,
            points=points,
        )
    except ValueError as exc:
        raise _StabilityHTTPException(status_code=400, detail=str(exc)) from exc

