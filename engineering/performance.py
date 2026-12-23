"""
Aircraft Performance Analysis Module (Anderson — Introduction to Flight).

Computes steady level flight aerodynamics, thrust/power required & available,
rate of climb, climb angle, stall speed, optimum speeds (V_md, V_mp, V_mr),
and Breguet range & endurance for both propeller and jet aircraft.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

G0 = 9.80665          # Standard gravity (m/s^2)
R_AIR = 287.05287     # Specific gas constant for dry air (J/(kg*K))
GAMMA_AIR = 1.4       # Ratio of specific heats for air
R_EARTH = 6356766.0   # Mean Earth radius for geopotential altitude (m)

# ISA 1976 base layers: (h_b [m], T_b [K], lapse [K/m], P_b [Pa])
_ISA_LAYERS = [
    (0.0,     288.15, -0.0065, 101325.0),
    (11000.0, 216.65,  0.0000,  22632.06397346291),
    (20000.0, 216.65,  0.0010,   5474.8886696777745),
    (32000.0, 228.65,  0.0028,    868.0186847552279),
    (47000.0, 270.65,  0.0000,    110.90630555496608),
    (51000.0, 270.65, -0.0028,     66.93887311868734),
    (71000.0, 214.65, -0.0020,      3.956420428040732),
]


def isa_atmosphere(altitude_m: float) -> Dict[str, float]:
    """Return ISA 1976 temperature (K), pressure (Pa), density (kg/m^3), and speed of sound (m/s)."""
    if altitude_m < 0.0 or altitude_m > 86000.0:
        raise ValueError("altitude_m must be between 0 and 86000 m.")

    h_geop = (R_EARTH * altitude_m) / (R_EARTH + altitude_m)
    layer = _ISA_LAYERS[0]
    for entry in _ISA_LAYERS:
        if h_geop >= entry[0]:
            layer = entry
        else:
            break

    h_b, t_b, lapse, p_b = layer
    dh = h_geop - h_b
    temp_k = t_b + lapse * dh

    if abs(lapse) < 1e-12:
        pressure_pa = p_b * math.exp(-G0 * dh / (R_AIR * t_b))
    else:
        pressure_pa = p_b * (temp_k / t_b) ** (-G0 / (R_AIR * lapse))

    density = pressure_pa / (R_AIR * temp_k)
    sound_speed = math.sqrt(GAMMA_AIR * R_AIR * temp_k)
    return {
        "temperature_k": temp_k,
        "pressure_pa": pressure_pa,
        "density_kg_m3": density,
        "speed_of_sound_m_s": sound_speed,
    }


def _validate_inputs(
    mass_kg: float,
    wing_area_m2: float,
    aspect_ratio: float,
    oswald_e: float,
    cd0: float,
    cl_max: float,
    velocity_m_s: float,
    altitude_m: float,
    propulsion_type: str,
    thrust_avail_n: float,
    power_avail_kw: float,
    prop_efficiency: float,
    fuel_mass_kg: float,
    sfc: float,
) -> str:
    ptype = propulsion_type.strip().lower()
    if ptype not in ("prop", "jet"):
        raise ValueError("propulsion_type must be 'prop' or 'jet'.")
    if mass_kg <= 0.0:
        raise ValueError("mass_kg must be greater than 0.")
    if wing_area_m2 <= 0.0:
        raise ValueError("wing_area_m2 must be greater than 0.")
    if aspect_ratio <= 0.0:
        raise ValueError("aspect_ratio must be greater than 0.")
    if not (0.0 < oswald_e <= 1.0):
        raise ValueError("oswald_e must be in (0, 1.0].")
    if cd0 <= 0.0:
        raise ValueError("cd0 must be greater than 0.")
    if cl_max <= 0.0:
        raise ValueError("cl_max must be greater than 0.")
    if velocity_m_s <= 0.0:
        raise ValueError("velocity_m_s must be greater than 0.")
    if not (0.0 <= altitude_m <= 86000.0):
        raise ValueError("altitude_m must be between 0 and 86000 m.")
    if ptype == "jet" and thrust_avail_n <= 0.0:
        raise ValueError("thrust_avail_n must be greater than 0 for jet aircraft.")
    if ptype == "prop" and power_avail_kw <= 0.0:
        raise ValueError("power_avail_kw must be greater than 0 for propeller aircraft.")
    if not (0.0 < prop_efficiency <= 1.0):
        raise ValueError("prop_efficiency must be in (0, 1.0].")
    if not (0.0 < fuel_mass_kg < mass_kg):
        raise ValueError("fuel_mass_kg must be greater than 0 and less than mass_kg.")
    if sfc <= 0.0:
        raise ValueError("sfc must be greater than 0.")
    return ptype


def compute_aircraft_performance(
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
) -> Dict[str, Any]:
    """
    Compute steady-level performance, climb capability, and Breguet range/endurance.

    SFC units:
      - prop: BSFC in kg / (kW * hr)  (typical piston: 0.25 - 0.35)
      - jet:  TSFC in 1 / hr          (N fuel / (N thrust * hr), typical turbofan: 0.50 - 0.85)
    """
    ptype = _validate_inputs(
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

    atm = isa_atmosphere(altitude_m)
    rho = atm["density_kg_m3"]
    a_sound = atm["speed_of_sound_m_s"]

    weight_n = mass_kg * G0
    wing_loading = weight_n / wing_area_m2
    k_factor = 1.0 / (math.pi * oswald_e * aspect_ratio)

    # Dynamic pressure & flight state
    q_pa = 0.5 * rho * velocity_m_s * velocity_m_s
    mach = velocity_m_s / a_sound

    cl = weight_n / (q_pa * wing_area_m2)
    cd_induced = k_factor * cl * cl
    cd_total = cd0 + cd_induced
    l_over_d = cl / cd_total

    # Characteristic speeds
    v_stall = math.sqrt((2.0 * weight_n) / (rho * wing_area_m2 * cl_max))
    cl_md = math.sqrt(cd0 / k_factor)
    ld_max = 1.0 / (2.0 * math.sqrt(cd0 * k_factor))
    v_min_drag = math.sqrt((2.0 * weight_n) / (rho * wing_area_m2 * cl_md))

    cl_mp = math.sqrt(3.0 * cd0 / k_factor)
    v_min_power = math.sqrt((2.0 * weight_n) / (rho * wing_area_m2 * cl_mp))

    cl_mr_jet = math.sqrt(cd0 / (3.0 * k_factor))
    v_max_range_jet = math.sqrt((2.0 * weight_n) / (rho * wing_area_m2 * cl_mr_jet))

    # Thrust & Power required
    thrust_req_n = q_pa * wing_area_m2 * cd_total
    power_req_w = thrust_req_n * velocity_m_s

    # Thrust & Power available
    if ptype == "jet":
        t_avail_n = thrust_avail_n
        p_avail_w = t_avail_n * velocity_m_s
    else:
        p_avail_w = prop_efficiency * (power_avail_kw * 1000.0)
        t_avail_n = p_avail_w / velocity_m_s

    excess_power_w = p_avail_w - power_req_w
    rc_m_s = excess_power_w / weight_n
    rc_fpm = rc_m_s * 196.8503937

    sin_theta = max(-1.0, min(1.0, (t_avail_n - thrust_req_n) / weight_n))
    climb_angle_deg = math.degrees(math.asin(sin_theta))

    # Breguet Range & Endurance
    w0_over_w1 = mass_kg / (mass_kg - fuel_mass_kg)
    ln_w = math.log(w0_over_w1)

    if ptype == "jet":
        # sfc is TSFC in 1/hr -> c_t in 1/s
        c_t = sfc / 3600.0
        endurance_hr = (1.0 / sfc) * l_over_d * ln_w
        range_km = (velocity_m_s / c_t) * l_over_d * ln_w / 1000.0
        max_endurance_hr = (1.0 / sfc) * ld_max * ln_w
        cd_mr_jet = cd0 + k_factor * cl_mr_jet * cl_mr_jet
        max_range_km = (v_max_range_jet / c_t) * (cl_mr_jet / cd_mr_jet) * ln_w / 1000.0
        sfc_label = "TSFC (1/hr)"
    else:
        # sfc is BSFC in kg/(kW*hr) -> c_p in N/(W*s) = 1/m
        c_p = (sfc * G0) / 3_600_000.0
        range_m = (prop_efficiency / c_p) * l_over_d * ln_w
        range_km = range_m / 1000.0
        endurance_hr = (range_m / velocity_m_s) / 3600.0

        max_range_km = ((prop_efficiency / c_p) * ld_max * ln_w) / 1000.0
        cd_mp = cd0 + k_factor * cl_mp * cl_mp
        max_endurance_hr = (((prop_efficiency / c_p) * (cl_mp / cd_mp) * ln_w) / v_min_power) / 3600.0
        sfc_label = "BSFC (kg/(kW*hr))"

    is_stalled = velocity_m_s < v_stall
    if is_stalled:
        regime_note = (
            f"STALL WARNING: Airspeed ({velocity_m_s:.1f} m/s) is below stall speed "
            f"V_stall = {v_stall:.1f} m/s."
        )
    elif rc_m_s < 0.0:
        regime_note = (
            f"Negative excess power (R/C = {rc_m_s:.2f} m/s): aircraft cannot maintain level "
            f"flight at {velocity_m_s:.1f} m/s and {altitude_m:.0f} m."
        )
    else:
        regime_note = (
            f"{ptype.upper()} steady flight: L/D = {l_over_d:.2f} (max {ld_max:.2f}), "
            f"R/C = {rc_m_s:.2f} m/s, Range = {range_km:.1f} km."
        )

    return {
        "propulsion_type": ptype,
        "mass_kg": mass_kg,
        "weight_n": weight_n,
        "wing_area_m2": wing_area_m2,
        "wing_loading_n_m2": wing_loading,
        "altitude_m": altitude_m,
        "density_kg_m3": rho,
        "velocity_m_s": velocity_m_s,
        "mach": mach,
        "dynamic_pressure_pa": q_pa,
        "cl": cl,
        "cd_induced": cd_induced,
        "cd_total": cd_total,
        "l_over_d": l_over_d,
        "ld_max": ld_max,
        "k_factor": k_factor,
        "v_stall_m_s": v_stall,
        "v_min_drag_m_s": v_min_drag,
        "v_min_power_m_s": v_min_power,
        "v_max_range_jet_m_s": v_max_range_jet,
        "is_stalled": is_stalled,
        "thrust_required_n": thrust_req_n,
        "thrust_available_n": t_avail_n,
        "power_required_kw": power_req_w / 1000.0,
        "power_available_kw": p_avail_w / 1000.0,
        "excess_power_kw": excess_power_w / 1000.0,
        "rate_of_climb_m_s": rc_m_s,
        "rate_of_climb_fpm": rc_fpm,
        "climb_angle_deg": climb_angle_deg,
        "range_km": range_km,
        "endurance_hr": endurance_hr,
        "max_range_km": max_range_km,
        "max_endurance_hr": max_endurance_hr,
        "sfc_label": sfc_label,
        "regime_note": regime_note,
    }


def compute_performance_curves(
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
) -> Dict[str, Any]:
    """Generate velocity sweep curves for Thrust, Power, Rate of Climb, and L/D."""
    if points < 10 or points > 500:
        raise ValueError("points must be between 10 and 500.")

    base = compute_aircraft_performance(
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

    v_min = max(5.0, base["v_stall_m_s"] * 0.95)
    v_max = max(base["v_min_drag_m_s"] * 2.4, velocity_m_s * 1.4, v_min + 20.0)
    step = (v_max - v_min) / (points - 1)

    rho = base["density_kg_m3"]
    weight_n = base["weight_n"]
    k_factor = base["k_factor"]
    ptype = base["propulsion_type"]

    velocities: List[float] = []
    tr_kn: List[float] = []
    ta_kn: List[float] = []
    pr_kw: List[float] = []
    pa_kw: List[float] = []
    rc_list: List[float] = []
    ld_list: List[float] = []

    for i in range(points):
        v = v_min + i * step
        q = 0.5 * rho * v * v
        cl = weight_n / (q * wing_area_m2)
        cd = cd0 + k_factor * cl * cl
        t_req = q * wing_area_m2 * cd
        p_req = t_req * v

        if ptype == "jet":
            t_av = thrust_avail_n
            p_av = t_av * v
        else:
            p_av = prop_efficiency * (power_avail_kw * 1000.0)
            t_av = p_av / v

        rc = (p_av - p_req) / weight_n

        velocities.append(round(v, 3))
        tr_kn.append(round(t_req / 1000.0, 4))
        ta_kn.append(round(t_av / 1000.0, 4))
        pr_kw.append(round(p_req / 1000.0, 3))
        pa_kw.append(round(p_av / 1000.0, 3))
        rc_list.append(round(rc, 3))
        ld_list.append(round(cl / cd, 3))

    return {
        "propulsion_type": ptype,
        "v_stall_m_s": round(base["v_stall_m_s"], 3),
        "v_min_drag_m_s": round(base["v_min_drag_m_s"], 3),
        "v_min_power_m_s": round(base["v_min_power_m_s"], 3),
        "velocity_m_s": velocities,
        "thrust_required_kn": tr_kn,
        "thrust_available_kn": ta_kn,
        "power_required_kw": pr_kw,
        "power_available_kw": pa_kw,
        "rate_of_climb_m_s": rc_list,
        "l_over_d": ld_list,
    }