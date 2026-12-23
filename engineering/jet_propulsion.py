"""
Jet Propulsion & Brayton Cycle Analysis Module (Mattingly / Anderson).

Computes station-by-station thermodynamics (T0, P0), net & specific thrust,
fuel-to-air ratio, TSFC, and thermal/propulsive/overall efficiencies for
both ideal and real Turbojet and Separate-Exhaust Turbofan engines.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

from engineering.performance import G0, GAMMA_AIR, R_AIR, isa_atmosphere

CP_AIR = GAMMA_AIR * R_AIR / (GAMMA_AIR - 1.0)  # ~1004.685 J/(kg*K)


def _validate_jet_inputs(
    engine_type: str,
    altitude_m: float,
    mach: float,
    mass_flow_kg_s: float,
    compressor_pressure_ratio: float,
    turbine_inlet_temp_k: float,
    bypass_ratio: float,
    fan_pressure_ratio: float,
    fuel_heating_value_mj_kg: float,
    eta_diffuser: float,
    eta_compressor: float,
    eta_fan: float,
    eta_burner: float,
    burner_pressure_ratio: float,
    eta_turbine: float,
    eta_nozzle: float,
    eta_mech: float,
) -> str:
    etype = engine_type.strip().lower()
    if etype not in ("turbofan", "turbojet"):
        raise ValueError("engine_type must be 'turbofan' or 'turbojet'.")
    if not (0.0 <= altitude_m <= 86000.0):
        raise ValueError("altitude_m must be between 0 and 86000 m.")
    if not (0.0 <= mach <= 5.0):
        raise ValueError("mach must be between 0.0 and 5.0.")
    if mass_flow_kg_s <= 0.0:
        raise ValueError("mass_flow_kg_s must be greater than 0.")
    if compressor_pressure_ratio <= 1.0:
        raise ValueError("compressor_pressure_ratio must be greater than 1.0.")
    if turbine_inlet_temp_k <= 300.0:
        raise ValueError("turbine_inlet_temp_k must be greater than 300 K.")
    if bypass_ratio < 0.0:
        raise ValueError("bypass_ratio must be >= 0.")
    if fan_pressure_ratio < 1.0:
        raise ValueError("fan_pressure_ratio must be >= 1.0.")
    if fuel_heating_value_mj_kg <= 0.0:
        raise ValueError("fuel_heating_value_mj_kg must be greater than 0.")

    effs = {
        "eta_diffuser": eta_diffuser,
        "eta_compressor": eta_compressor,
        "eta_fan": eta_fan,
        "eta_burner": eta_burner,
        "burner_pressure_ratio": burner_pressure_ratio,
        "eta_turbine": eta_turbine,
        "eta_nozzle": eta_nozzle,
        "eta_mech": eta_mech,
    }
    for name, val in effs.items():
        if not (0.0 < val <= 1.0):
            raise ValueError(f"{name} must be in (0, 1.0].")
    return etype


def compute_jet_propulsion(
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
) -> Dict[str, Any]:
    """
    Perform 1D Brayton cycle analysis for a Turbojet or Separate-Exhaust Turbofan.

    Compressor pressure ratio is the overall core pressure ratio (OPR = Pt3 / Pt2).
    """
    etype = _validate_jet_inputs(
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

    bpr = 0.0 if etype == "turbojet" else bypass_ratio
    fpr = 1.0 if (etype == "turbojet" or bpr == 0.0) else fan_pressure_ratio

    g = GAMMA_AIR
    gm1 = g - 1.0
    exp_t = gm1 / g
    exp_p = g / gm1

    # Station a: Ambient freestream
    atm = isa_atmosphere(altitude_m)
    t_a = atm["temperature_k"]
    p_a = atm["pressure_pa"]
    a_a = atm["speed_of_sound_m_s"]
    v0 = mach * a_a

    # Station 2: Diffuser / Inlet exit
    tau_r = 1.0 + 0.5 * gm1 * mach * mach
    t_t2 = t_a * tau_r
    p_t2 = p_a * (1.0 + eta_diffuser * 0.5 * gm1 * mach * mach) ** exp_p

    # Station 13: Fan exit (bypass stream)
    p_t13 = p_t2 * fpr
    t_t13s = t_t2 * (fpr ** exp_t)
    t_t13 = t_t2 + (t_t13s - t_t2) / eta_fan

    # Station 3: High-pressure compressor exit (OPR from Station 2)
    p_t3 = p_t2 * compressor_pressure_ratio
    t_t3s = t_t2 * (compressor_pressure_ratio ** exp_t)
    t_t3 = t_t2 + (t_t3s - t_t2) / eta_compressor

    # Station 4: Combustor / Burner exit
    t_t4 = turbine_inlet_temp_k
    if t_t4 <= t_t3:
        raise ValueError(
            f"turbine_inlet_temp_k ({t_t4:.1f} K) must exceed compressor exit temperature Tt3 ({t_t3:.1f} K)."
        )
    p_t4 = p_t3 * burner_pressure_ratio

    qr_j_kg = fuel_heating_value_mj_kg * 1e6
    denom = eta_burner * qr_j_kg - CP_AIR * t_t4
    if denom <= 0.0:
        raise ValueError("turbine_inlet_temp_k is too high for the given fuel heating value.")
    f_ratio = CP_AIR * (t_t4 - t_t3) / denom

    # Station 5: Turbine exit (work balance: turbine drives core compressor + bypass fan)
    delta_t_comp = t_t3 - t_t2
    delta_t_fan = bpr * (t_t13 - t_t2)
    delta_t_turb = (delta_t_comp + delta_t_fan) / ((1.0 + f_ratio) * eta_mech)

    t_t5 = t_t4 - delta_t_turb
    t_t5s = t_t4 - (delta_t_turb / eta_turbine)
    if t_t5 <= t_a or t_t5s <= 0.0:
        raise ValueError(
            "Insufficient turbine inlet temperature to drive compressor and fan "
            "at this pressure ratio / bypass ratio."
        )

    p_t5 = p_t4 * ((t_t5s / t_t4) ** exp_p)
    if p_t5 <= p_a:
        raise ValueError(
            "Turbine exit total pressure dropped below ambient pressure; "
            "increase turbine_inlet_temp_k or reduce OPR / bypass_ratio."
        )

    # Station 9: Core nozzle exit (ideally expanded to P9 = Pa)
    t_9s = t_t5 * ((p_a / p_t5) ** exp_t)
    t_9 = t_t5 - eta_nozzle * (t_t5 - t_9s)
    v_9 = math.sqrt(max(0.0, 2.0 * CP_AIR * (t_t5 - t_9)))
    m_9 = v_9 / math.sqrt(g * R_AIR * t_9)

    # Station 19: Bypass / Fan nozzle exit (ideally expanded to P19 = Pa)
    if bpr > 0.0 and p_t13 > p_a:
        t_19s = t_t13 * ((p_a / p_t13) ** exp_t)
        t_19 = t_t13 - eta_nozzle * (t_t13 - t_19s)
        v_19 = math.sqrt(max(0.0, 2.0 * CP_AIR * (t_t13 - t_19)))
        m_19 = v_19 / math.sqrt(g * R_AIR * t_19)
    else:
        t_19 = t_t13
        v_19 = 0.0
        m_19 = 0.0

    # Mass flows & Thrust
    m_core = mass_flow_kg_s / (1.0 + bpr)
    m_bypass = bpr * m_core
    m_fuel = f_ratio * m_core

    core_thrust_n = m_core * ((1.0 + f_ratio) * v_9 - v0)
    bypass_thrust_n = m_bypass * (v_19 - v0) if bpr > 0.0 else 0.0
    net_thrust_n = core_thrust_n + bypass_thrust_n
    specific_thrust = net_thrust_n / mass_flow_kg_s

    # TSFC & Efficiencies
    q_dot_in = m_fuel * qr_j_kg
    delta_ke_core = 0.5 * m_core * ((1.0 + f_ratio) * v_9 * v_9 - v0 * v0)
    delta_ke_bypass = 0.5 * m_bypass * (v_19 * v_19 - v0 * v0) if bpr > 0.0 else 0.0
    delta_ke_total = delta_ke_core + delta_ke_bypass

    if net_thrust_n > 0.0:
        tsfc_si = m_fuel / net_thrust_n                 # kg / (N*s)
        tsfc_mg_n_s = tsfc_si * 1e6                     # mg / (N*s)
        tsfc_per_hr = tsfc_si * G0 * 3600.0             # 1 / hr (matches Module 11)
        bypass_thrust_share_pct = (bypass_thrust_n / net_thrust_n) * 100.0
    else:
        tsfc_mg_n_s = None
        tsfc_per_hr = None
        bypass_thrust_share_pct = 0.0

    eta_th = max(0.0, delta_ke_total / q_dot_in) if q_dot_in > 0.0 else 0.0
    if net_thrust_n > 0.0 and v0 > 0.0 and delta_ke_total > 0.0:
        eta_p = (net_thrust_n * v0) / delta_ke_total
        eta_o = eta_th * eta_p
    else:
        eta_p = 0.0
        eta_o = 0.0

    # Station summary table
    stations: List[Dict[str, Any]] = [
        {"station": "a", "name": "Ambient Freestream", "temp_k": round(t_a, 2), "pressure_kpa": round(p_a / 1000.0, 2), "note": f"M = {mach:.2f}, V0 = {v0:.1f} m/s"},
        {"station": "2", "name": "Diffuser Exit", "temp_k": round(t_t2, 2), "pressure_kpa": round(p_t2 / 1000.0, 2), "note": "Total state (Tt2, Pt2)"},
    ]
    if bpr > 0.0:
        stations.append({
            "station": "13",
            "name": "Fan Exit (Bypass)",
            "temp_k": round(t_t13, 2),
            "pressure_kpa": round(p_t13 / 1000.0, 2),
            "note": f"FPR = {fpr:.2f}, BPR = {bpr:.2f}",
        })
    stations.extend([
        {"station": "3", "name": "Compressor Exit", "temp_k": round(t_t3, 2), "pressure_kpa": round(p_t3 / 1000.0, 2), "note": f"OPR = {compressor_pressure_ratio:.1f}"},
        {"station": "4", "name": "Combustor Exit (TIT)", "temp_k": round(t_t4, 2), "pressure_kpa": round(p_t4 / 1000.0, 2), "note": f"f = {f_ratio:.4f}"},
        {"station": "5", "name": "Turbine Exit", "temp_k": round(t_t5, 2), "pressure_kpa": round(p_t5 / 1000.0, 2), "note": f"Nozzle PR = {p_t5 / p_a:.2f}"},
        {"station": "9", "name": "Core Nozzle Exit", "temp_k": round(t_9, 2), "pressure_kpa": round(p_a / 1000.0, 2), "note": f"V9 = {v_9:.1f} m/s (M9 = {m_9:.2f})"},
    ])
    if bpr > 0.0:
        stations.append({
            "station": "19",
            "name": "Bypass Nozzle Exit",
            "temp_k": round(t_19, 2),
            "pressure_kpa": round(p_a / 1000.0, 2),
            "note": f"V19 = {v_19:.1f} m/s (M19 = {m_19:.2f})",
        })

    if net_thrust_n <= 0.0:
        regime_note = (
            f"NEGATIVE THRUST WARNING: Flight speed V0 ({v0:.1f} m/s) exceeds effective jet "
            f"exhaust velocity at these conditions."
        )
    elif mach == 0.0:
        regime_note = (
            f"Static sea-level/ground test ({etype.upper()}): Net Thrust = {net_thrust_n / 1000.0:.2f} kN, "
            f"TSFC = {tsfc_mg_n_s:.2f} mg/(N·s). Propulsive efficiency is 0% at V0 = 0."
        )
    else:
        regime_note = (
            f"{etype.upper()} at M {mach:.2f}, {altitude_m:.0f} m: Net Thrust = {net_thrust_n / 1000.0:.2f} kN, "
            f"TSFC = {tsfc_mg_n_s:.2f} mg/(N·s) ({tsfc_per_hr:.3f} 1/hr), Overall Eff = {eta_o * 100.0:.1f}%."
        )

    return {
        "engine_type": etype,
        "altitude_m": altitude_m,
        "mach": mach,
        "flight_velocity_m_s": v0,
        "ambient_temp_k": t_a,
        "ambient_pressure_pa": p_a,
        "mass_flow_total_kg_s": mass_flow_kg_s,
        "mass_flow_core_kg_s": m_core,
        "mass_flow_bypass_kg_s": m_bypass,
        "fuel_flow_kg_s": m_fuel,
        "fuel_to_air_ratio": f_ratio,
        "compressor_pressure_ratio": compressor_pressure_ratio,
        "bypass_ratio": bpr,
        "fan_pressure_ratio": fpr,
        "turbine_inlet_temp_k": t_t4,
        "core_exit_velocity_m_s": v_9,
        "core_exit_mach": m_9,
        "bypass_exit_velocity_m_s": v_19,
        "bypass_exit_mach": m_19,
        "core_thrust_kn": core_thrust_n / 1000.0,
        "bypass_thrust_kn": bypass_thrust_n / 1000.0,
        "net_thrust_kn": net_thrust_n / 1000.0,
        "bypass_thrust_share_pct": bypass_thrust_share_pct,
        "specific_thrust_n_s_kg": specific_thrust,
        "tsfc_mg_n_s": tsfc_mg_n_s,
        "tsfc_per_hr": tsfc_per_hr,
        "thermal_efficiency": eta_th,
        "propulsive_efficiency": eta_p,
        "overall_efficiency": eta_o,
        "stations": stations,
        "regime_note": regime_note,
    }


def compute_jet_curves(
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
) -> Dict[str, Any]:
    """Generate parametric curves across OPR and Bypass Ratio (or Mach for Turbojet)."""
    if points < 10 or points > 200:
        raise ValueError("points must be between 10 and 200.")

    base = compute_jet_propulsion(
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

    common = dict(
        engine_type=base["engine_type"],
        altitude_m=altitude_m,
        mach=mach,
        mass_flow_kg_s=mass_flow_kg_s,
        turbine_inlet_temp_k=turbine_inlet_temp_k,
        bypass_ratio=base["bypass_ratio"],
        fan_pressure_ratio=base["fan_pressure_ratio"],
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

    # 1. Compressor Pressure Ratio (OPR) Sweep
    opr_min = 4.0
    opr_max = max(50.0, compressor_pressure_ratio * 1.4)
    opr_xs: List[float] = []
    opr_spec_thrust: List[float] = []
    opr_tsfc: List[float] = []
    opr_eta_o: List[float] = []

    for i in range(points):
        opr = opr_min + i * (opr_max - opr_min) / (points - 1)
        try:
            r = compute_jet_propulsion(compressor_pressure_ratio=opr, **common)
            if r["tsfc_mg_n_s"] is not None:
                opr_xs.append(round(opr, 2))
                opr_spec_thrust.append(round(r["specific_thrust_n_s_kg"], 2))
                opr_tsfc.append(round(r["tsfc_mg_n_s"], 3))
                opr_eta_o.append(round(r["overall_efficiency"] * 100.0, 2))
        except ValueError:
            continue

    # 2. Secondary sweep: Bypass Ratio for Turbofan, or Flight Mach for Turbojet
    if base["engine_type"] == "turbofan":
        bpr_max = max(12.0, base["bypass_ratio"] * 1.6)
        sec_xs: List[float] = []
        sec_spec_thrust: List[float] = []
        sec_tsfc: List[float] = []
        sec_eta_p: List[float] = []

        for i in range(points):
            b_val = i * bpr_max / (points - 1)
            kw = dict(common)
            kw["compressor_pressure_ratio"] = compressor_pressure_ratio
            kw["bypass_ratio"] = b_val
            kw["fan_pressure_ratio"] = fan_pressure_ratio if b_val > 0.0 else 1.0
            try:
                r = compute_jet_propulsion(**kw)
                if r["tsfc_mg_n_s"] is not None:
                    sec_xs.append(round(b_val, 2))
                    sec_spec_thrust.append(round(r["specific_thrust_n_s_kg"], 2))
                    sec_tsfc.append(round(r["tsfc_mg_n_s"], 3))
                    sec_eta_p.append(round(r["propulsive_efficiency"] * 100.0, 2))
            except ValueError:
                continue

        secondary = {
            "x_label": "Bypass Ratio (BPR)",
            "current_x": base["bypass_ratio"],
            "x_values": sec_xs,
            "specific_thrust_n_s_kg": sec_spec_thrust,
            "tsfc_mg_n_s": sec_tsfc,
            "propulsive_efficiency_pct": sec_eta_p,
        }
    else:
        m_max = max(2.2, mach * 1.4)
        sec_xs = []
        sec_spec_thrust = []
        sec_tsfc = []
        sec_eta_p = []

        for i in range(points):
            m_val = i * m_max / (points - 1)
            kw = dict(common)
            kw["compressor_pressure_ratio"] = compressor_pressure_ratio
            kw["mach"] = m_val
            try:
                r = compute_jet_propulsion(**kw)
                if r["tsfc_mg_n_s"] is not None:
                    sec_xs.append(round(m_val, 3))
                    sec_spec_thrust.append(round(r["specific_thrust_n_s_kg"], 2))
                    sec_tsfc.append(round(r["tsfc_mg_n_s"], 3))
                    sec_eta_p.append(round(r["propulsive_efficiency"] * 100.0, 2))
            except ValueError:
                continue

        secondary = {
            "x_label": "Flight Mach Number (M)",
            "current_x": mach,
            "x_values": sec_xs,
            "specific_thrust_n_s_kg": sec_spec_thrust,
            "tsfc_mg_n_s": sec_tsfc,
            "propulsive_efficiency_pct": sec_eta_p,
        }

    return {
        "engine_type": base["engine_type"],
        "current_opr": compressor_pressure_ratio,
        "opr_sweep": {
            "opr": opr_xs,
            "specific_thrust_n_s_kg": opr_spec_thrust,
            "tsfc_mg_n_s": opr_tsfc,
            "overall_efficiency_pct": opr_eta_o,
        },
        "secondary_sweep": secondary,
    }