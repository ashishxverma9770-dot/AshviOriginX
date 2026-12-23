import math
from typing import Dict, List, Optional

from engineering.atmosphere import calculate_isa_1976

G0 = 9.80665
R_UNIVERSAL = 8314.462618


def _area_mach_ratio(mach: float, gamma: float) -> float:
    gp1 = gamma + 1.0
    gm1 = gamma - 1.0
    term = (2.0 / gp1) * (1.0 + 0.5 * gm1 * mach * mach)
    return (1.0 / mach) * (term ** (gp1 / (2.0 * gm1)))


def _solve_supersonic_exit_mach(area_ratio: float, gamma: float) -> float:
    if abs(area_ratio - 1.0) < 1e-12:
        return 1.0
    lo = 1.0
    hi = 2.0
    while _area_mach_ratio(hi, gamma) < area_ratio:
        hi *= 2.0
        if hi > 1000.0:
            raise ValueError("Area ratio is too large to solve supersonic Mach number.")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _area_mach_ratio(mid, gamma) < area_ratio:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


def calculate_rocket_propulsion(
    pc_mpa: float = 7.0,
    tc_k: float = 3500.0,
    throat_area_m2: float = 0.05,
    area_ratio: float = 15.0,
    gamma: float = 1.2,
    molar_mass_g_mol: float = 22.0,
    altitude_m: float = 0.0,
    pa_pa: Optional[float] = None,
) -> Dict[str, object]:
    if pc_mpa <= 0.0:
        raise ValueError("Chamber pressure pc_mpa must be > 0.")
    if tc_k <= 0.0:
        raise ValueError("Chamber temperature tc_k must be > 0.")
    if throat_area_m2 <= 0.0:
        raise ValueError("Throat area throat_area_m2 must be > 0.")
    if area_ratio < 1.0:
        raise ValueError("Nozzle area_ratio (Ae/At) must be >= 1.0.")
    if not (1.0 < gamma < 2.0):
        raise ValueError("Specific heat ratio gamma must be in (1.0, 2.0).")
    if molar_mass_g_mol <= 0.0:
        raise ValueError("Exhaust molar_mass_g_mol must be > 0.")

    if pa_pa is not None:
        if pa_pa < 0.0:
            raise ValueError("Ambient pressure pa_pa must be >= 0.")
        ambient_pressure_pa = float(pa_pa)
        alt_used_m = None
    else:
        if altitude_m < 0.0:
            raise ValueError("altitude_m must be >= 0.")
        alt_used_m = float(altitude_m)
        if altitude_m > 86000.0:
            ambient_pressure_pa = 0.0
        else:
            ambient_pressure_pa = float(calculate_isa_1976(altitude_m)["pressure_Pa"])

    pc_pa = pc_mpa * 1e6
    r_gas = R_UNIVERSAL / molar_mass_g_mol
    vandenkerckhove = math.sqrt(gamma) * ((2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0))))
    c_star = math.sqrt(r_gas * tc_k) / vandenkerckhove
    mass_flow_kg_s = (pc_pa * throat_area_m2) / c_star

    exit_mach = _solve_supersonic_exit_mach(area_ratio, gamma)
    temp_factor = 1.0 + 0.5 * (gamma - 1.0) * exit_mach * exit_mach
    exit_temp_k = tc_k / temp_factor
    exit_pressure_pa = pc_pa * (temp_factor ** (-gamma / (gamma - 1.0)))
    exit_speed_of_sound_m_s = math.sqrt(gamma * r_gas * exit_temp_k)
    exit_velocity_m_s = exit_mach * exit_speed_of_sound_m_s

    exit_area_m2 = area_ratio * throat_area_m2
    momentum_thrust_n = mass_flow_kg_s * exit_velocity_m_s
    pressure_thrust_n = (exit_pressure_pa - ambient_pressure_pa) * exit_area_m2
    thrust_n = momentum_thrust_n + pressure_thrust_n
    thrust_vac_n = momentum_thrust_n + exit_pressure_pa * exit_area_m2

    eff_exhaust_vel_m_s = thrust_n / mass_flow_kg_s
    isp_s = eff_exhaust_vel_m_s / G0
    isp_vac_s = (thrust_vac_n / mass_flow_kg_s) / G0

    cf = thrust_n / (pc_pa * throat_area_m2)
    cf_vac = thrust_vac_n / (pc_pa * throat_area_m2)

    separation_risk = False
    if ambient_pressure_pa == 0.0:
        regime = "Vacuum Operation"
        message = "Vacuum condition (Pa = 0): maximum nozzle thrust and Isp achieved."
    elif abs(exit_pressure_pa - ambient_pressure_pa) / ambient_pressure_pa < 0.01:
        regime = "Ideally Expanded"
        message = "Optimum expansion (Pe ~ Pa): pressure thrust is near zero and Isp is maximized for this ambient pressure."
    elif exit_pressure_pa > ambient_pressure_pa:
        regime = "Under-Expanded"
        message = "Under-expanded nozzle (Pe > Pa): further expansion outside the exit via Prandtl-Meyer fans."
    else:
        pe_over_pa = exit_pressure_pa / ambient_pressure_pa
        if pe_over_pa < 0.4:
            regime = "Over-Expanded (Separation Risk)"
            separation_risk = True
            message = (
                f"Severe over-expansion (Pe/Pa = {pe_over_pa:.3f} < 0.40): "
                "Summerfield criterion indicates flow separation risk inside the nozzle."
            )
        else:
            regime = "Over-Expanded"
            message = (
                f"Over-expanded nozzle (Pe/Pa = {pe_over_pa:.3f}): "
                "oblique shocks form at the exit lip, reducing sea-level thrust."
            )

    return {
        "regime": regime,
        "separation_risk": separation_risk,
        "thrust_kN": thrust_n / 1000.0,
        "thrust_vac_kN": thrust_vac_n / 1000.0,
        "isp_s": isp_s,
        "isp_vac_s": isp_vac_s,
        "c_star_m_s": c_star,
        "cf": cf,
        "cf_vac": cf_vac,
        "mass_flow_kg_s": mass_flow_kg_s,
        "exit_mach": exit_mach,
        "exit_velocity_m_s": exit_velocity_m_s,
        "eff_exhaust_vel_m_s": eff_exhaust_vel_m_s,
        "exit_temp_K": exit_temp_k,
        "exit_pressure_kPa": exit_pressure_pa / 1000.0,
        "ambient_pressure_kPa": ambient_pressure_pa / 1000.0,
        "exit_area_m2": exit_area_m2,
        "r_gas_J_kgK": r_gas,
        "altitude_m": alt_used_m,
        "message": message,
        "integrity_badge": "Ideal 1D Frozen-Flow Rocket Solver",
        "assumptions": "Isentropic nozzle expansion, calorically perfect gas, 1D steady choked throat, ISA 1976 ambient pressure.",
        "reference": "Sutton & Biblarz, Rocket Propulsion Elements (Ch. 3)",
    }


def generate_rocket_altitude_curve(
    pc_mpa: float = 7.0,
    tc_k: float = 3500.0,
    throat_area_m2: float = 0.05,
    area_ratio: float = 15.0,
    gamma: float = 1.2,
    molar_mass_g_mol: float = 22.0,
    max_alt_m: float = 86000.0,
    points: int = 87,
) -> Dict[str, List[float]]:
    if not (0.0 < max_alt_m <= 86000.0):
        raise ValueError("max_alt_m must be in (0, 86000].")
    if not (2 <= points <= 500):
        raise ValueError("points must be between 2 and 500.")

    alt_km: List[float] = []
    thrust_kn: List[float] = []
    isp_s: List[float] = []
    cf_vals: List[float] = []
    pa_kpa: List[float] = []

    step = max_alt_m / (points - 1)
    for i in range(points):
        h = i * step
        res = calculate_rocket_propulsion(
            pc_mpa=pc_mpa,
            tc_k=tc_k,
            throat_area_m2=throat_area_m2,
            area_ratio=area_ratio,
            gamma=gamma,
            molar_mass_g_mol=molar_mass_g_mol,
            altitude_m=h,
        )
        alt_km.append(h / 1000.0)
        thrust_kn.append(float(res["thrust_kN"]))
        isp_s.append(float(res["isp_s"]))
        cf_vals.append(float(res["cf"]))
        pa_kpa.append(float(res["ambient_pressure_kPa"]))

    return {
        "altitude_km": alt_km,
        "thrust_kN": thrust_kn,
        "isp_s": isp_s,
        "cf": cf_vals,
        "ambient_pressure_kPa": pa_kpa,
    }