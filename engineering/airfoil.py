import math
from typing import Dict, List, Tuple

from engineering.atmosphere import calculate_isa_1976


def _parse_naca4(code: str) -> Tuple[float, float, float]:
    c = str(code).strip()
    if len(c) != 4 or not c.isdigit():
        raise ValueError("NACA code must be a 4-digit string (e.g., '0012' or '2412').")
    m = int(c[0]) / 100.0
    p = int(c[1]) / 10.0
    t = int(c[2:]) / 100.0
    if t <= 0.0:
        raise ValueError("Airfoil thickness (last 2 digits) must be > 00.")
    if m > 0.0 and not (0.0 < p < 1.0):
        raise ValueError("For cambered airfoils (M > 0), max camber position P must be 1..9.")
    return m, p, t


def _camber_slope(x: float, m: float, p: float) -> float:
    if m == 0.0 or p == 0.0:
        return 0.0
    if x < p:
        return (2.0 * m / (p * p)) * (p - x)
    return (2.0 * m / ((1.0 - p) ** 2)) * (p - x)


def _zero_lift_aoa_rad(m: float, p: float, steps: int = 200) -> float:
    if m == 0.0 or p == 0.0:
        return 0.0
    dtheta = math.pi / steps
    total = 0.0
    for i in range(steps + 1):
        theta = i * dtheta
        x = 0.5 * (1.0 - math.cos(theta))
        val = _camber_slope(x, m, p) * (math.cos(theta) - 1.0)
        weight = 0.5 if (i == 0 or i == steps) else 1.0
        total += weight * val
    return -(total * dtheta) / math.pi


def calculate_airfoil_wing(
    naca_code: str = "2412",
    alpha_deg: float = 5.0,
    aspect_ratio: float = 8.0,
    oswald_e: float = 0.85,
    cd0: float = 0.015,
    velocity_m_s: float = 60.0,
    wing_area_m2: float = 16.0,
    altitude_m: float = 0.0,
) -> Dict[str, object]:
    m, p, t = _parse_naca4(naca_code)
    if not (-20.0 <= alpha_deg <= 20.0):
        raise ValueError("alpha_deg must be between -20 and 20 degrees.")
    if aspect_ratio <= 0.0:
        raise ValueError("aspect_ratio must be > 0.")
    if not (0.0 < oswald_e <= 1.0):
        raise ValueError("oswald_e must be in (0, 1.0].")
    if cd0 < 0.0:
        raise ValueError("cd0 must be >= 0.")
    if velocity_m_s <= 0.0:
        raise ValueError("velocity_m_s must be > 0.")
    if wing_area_m2 <= 0.0:
        raise ValueError("wing_area_m2 must be > 0.")
    if not (0.0 <= altitude_m <= 86000.0):
        raise ValueError("altitude_m must be in [0, 86000].")

    isa = calculate_isa_1976(altitude_m)
    rho = float(isa.get("density_kg_m3", isa.get("density", 1.225)))
    a_sound = float(isa.get("speed_of_sound_m_s", isa.get("speed_of_sound", 340.29)))
    mach = velocity_m_s / a_sound

    alpha_rad = math.radians(alpha_deg)
    alpha_l0_rad = _zero_lift_aoa_rad(m, p)
    alpha_l0_deg = math.degrees(alpha_l0_rad)

    a0 = 2.0 * math.pi
    cl_2d = a0 * (alpha_rad - alpha_l0_rad)

    a_3d = a0 / (1.0 + a0 / (math.pi * oswald_e * aspect_ratio))
    cl_3d = a_3d * (alpha_rad - alpha_l0_rad)

    cd_induced = (cl_3d * cl_3d) / (math.pi * oswald_e * aspect_ratio)
    cd_total = cd0 + cd_induced
    l_over_d = cl_3d / cd_total if cd_total > 0.0 else 0.0

    q_pa = 0.5 * rho * velocity_m_s * velocity_m_s
    lift_n = q_pa * wing_area_m2 * cl_3d
    drag_n = q_pa * wing_area_m2 * cd_total

    wingspan_m = math.sqrt(aspect_ratio * wing_area_m2)
    mean_chord_m = wing_area_m2 / wingspan_m

    stall_warning = abs(alpha_deg) > 14.0
    if stall_warning:
        message = f"High AoA ({alpha_deg:.1f} deg): linear thin-airfoil theory loses accuracy near/beyond stall."
    elif mach > 0.3:
        message = f"Mach {mach:.2f} > 0.30: compressibility effects become noticeable (incompressible solver)."
    else:
        message = f"NACA {naca_code} linear aerodynamic regime: alpha_L=0 = {alpha_l0_deg:.2f} deg, L/D = {l_over_d:.2f}."

    return {
        "naca_code": str(naca_code).strip(),
        "max_camber_pct": m * 100.0,
        "camber_pos_pct": p * 100.0,
        "max_thickness_pct": t * 100.0,
        "alpha_l0_deg": alpha_l0_deg,
        "cl_2d": cl_2d,
        "cl_3d": cl_3d,
        "cd0": cd0,
        "cd_induced": cd_induced,
        "cd_total": cd_total,
        "l_over_d": l_over_d,
        "lift_kN": lift_n / 1000.0,
        "drag_kN": drag_n / 1000.0,
        "dynamic_pressure_kPa": q_pa / 1000.0,
        "mach": mach,
        "wingspan_m": wingspan_m,
        "mean_chord_m": mean_chord_m,
        "density_kg_m3": rho,
        "stall_warning": stall_warning,
        "message": message,
        "integrity_badge": "Thin Airfoil + Prandtl Finite Wing Solver",
        "assumptions": "Incompressible, attached linear flow, NACA 4-digit mean camber line, elliptical-corrected induced drag.",
        "reference": "Anderson, Fundamentals of Aerodynamics (Ch. 4 & 5)",
    }


def generate_airfoil_polar_curve(
    naca_code: str = "2412",
    aspect_ratio: float = 8.0,
    oswald_e: float = 0.85,
    cd0: float = 0.015,
    velocity_m_s: float = 60.0,
    wing_area_m2: float = 16.0,
    altitude_m: float = 0.0,
    alpha_min_deg: float = -6.0,
    alpha_max_deg: float = 14.0,
    points: int = 41,
) -> Dict[str, List[float]]:
    if alpha_max_deg <= alpha_min_deg:
        raise ValueError("alpha_max_deg must be > alpha_min_deg.")
    if not (2 <= points <= 200):
        raise ValueError("points must be between 2 and 200.")

    alphas: List[float] = []
    cl_2d: List[float] = []
    cl_3d: List[float] = []
    cd_total: List[float] = []
    cd_ind: List[float] = []
    ld_vals: List[float] = []

    step = (alpha_max_deg - alpha_min_deg) / (points - 1)
    for i in range(points):
        a = alpha_min_deg + i * step
        res = calculate_airfoil_wing(
            naca_code=naca_code,
            alpha_deg=a,
            aspect_ratio=aspect_ratio,
            oswald_e=oswald_e,
            cd0=cd0,
            velocity_m_s=velocity_m_s,
            wing_area_m2=wing_area_m2,
            altitude_m=altitude_m,
        )
        alphas.append(a)
        cl_2d.append(float(res["cl_2d"]))
        cl_3d.append(float(res["cl_3d"]))
        cd_total.append(float(res["cd_total"]))
        cd_ind.append(float(res["cd_induced"]))
        ld_vals.append(float(res["l_over_d"]))

    return {
        "alpha_deg": alphas,
        "cl_3d": cl_3d,
        "cl_2d": cl_2d,
        "cd_total": cd_total,
        "cd_induced": cd_ind,
        "l_over_d": ld_vals,
    }