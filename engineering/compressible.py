import math


def classify_flow_regime(mach: float) -> str:
    """Classify flow regime based on freestream Mach number."""
    if mach == 0.0:
        return "Stagnation (M = 0)"
    if math.isclose(mach, 1.0, abs_tol=1e-9):
        return "Sonic (M = 1)"
    if mach < 0.8:
        return "Subsonic"
    if mach < 1.2:
        return "Transonic"
    if mach < 5.0:
        return "Supersonic"
    return "Hypersonic"


def calculate_isentropic_flow(mach: float, gamma: float = 1.4) -> dict:
    """Calculate 1D isentropic compressible flow relations for a calorically perfect gas."""
    if not math.isfinite(mach) or mach < 0.0 or mach > 50.0:
        raise ValueError("Mach number must be a finite number between 0 and 50.")
    if not math.isfinite(gamma) or gamma < 1.01 or gamma > 2.0:
        raise ValueError("Specific heat ratio (gamma) must be between 1.01 and 2.0.")

    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    m2 = mach * mach

    t0_over_t = 1.0 + 0.5 * gm1 * m2
    t_over_t0 = 1.0 / t0_over_t
    p_over_p0 = t_over_t0 ** (gamma / gm1)
    rho_over_rho0 = t_over_t0 ** (1.0 / gm1)
    a_over_a0 = math.sqrt(t_over_t0)

    q_over_p = 0.5 * gamma * m2
    q_over_p0 = q_over_p * p_over_p0

    if mach == 0.0:
        area_ratio = None
    else:
        exp = gp1 / (2.0 * gm1)
        area_ratio = (1.0 / mach) * ((2.0 / gp1) * t0_over_t) ** exp

    if mach >= 1.0:
        mach_angle_deg = math.degrees(math.asin(min(1.0, 1.0 / mach)))
        m2_minus_1 = max(0.0, m2 - 1.0)
        nu_rad = (
            math.sqrt(gp1 / gm1) * math.atan(math.sqrt((gm1 / gp1) * m2_minus_1))
            - math.atan(math.sqrt(m2_minus_1))
        )
        prandtl_meyer_deg = math.degrees(nu_rad)
    else:
        mach_angle_deg = None
        prandtl_meyer_deg = None

    return {
        "mach": round(mach, 6),
        "gamma": round(gamma, 4),
        "regime": classify_flow_regime(mach),
        "t_over_t0": round(t_over_t0, 6),
        "p_over_p0": p_over_p0,
        "rho_over_rho0": rho_over_rho0,
        "a_over_a0": round(a_over_a0, 6),
        "t0_over_t": round(t0_over_t, 6),
        "p0_over_p": 1.0 / p_over_p0,
        "rho0_over_rho": 1.0 / rho_over_rho0,
        "q_over_p": round(q_over_p, 6),
        "q_over_p0": q_over_p0,
        "area_ratio_A_over_Astar": area_ratio,
        "mach_angle_deg": round(mach_angle_deg, 4) if mach_angle_deg is not None else None,
        "prandtl_meyer_deg": round(prandtl_meyer_deg, 4) if prandtl_meyer_deg is not None else None,
        "integrity_badge": "Analytical",
        "reference": "NACA Report 1135 / Anderson, Modern Compressible Flow",
        "assumptions": "1D steady, adiabatic, frictionless (isentropic) flow of a calorically perfect ideal gas.",
    }