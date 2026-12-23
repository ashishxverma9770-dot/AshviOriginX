import math
from typing import Any, Dict, List


def _validate_inputs(area_ratio: float, pb_over_p0: float, gamma: float) -> None:
    for name, val in (
        ("area_ratio", area_ratio),
        ("pb_over_p0", pb_over_p0),
        ("gamma", gamma),
    ):
        if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
            raise ValueError(f"{name} must be a finite number.")
    if area_ratio <= 1.0 or area_ratio > 1000.0:
        raise ValueError("Exit-to-throat area ratio (Ae/At) must satisfy 1.0 < Ae/At <= 1000.0.")
    if pb_over_p0 <= 0.0 or pb_over_p0 > 1.0:
        raise ValueError("Back-to-stagnation pressure ratio (Pb/P0) must satisfy 0 < Pb/P0 <= 1.0.")
    if gamma <= 1.0 or gamma > 2.0:
        raise ValueError("Specific heat ratio (gamma) must satisfy 1.0 < gamma <= 2.0.")


def _area_mach(mach: float, gamma: float) -> float:
    term = (2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * mach * mach)
    exp = (gamma + 1.0) / (2.0 * (gamma - 1.0))
    return (1.0 / mach) * (term ** exp)


def _p_over_p0(mach: float, gamma: float) -> float:
    return (1.0 + 0.5 * (gamma - 1.0) * mach * mach) ** (-gamma / (gamma - 1.0))


def _t_over_t0(mach: float, gamma: float) -> float:
    return 1.0 / (1.0 + 0.5 * (gamma - 1.0) * mach * mach)


def _normal_shock_m2(m1: float, gamma: float) -> float:
    num = 1.0 + 0.5 * (gamma - 1.0) * m1 * m1
    den = gamma * m1 * m1 - 0.5 * (gamma - 1.0)
    return math.sqrt(num / den)


def _normal_shock_p2_over_p1(m1: float, gamma: float) -> float:
    return 1.0 + (2.0 * gamma / (gamma + 1.0)) * (m1 * m1 - 1.0)


def _normal_shock_p02_over_p01(m1: float, gamma: float) -> float:
    if m1 <= 1.0:
        return 1.0
    t1 = ((gamma + 1.0) * m1 * m1) / ((gamma - 1.0) * m1 * m1 + 2.0)
    t2 = (gamma + 1.0) / (2.0 * gamma * m1 * m1 - (gamma - 1.0))
    return (t1 ** (gamma / (gamma - 1.0))) * (t2 ** (1.0 / (gamma - 1.0)))


def _solve_mach_from_area(area_ratio: float, gamma: float, supersonic: bool) -> float:
    if area_ratio <= 1.0 + 1e-12:
        return 1.0
    if supersonic:
        lo, hi = 1.0, 2.0
        while _area_mach(hi, gamma) < area_ratio:
            hi *= 2.0
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if _area_mach(mid, gamma) < area_ratio:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    else:
        lo, hi = 1e-7, 1.0
        while _area_mach(lo, gamma) < area_ratio:
            lo *= 0.5
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            if _area_mach(mid, gamma) > area_ratio:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


def _solve_shock_m1_from_p0_ratio(target_p0_ratio: float, gamma: float) -> float:
    if target_p0_ratio >= 1.0 - 1e-12:
        return 1.0
    lo, hi = 1.0, 2.0
    while _normal_shock_p02_over_p01(hi, gamma) > target_p0_ratio:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if _normal_shock_p02_over_p01(mid, gamma) > target_p0_ratio:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def calculate_cd_nozzle(
    area_ratio: float,
    pb_over_p0: float,
    gamma: float = 1.4,
) -> Dict[str, Any]:
    """
    Analytical 1D Convergent-Divergent (De Laval) Nozzle solver.
    Determines critical pressure ratios, flow regime, exit state, and
    internal normal shock location (if present).
    """
    _validate_inputs(area_ratio, pb_over_p0, gamma)

    me_sub = _solve_mach_from_area(area_ratio, gamma, supersonic=False)
    me_sup = _solve_mach_from_area(area_ratio, gamma, supersonic=True)

    pb1_over_p0 = _p_over_p0(me_sub, gamma)
    pb3_over_p0 = _p_over_p0(me_sup, gamma)
    pb2_over_p0 = pb3_over_p0 * _normal_shock_p2_over_p1(me_sup, gamma)

    tol = 1e-5
    shock_in_nozzle = False
    shock_area_over_at = None
    shock_m1 = None
    shock_m2 = None
    p0e_over_p0 = 1.0
    message = ""

    if abs(pb_over_p0 - 1.0) <= 1e-12:
        regime = "No Flow"
        choked = False
        throat_mach = 0.0
        exit_mach = 0.0
        pe_over_p0 = 1.0
        message = "Back pressure equals stagnation pressure (Pb = P0); zero flow."
    elif pb_over_p0 > pb1_over_p0 + tol:
        regime = "Subsonic Unchoked"
        choked = False
        pe_over_p0 = pb_over_p0
        exit_mach = math.sqrt(
            (2.0 / (gamma - 1.0)) * ((1.0 / pe_over_p0) ** ((gamma - 1.0) / gamma) - 1.0)
        )
        ae_over_astar = _area_mach(exit_mach, gamma)
        at_over_astar = ae_over_astar / area_ratio
        throat_mach = _solve_mach_from_area(at_over_astar, gamma, supersonic=False)
        message = "Nozzle is unchoked; flow remains subsonic throughout."
    elif abs(pb_over_p0 - pb1_over_p0) <= tol:
        regime = "Choked Subsonic (First Critical)"
        choked = True
        throat_mach = 1.0
        exit_mach = me_sub
        pe_over_p0 = pb1_over_p0
        message = "Throat is just choked (Mt = 1); diverging section decelerates subsonically."
    elif pb_over_p0 > pb2_over_p0 + tol:
        regime = "Normal Shock Inside Nozzle"
        choked = True
        shock_in_nozzle = True
        throat_mach = 1.0
        pe_over_p0 = pb_over_p0

        c_val = pe_over_p0 * area_ratio
        k_val = ((2.0 / (gamma + 1.0)) ** ((gamma + 1.0) / (2.0 * (gamma - 1.0)))) / c_val
        me_sq = (-1.0 + math.sqrt(1.0 + 2.0 * (gamma - 1.0) * k_val * k_val)) / (gamma - 1.0)
        exit_mach = math.sqrt(me_sq)

        pe_over_p02 = _p_over_p0(exit_mach, gamma)
        p0e_over_p0 = pe_over_p0 / pe_over_p02

        shock_m1 = _solve_shock_m1_from_p0_ratio(p0e_over_p0, gamma)
        shock_m2 = _normal_shock_m2(shock_m1, gamma)
        shock_area_over_at = _area_mach(shock_m1, gamma)
        message = (
            f"Normal shock stands inside diverging section at As/At = {shock_area_over_at:.4f} "
            f"(Ms1 = {shock_m1:.4f} -> Ms2 = {shock_m2:.4f})."
        )
    elif abs(pb_over_p0 - pb2_over_p0) <= tol:
        regime = "Normal Shock at Exit Plane (Second Critical)"
        choked = True
        shock_in_nozzle = True
        throat_mach = 1.0
        shock_m1 = me_sup
        shock_m2 = _normal_shock_m2(me_sup, gamma)
        shock_area_over_at = area_ratio
        exit_mach = shock_m2
        pe_over_p0 = pb2_over_p0
        p0e_over_p0 = _normal_shock_p02_over_p01(me_sup, gamma)
        message = "Normal shock stands directly on the nozzle exit plane."
    elif pb_over_p0 > pb3_over_p0 + tol:
        regime = "Over-Expanded (External Oblique Shocks)"
        choked = True
        throat_mach = 1.0
        exit_mach = me_sup
        pe_over_p0 = pb3_over_p0
        message = "Supersonic nozzle exit with Pe < Pb; oblique shock waves form outside exit."
    elif abs(pb_over_p0 - pb3_over_p0) <= tol:
        regime = "Perfectly Expanded (Design Condition)"
        choked = True
        throat_mach = 1.0
        exit_mach = me_sup
        pe_over_p0 = pb3_over_p0
        message = "Design supersonic expansion achieved (Pe = Pb); no external waves."
    else:
        regime = "Under-Expanded (External Expansion Fans)"
        choked = True
        throat_mach = 1.0
        exit_mach = me_sup
        pe_over_p0 = pb3_over_p0
        message = "Supersonic nozzle exit with Pe > Pb; Prandtl-Meyer expansion fans form outside exit."

    te_over_t0 = _t_over_t0(exit_mach, gamma)
    entropy_rise = -math.log(p0e_over_p0) if p0e_over_p0 < 1.0 else 0.0

    return {
        "area_ratio_Ae_over_At": area_ratio,
        "pb_over_p0": pb_over_p0,
        "gamma": gamma,
        "regime": regime,
        "choked": choked,
        "shock_in_nozzle": shock_in_nozzle,
        "throat_mach": throat_mach,
        "exit_mach": exit_mach,
        "pe_over_p0": pe_over_p0,
        "te_over_t0": te_over_t0,
        "p0e_over_p0": p0e_over_p0,
        "entropy_rise_ds_over_r": entropy_rise,
        "design_subsonic_mach": me_sub,
        "design_supersonic_mach": me_sup,
        "critical_pb1_over_p0": pb1_over_p0,
        "critical_pb2_over_p0": pb2_over_p0,
        "critical_pb3_over_p0": pb3_over_p0,
        "shock_area_over_at": shock_area_over_at,
        "shock_m1": shock_m1,
        "shock_m2": shock_m2,
        "message": message,
        "integrity_badge": "ANALYTICAL_EXACT",
        "assumptions": "1D steady, calorically perfect ideal gas, inviscid, adiabatic nozzle flow.",
        "reference": "Anderson, Modern Compressible Flow (Ch. 5: Quasi-1D Flow).",
    }


def generate_cd_nozzle_curve(
    area_ratio: float,
    pb_over_p0: float,
    gamma: float = 1.4,
    points: int = 101,
) -> Dict[str, Any]:
    """
    Generates normalized axial nozzle profiles (x/L in [0, 1], throat at x/L = 0.35)
    for Area/At, Mach, P/P0, T/T0, and P0/P01.
    """
    if not isinstance(points, int) or isinstance(points, bool) or points < 21 or points > 501:
        raise ValueError("points must be an integer between 21 and 501.")

    state = calculate_cd_nozzle(area_ratio, pb_over_p0, gamma)
    x_throat = 0.35
    a_inlet = max(2.0, min(area_ratio * 1.25, 10.0))

    def area_at_x(x: float) -> float:
        if x <= x_throat:
            s = x / x_throat
            return a_inlet - (a_inlet - 1.0) * 0.5 * (1.0 - math.cos(math.pi * s))
        s = (x - x_throat) / (1.0 - x_throat)
        return 1.0 + (area_ratio - 1.0) * 0.5 * (1.0 - math.cos(math.pi * s))

    xs: List[float] = [i / (points - 1) for i in range(points)]
    if x_throat not in xs:
        xs.append(x_throat)

    x_shock = None
    if state["shock_in_nozzle"] and state["shock_area_over_at"] is not None:
        u = (state["shock_area_over_at"] - 1.0) / (area_ratio - 1.0)
        u = max(0.0, min(1.0, u))
        s_shock = math.acos(1.0 - 2.0 * u) / math.pi
        x_shock = x_throat + (1.0 - x_throat) * s_shock
        if x_shock < 1.0 - 1e-5:
            xs.extend([max(x_throat + 1e-6, x_shock - 1e-5), min(1.0, x_shock + 1e-5)])
        else:
            xs.append(1.0 - 1e-5)

    xs = sorted(set(xs))

    at_over_astar = 1.0
    if not state["choked"] and state["exit_mach"] > 0.0:
        at_over_astar = _area_mach(state["exit_mach"], gamma) / area_ratio

    area_arr: List[float] = []
    mach_arr: List[float] = []
    p_arr: List[float] = []
    t_arr: List[float] = []
    p0_arr: List[float] = []

    p02_over_p01 = state["p0e_over_p0"]

    for x in xs:
        a_local = area_at_x(x)
        area_arr.append(a_local)

        if state["regime"] == "No Flow":
            m_loc, p0_loc = 0.0, 1.0
        elif not state["choked"]:
            m_loc = _solve_mach_from_area(a_local * at_over_astar, gamma, supersonic=False)
            p0_loc = 1.0
        elif x <= x_throat + 1e-9:
            m_loc = _solve_mach_from_area(a_local, gamma, supersonic=False)
            p0_loc = 1.0
        elif state["regime"] == "Choked Subsonic (First Critical)":
            m_loc = _solve_mach_from_area(a_local, gamma, supersonic=False)
            p0_loc = 1.0
        elif x_shock is not None and x > x_shock:
            m_loc = _solve_mach_from_area(a_local * p02_over_p01, gamma, supersonic=False)
            p0_loc = p02_over_p01
        else:
            m_loc = _solve_mach_from_area(a_local, gamma, supersonic=True)
            p0_loc = 1.0

        mach_arr.append(m_loc)
        p_arr.append(_p_over_p0(m_loc, gamma) * p0_loc)
        t_arr.append(_t_over_t0(m_loc, gamma))
        p0_arr.append(p0_loc)

    return {
        "x_norm": xs,
        "area_over_at": area_arr,
        "mach": mach_arr,
        "p_over_p0": p_arr,
        "t_over_t0": t_arr,
        "p0_over_p01": p0_arr,
        "x_throat": x_throat,
        "x_shock": x_shock,
        "regime": state["regime"],
    }