import math
from typing import Literal


def _validate_gamma(gamma: float) -> None:
    if not math.isfinite(gamma) or gamma < 1.01 or gamma > 2.0:
        raise ValueError("Specific heat ratio (gamma) must be between 1.01 and 2.0.")


def _validate_mach(mach: float) -> None:
    if not math.isfinite(mach) or mach < 0.01 or mach > 50.0:
        raise ValueError("Mach number (M) must be between 0.01 and 50.0.")


def max_supersonic_fanno_parameter(gamma: float = 1.4) -> float:
    """Return asymptotic limit of 4fL*/D as M -> infinity."""
    _validate_gamma(gamma)
    return (-1.0 / gamma) + ((gamma + 1.0) / (2.0 * gamma)) * math.log(
        (gamma + 1.0) / (gamma - 1.0)
    )


def fanno_parameter(mach: float, gamma: float = 1.4) -> float:
    """Compute dimensionless Fanno friction parameter 4fL*/D for M > 0."""
    _validate_gamma(gamma)
    if not math.isfinite(mach) or mach <= 0.0:
        raise ValueError("Mach number must be a finite value > 0.")
    if math.isclose(mach, 1.0, abs_tol=1e-12):
        return 0.0

    m2 = mach * mach
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    denom = 2.0 + gm1 * m2
    term1 = (1.0 - m2) / (gamma * m2)
    # Use log1p for accuracy near M = 1: (gp1*m2)/denom - 1 = 2*(m2 - 1)/denom
    term2 = (gp1 / (2.0 * gamma)) * math.log1p(2.0 * (m2 - 1.0) / denom)
    return max(0.0, term1 + term2)


def mach_from_fanno_parameter(
    target_fld: float,
    gamma: float = 1.4,
    branch: Literal["subsonic", "supersonic"] = "subsonic",
) -> float:
    """Invert 4fL*/D -> Mach number on either subsonic (0 < M <= 1) or supersonic (M >= 1) branch."""
    _validate_gamma(gamma)
    if not math.isfinite(target_fld) or target_fld < 0.0:
        raise ValueError("Friction parameter (4fL*/D) must be a finite value >= 0.")
    if branch not in ("subsonic", "supersonic"):
        raise ValueError("branch must be 'subsonic' or 'supersonic'.")
    if math.isclose(target_fld, 0.0, abs_tol=1e-13):
        return 1.0

    if branch == "subsonic":
        high = 1.0
        low = 0.5
        while fanno_parameter(low, gamma) < target_fld:
            high = low
            low *= 0.5
            if low < 1e-6:
                raise ValueError(
                    "Target 4fL*/D exceeds the lower numerical bracket for subsonic flow."
                )

        for _ in range(120):
            mid = 0.5 * (low + high)
            val = fanno_parameter(mid, gamma)
            if abs(val - target_fld) < 1e-12 or (high - low) <= 1e-12 * max(1.0, mid):
                return mid
            if val > target_fld:
                low = mid
            else:
                high = mid
        return 0.5 * (low + high)

    fld_max = max_supersonic_fanno_parameter(gamma)
    if target_fld >= fld_max:
        raise ValueError(
            f"Target 4fL*/D ({target_fld:.4f}) must be less than the supersonic "
            f"asymptotic limit ({fld_max:.4f}) for gamma = {gamma:.2f}."
        )

    low = 1.0
    high = 2.0
    while fanno_parameter(high, gamma) < target_fld:
        low = high
        high *= 2.0
        if high > 1e9:
            raise ValueError(
                "Target 4fL*/D is too close to the supersonic asymptotic limit."
            )

    for _ in range(120):
        mid = 0.5 * (low + high)
        val = fanno_parameter(mid, gamma)
        if abs(val - target_fld) < 1e-12 or (high - low) <= 1e-12 * max(1.0, mid):
            return mid
        if val < target_fld:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _fanno_state_ratios(mach: float, gamma: float) -> dict:
    """Compute raw Fanno state ratios relative to sonic (*) condition."""
    if math.isclose(mach, 1.0, abs_tol=1e-12):
        return {
            "t_over_tstar": 1.0,
            "p_over_pstar": 1.0,
            "rho_over_rhostar": 1.0,
            "v_over_vstar": 1.0,
            "log_p0_ratio": 0.0,
            "p0_over_p0star": 1.0,
            "impulse_over_istar": 1.0,
            "fld_star": 0.0,
            "ds_to_sonic": 0.0,
        }

    m2 = mach * mach
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    term = 2.0 + gm1 * m2

    t_over_tstar = gp1 / term
    p_over_pstar = (1.0 / mach) * math.sqrt(t_over_tstar)
    rho_over_rhostar = (1.0 / mach) * math.sqrt(term / gp1)
    v_over_vstar = mach * math.sqrt(t_over_tstar)

    log_p0_ratio = -math.log(mach) + (gp1 / (2.0 * gm1)) * math.log(term / gp1)
    p0_over_p0star = math.exp(log_p0_ratio)
    impulse_over_istar = p_over_pstar * ((1.0 + gamma * m2) / gp1)
    fld_star = fanno_parameter(mach, gamma)

    return {
        "t_over_tstar": t_over_tstar,
        "p_over_pstar": p_over_pstar,
        "rho_over_rhostar": rho_over_rhostar,
        "v_over_vstar": v_over_vstar,
        "log_p0_ratio": log_p0_ratio,
        "p0_over_p0star": p0_over_p0star,
        "impulse_over_istar": impulse_over_istar,
        "fld_star": fld_star,
        "ds_to_sonic": max(0.0, log_p0_ratio),
    }


def _classify_fanno_regime(mach: float) -> str:
    if math.isclose(mach, 1.0, abs_tol=1e-9):
        return "Sonic Choked State (M = 1)"
    if mach < 1.0:
        return "Subsonic Fanno Flow (Accelerating)"
    if mach < 5.0:
        return "Supersonic Fanno Flow (Decelerating)"
    return "Hypersonic Fanno Flow (Decelerating)"


def calculate_fanno_flow(
    mach: float,
    gamma: float = 1.4,
    fld_duct: float | None = None,
) -> dict:
    """Calculate 1D steady adiabatic Fanno flow ratios and optional duct exit state."""
    _validate_mach(mach)
    _validate_gamma(gamma)
    if fld_duct is not None and (not math.isfinite(fld_duct) or fld_duct < 0.0):
        raise ValueError("Duct friction parameter (4fL/D) must be a finite value >= 0.")

    s1 = _fanno_state_ratios(mach, gamma)
    fld_max = max_supersonic_fanno_parameter(gamma)

    duct_analysis: dict | None = None
    if fld_duct is not None:
        if math.isclose(fld_duct, 0.0, abs_tol=1e-12):
            duct_analysis = {
                "fld_duct": 0.0,
                "fld_star_remaining": s1["fld_star"],
                "choked": math.isclose(mach, 1.0, abs_tol=1e-9),
                "message": "Zero duct length (4fL/D = 0): exit state equals inlet state.",
                "mach2": round(mach, 6),
                "t2_over_t1": 1.0,
                "p2_over_p1": 1.0,
                "rho2_over_rho1": 1.0,
                "v2_over_v1": 1.0,
                "p02_over_p01": 1.0,
                "impulse2_over_impulse1": 1.0,
                "entropy_rise_ds_over_r": 0.0,
            }
        elif fld_duct > s1["fld_star"] + 1e-6:
            duct_analysis = {
                "fld_duct": round(fld_duct, 6),
                "fld_star_remaining": None,
                "choked": True,
                "message": (
                    f"Choking exceeded: duct friction 4fL/D = {fld_duct:.4f} exceeds "
                    f"the maximum length to sonic state ({s1['fld_star']:.4f}) at "
                    f"M1 = {mach:.3f}. Subsonic flow lowers inlet Mach; supersonic flow "
                    "develops a normal shock inside the duct."
                ),
                "mach2": None,
                "t2_over_t1": None,
                "p2_over_p1": None,
                "rho2_over_rho1": None,
                "v2_over_v1": None,
                "p02_over_p01": None,
                "impulse2_over_impulse1": None,
                "entropy_rise_ds_over_r": None,
            }
        else:
            remaining = max(0.0, s1["fld_star"] - fld_duct)
            if remaining <= 1e-6:
                mach2 = 1.0
                choked = True
                msg = "Duct reaches exact sonic choking at the exit (M2 = 1.0)."
            else:
                branch: Literal["subsonic", "supersonic"] = (
                    "subsonic" if mach < 1.0 else "supersonic"
                )
                mach2 = mach_from_fanno_parameter(remaining, gamma=gamma, branch=branch)
                choked = False
                msg = None

            s2 = _fanno_state_ratios(mach2, gamma)
            log_p02_p01 = s2["log_p0_ratio"] - s1["log_p0_ratio"]
            duct_analysis = {
                "fld_duct": round(fld_duct, 6),
                "fld_star_remaining": s2["fld_star"],
                "choked": choked,
                "message": msg,
                "mach2": round(mach2, 6),
                "t2_over_t1": s2["t_over_tstar"] / s1["t_over_tstar"],
                "p2_over_p1": s2["p_over_pstar"] / s1["p_over_pstar"],
                "rho2_over_rho1": s2["rho_over_rhostar"] / s1["rho_over_rhostar"],
                "v2_over_v1": s2["v_over_vstar"] / s1["v_over_vstar"],
                "p02_over_p01": math.exp(log_p02_p01),
                "impulse2_over_impulse1": s2["impulse_over_istar"] / s1["impulse_over_istar"],
                "entropy_rise_ds_over_r": max(0.0, -log_p02_p01),
            }

    return {
        "mach": round(mach, 6),
        "gamma": round(gamma, 4),
        "regime": _classify_fanno_regime(mach),
        "t_over_tstar": s1["t_over_tstar"],
        "p_over_pstar": s1["p_over_pstar"],
        "rho_over_rhostar": s1["rho_over_rhostar"],
        "v_over_vstar": s1["v_over_vstar"],
        "p0_over_p0star": s1["p0_over_p0star"],
        "impulse_over_istar": s1["impulse_over_istar"],
        "fld_star": s1["fld_star"],
        "fld_max_supersonic": fld_max,
        "entropy_to_sonic_ds_over_r": s1["ds_to_sonic"],
        "duct_analysis": duct_analysis,
        "integrity_badge": "Analytical",
        "reference": "Shapiro, Dynamics and Thermodynamics of Compressible Fluid Flow / Anderson, Modern Compressible Flow",
        "assumptions": (
            "1D steady, adiabatic, constant-area duct flow with wall friction "
            "(no shaft work, calorically perfect gas)."
        ),
    }