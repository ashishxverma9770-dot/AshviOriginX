import math
from typing import Literal


def _validate_gamma(gamma: float) -> None:
    if not math.isfinite(gamma) or gamma < 1.01 or gamma > 2.0:
        raise ValueError("Specific heat ratio (gamma) must be between 1.01 and 2.0.")


def _validate_mach(mach: float) -> None:
    if not math.isfinite(mach) or mach < 0.01 or mach > 50.0:
        raise ValueError("Mach number (M) must be between 0.01 and 50.0.")


def min_supersonic_t0_ratio(gamma: float = 1.4) -> float:
    """Return asymptotic lower limit of T0/T0* as M -> infinity."""
    _validate_gamma(gamma)
    return 1.0 - (1.0 / (gamma * gamma))


def max_temp_mach(gamma: float = 1.4) -> float:
    """Return Mach number (1/sqrt(gamma)) where static temperature T/T* peaks."""
    _validate_gamma(gamma)
    return 1.0 / math.sqrt(gamma)


def max_temp_ratio(gamma: float = 1.4) -> float:
    """Return maximum static temperature ratio (T/T*)_max at M = 1/sqrt(gamma)."""
    _validate_gamma(gamma)
    return ((gamma + 1.0) ** 2) / (4.0 * gamma)


def rayleigh_t0_ratio(mach: float, gamma: float = 1.4) -> float:
    """Compute dimensionless stagnation temperature ratio T0/T0* for M >= 0."""
    _validate_gamma(gamma)
    if not math.isfinite(mach) or mach < 0.0:
        raise ValueError("Mach number must be a finite value >= 0.")
    if math.isclose(mach, 1.0, abs_tol=1e-12):
        return 1.0

    m2 = mach * mach
    denom = 1.0 + gamma * m2
    return ((gamma + 1.0) * m2 * (2.0 + (gamma - 1.0) * m2)) / (denom * denom)


def mach_from_rayleigh_t0_ratio(
    target_t0_ratio: float,
    gamma: float = 1.4,
    branch: Literal["subsonic", "supersonic"] = "subsonic",
) -> float:
    """Invert T0/T0* -> Mach number on either subsonic (0 < M <= 1) or supersonic (M >= 1) branch."""
    _validate_gamma(gamma)
    if not math.isfinite(target_t0_ratio):
        raise ValueError("Target T0/T0* must be a finite value.")
    if branch not in ("subsonic", "supersonic"):
        raise ValueError("branch must be 'subsonic' or 'supersonic'.")
    if target_t0_ratio > 1.0:
        raise ValueError("Target T0/T0* cannot exceed 1.0 (thermal choking limit).")
    if math.isclose(target_t0_ratio, 1.0, abs_tol=1e-13):
        return 1.0

    root = math.sqrt(max(0.0, 1.0 - target_t0_ratio))
    numer = (gamma + 1.0) * (1.0 + root) - gamma * target_t0_ratio

    if branch == "subsonic":
        if target_t0_ratio <= 0.0:
            raise ValueError("Target T0/T0* must be > 0 for subsonic Rayleigh flow.")
        m2 = target_t0_ratio / numer
        return math.sqrt(m2)

    min_sup = min_supersonic_t0_ratio(gamma)
    if target_t0_ratio <= min_sup:
        raise ValueError(
            f"Target T0/T0* ({target_t0_ratio:.4f}) must be greater than the supersonic "
            f"asymptotic limit ({min_sup:.4f}) for gamma = {gamma:.2f}."
        )

    denom = target_t0_ratio * gamma * gamma - (gamma * gamma - 1.0)
    if denom <= 0.0:
        raise ValueError("Target T0/T0* is too close to the supersonic asymptotic limit.")
    mach = math.sqrt(numer / denom)
    if not math.isfinite(mach) or mach > 1e9:
        raise ValueError("Target T0/T0* is too close to the supersonic asymptotic limit.")
    return mach


def _rayleigh_state_ratios(mach: float, gamma: float) -> dict:
    """Compute raw Rayleigh state ratios relative to sonic (*) condition."""
    if math.isclose(mach, 1.0, abs_tol=1e-12):
        return {
            "t0_over_t0star": 1.0,
            "t_over_tstar": 1.0,
            "p_over_pstar": 1.0,
            "rho_over_rhostar": 1.0,
            "v_over_vstar": 1.0,
            "log_p0_ratio": 0.0,
            "p0_over_p0star": 1.0,
            "impulse_over_istar": 1.0,
            "ds_to_sonic": 0.0,
        }

    m2 = mach * mach
    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    d = 1.0 + gamma * m2
    e = 2.0 + gm1 * m2

    p_over_pstar = gp1 / d
    t_over_tstar = m2 * p_over_pstar * p_over_pstar
    rho_over_rhostar = d / (gp1 * m2)
    v_over_vstar = 1.0 / rho_over_rhostar
    t0_over_t0star = (gp1 * m2 * e) / (d * d)

    log_p0_ratio = math.log(gp1 / d) + (gamma / gm1) * math.log(e / gp1)
    p0_over_p0star = math.exp(log_p0_ratio)
    ds_to_sonic = -(gamma / gm1) * math.log(t0_over_t0star) + log_p0_ratio

    return {
        "t0_over_t0star": t0_over_t0star,
        "t_over_tstar": t_over_tstar,
        "p_over_pstar": p_over_pstar,
        "rho_over_rhostar": rho_over_rhostar,
        "v_over_vstar": v_over_vstar,
        "log_p0_ratio": log_p0_ratio,
        "p0_over_p0star": p0_over_p0star,
        "impulse_over_istar": 1.0,
        "ds_to_sonic": max(0.0, ds_to_sonic),
    }


def _classify_rayleigh_regime(mach: float, gamma: float) -> str:
    if math.isclose(mach, 1.0, abs_tol=1e-9):
        return "Sonic Choked State (M = 1)"
    t_peak_m = max_temp_mach(gamma)
    if mach < t_peak_m:
        return "Subsonic Rayleigh Flow (Heating: M↑, T↑)"
    if mach < 1.0:
        return "Subsonic Rayleigh Flow (Heating: M↑, T↓)"
    if mach < 5.0:
        return "Supersonic Rayleigh Flow (Heating: M↓, T↑)"
    return "Hypersonic Rayleigh Flow (Heating: M↓, T↑)"


def calculate_rayleigh_flow(
    mach: float,
    gamma: float = 1.4,
    t02_over_t01: float | None = None,
) -> dict:
    """Calculate 1D steady frictionless Rayleigh flow ratios and optional heat-transfer exit state."""
    _validate_mach(mach)
    _validate_gamma(gamma)
    if t02_over_t01 is not None and (not math.isfinite(t02_over_t01) or t02_over_t01 <= 0.0):
        raise ValueError("Stagnation temperature ratio (T02/T01) must be a finite value > 0.")

    s1 = _rayleigh_state_ratios(mach, gamma)
    min_sup_t0 = min_supersonic_t0_ratio(gamma)
    t0_max_ratio = 1.0 / s1["t0_over_t0star"]
    t0_min_sup_ratio = min_sup_t0 / s1["t0_over_t0star"] if mach > 1.0 else None

    heat_analysis: dict | None = None
    if t02_over_t01 is not None:
        if math.isclose(t02_over_t01, 1.0, abs_tol=1e-12):
            heat_analysis = {
                "t02_over_t01": 1.0,
                "t0_over_t0star_exit": s1["t0_over_t0star"],
                "heat_mode": "Adiabatic (No Heat Transfer)",
                "choked": math.isclose(mach, 1.0, abs_tol=1e-9),
                "cooling_limit_exceeded": False,
                "message": "No net heat transfer (T02/T01 = 1): exit state equals inlet state.",
                "mach2": round(mach, 6),
                "t2_over_t1": 1.0,
                "p2_over_p1": 1.0,
                "rho2_over_rho1": 1.0,
                "v2_over_v1": 1.0,
                "p02_over_p01": 1.0,
                "impulse2_over_impulse1": 1.0,
                "entropy_change_ds_over_r": 0.0,
            }
        else:
            heat_mode = (
                "Heat Addition (Heating)" if t02_over_t01 > 1.0 else "Heat Rejection (Cooling)"
            )
            target_t0_ratio = s1["t0_over_t0star"] * t02_over_t01

            if math.isclose(mach, 1.0, abs_tol=1e-9) and t02_over_t01 < 1.0:
                heat_analysis = {
                    "t02_over_t01": round(t02_over_t01, 6),
                    "t0_over_t0star_exit": target_t0_ratio,
                    "heat_mode": heat_mode,
                    "choked": False,
                    "cooling_limit_exceeded": False,
                    "message": (
                        "Cooling from exact sonic state (M1 = 1.0) bifurcates into either "
                        "subsonic or supersonic flow depending on downstream back pressure."
                    ),
                    "mach2": None,
                    "t2_over_t1": None,
                    "p2_over_p1": None,
                    "rho2_over_rho1": None,
                    "v2_over_v1": None,
                    "p02_over_p01": None,
                    "impulse2_over_impulse1": None,
                    "entropy_change_ds_over_r": None,
                }
            elif target_t0_ratio > 1.0 + 1e-9:
                heat_analysis = {
                    "t02_over_t01": round(t02_over_t01, 6),
                    "t0_over_t0star_exit": None,
                    "heat_mode": heat_mode,
                    "choked": True,
                    "cooling_limit_exceeded": False,
                    "message": (
                        f"Thermal choking exceeded: T02/T01 = {t02_over_t01:.4f} exceeds "
                        f"the maximum heating ratio ({t0_max_ratio:.4f}) at M1 = {mach:.3f}. "
                        "Subsonic flow lowers inlet Mach; supersonic flow develops a normal "
                        "shock inside the duct."
                    ),
                    "mach2": None,
                    "t2_over_t1": None,
                    "p2_over_p1": None,
                    "rho2_over_rho1": None,
                    "v2_over_v1": None,
                    "p02_over_p01": None,
                    "impulse2_over_impulse1": None,
                    "entropy_change_ds_over_r": None,
                }
            elif mach > 1.0 and target_t0_ratio <= min_sup_t0 + 1e-12:
                heat_analysis = {
                    "t02_over_t01": round(t02_over_t01, 6),
                    "t0_over_t0star_exit": None,
                    "heat_mode": heat_mode,
                    "choked": False,
                    "cooling_limit_exceeded": True,
                    "message": (
                        f"Supersonic cooling limit exceeded: T02/T01 = {t02_over_t01:.4f} "
                        f"is at or below the asymptotic minimum ({t0_min_sup_ratio:.4f}) "
                        f"for M1 = {mach:.3f} (gamma = {gamma:.2f}, M2 → ∞)."
                    ),
                    "mach2": None,
                    "t2_over_t1": None,
                    "p2_over_p1": None,
                    "rho2_over_rho1": None,
                    "v2_over_v1": None,
                    "p02_over_p01": None,
                    "impulse2_over_impulse1": None,
                    "entropy_change_ds_over_r": None,
                }
            else:
                branch: Literal["subsonic", "supersonic"] = (
                    "subsonic" if mach < 1.0 else "supersonic"
                )
                try:
                    if abs(target_t0_ratio - 1.0) <= 1e-9:
                        mach2 = 1.0
                        choked = True
                        msg = "Duct reaches exact thermal choking at the exit (M2 = 1.0)."
                    else:
                        mach2 = mach_from_rayleigh_t0_ratio(
                            target_t0_ratio, gamma=gamma, branch=branch
                        )
                        choked = False
                        msg = None

                    s2 = _rayleigh_state_ratios(mach2, gamma)
                    log_p02_p01 = s2["log_p0_ratio"] - s1["log_p0_ratio"]
                    ds_over_r = (
                        (gamma / (gamma - 1.0)) * math.log(t02_over_t01) - log_p02_p01
                    )
                    heat_analysis = {
                        "t02_over_t01": round(t02_over_t01, 6),
                        "t0_over_t0star_exit": s2["t0_over_t0star"],
                        "heat_mode": heat_mode,
                        "choked": choked,
                        "cooling_limit_exceeded": False,
                        "message": msg,
                        "mach2": round(mach2, 6),
                        "t2_over_t1": s2["t_over_tstar"] / s1["t_over_tstar"],
                        "p2_over_p1": s2["p_over_pstar"] / s1["p_over_pstar"],
                        "rho2_over_rho1": s2["rho_over_rhostar"] / s1["rho_over_rhostar"],
                        "v2_over_v1": s2["v_over_vstar"] / s1["v_over_vstar"],
                        "p02_over_p01": math.exp(log_p02_p01),
                        "impulse2_over_impulse1": 1.0,
                        "entropy_change_ds_over_r": ds_over_r,
                    }
                except ValueError as exc:
                    heat_analysis = {
                        "t02_over_t01": round(t02_over_t01, 6),
                        "t0_over_t0star_exit": None,
                        "heat_mode": heat_mode,
                        "choked": False,
                        "cooling_limit_exceeded": True,
                        "message": str(exc),
                        "mach2": None,
                        "t2_over_t1": None,
                        "p2_over_p1": None,
                        "rho2_over_rho1": None,
                        "v2_over_v1": None,
                        "p02_over_p01": None,
                        "impulse2_over_impulse1": None,
                        "entropy_change_ds_over_r": None,
                    }

    return {
        "mach": round(mach, 6),
        "gamma": round(gamma, 4),
        "regime": _classify_rayleigh_regime(mach, gamma),
        "t0_over_t0star": s1["t0_over_t0star"],
        "t_over_tstar": s1["t_over_tstar"],
        "p_over_pstar": s1["p_over_pstar"],
        "rho_over_rhostar": s1["rho_over_rhostar"],
        "v_over_vstar": s1["v_over_vstar"],
        "p0_over_p0star": s1["p0_over_p0star"],
        "impulse_over_istar": s1["impulse_over_istar"],
        "t0_over_t0star_min_supersonic": min_sup_t0,
        "t02_over_t01_max_choking": t0_max_ratio,
        "t02_over_t01_min_cooling": t0_min_sup_ratio,
        "t_max_mach": round(max_temp_mach(gamma), 6),
        "t_over_tstar_max": max_temp_ratio(gamma),
        "entropy_to_sonic_ds_over_r": s1["ds_to_sonic"],
        "heat_analysis": heat_analysis,
        "integrity_badge": "Analytical",
        "reference": "Shapiro, Dynamics and Thermodynamics of Compressible Fluid Flow / Anderson, Modern Compressible Flow",
        "assumptions": (
            "1D steady, frictionless, constant-area duct flow with heat addition/rejection "
            "(no shaft work, calorically perfect gas)."
        ),
    }