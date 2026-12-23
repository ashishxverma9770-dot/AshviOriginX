import math


def max_prandtl_meyer_rad(gamma: float = 1.4) -> float:
    """Return theoretical maximum Prandtl-Meyer turning angle (radians) as M -> infinity."""
    if not math.isfinite(gamma) or gamma < 1.01 or gamma > 2.0:
        raise ValueError("Specific heat ratio (gamma) must be between 1.01 and 2.0.")
    k = math.sqrt((gamma + 1.0) / (gamma - 1.0))
    return 0.5 * math.pi * (k - 1.0)


def prandtl_meyer_rad(mach: float, gamma: float = 1.4) -> float:
    """Compute Prandtl-Meyer function nu(M) in radians for M >= 1."""
    if not math.isfinite(gamma) or gamma < 1.01 or gamma > 2.0:
        raise ValueError("Specific heat ratio (gamma) must be between 1.01 and 2.0.")
    if not math.isfinite(mach) or mach < 1.0:
        raise ValueError("Mach number must be a finite value >= 1.0.")
    if math.isclose(mach, 1.0, abs_tol=1e-12):
        return 0.0

    k = math.sqrt((gamma + 1.0) / (gamma - 1.0))
    m_term = math.sqrt(mach * mach - 1.0)
    return k * math.atan(m_term / k) - math.atan(m_term)


def mach_from_prandtl_meyer_rad(nu_rad: float, gamma: float = 1.4) -> float:
    """Invert Prandtl-Meyer function nu(M) -> M using monotonic bracketing and bisection."""
    nu_max_rad = max_prandtl_meyer_rad(gamma)
    if not math.isfinite(nu_rad) or nu_rad < 0.0 or nu_rad >= nu_max_rad:
        raise ValueError("Target Prandtl-Meyer angle must lie in [0, nu_max).")
    if math.isclose(nu_rad, 0.0, abs_tol=1e-13):
        return 1.0

    low = 1.0
    high = 2.0
    while prandtl_meyer_rad(high, gamma) < nu_rad:
        low = high
        high *= 2.0
        if high > 1e9:
            raise ValueError(
                "Target Prandtl-Meyer angle is too close to the theoretical vacuum limit."
            )

    for _ in range(100):
        mid = 0.5 * (low + high)
        val = prandtl_meyer_rad(mid, gamma)
        if abs(val - nu_rad) < 1e-13 or (high - low) <= 1e-12 * max(1.0, mid):
            return mid
        if val < nu_rad:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def _classify_expansion_regime(mach2: float, theta_deg: float) -> str:
    if math.isclose(theta_deg, 0.0, abs_tol=1e-9):
        return "Zero-Deflection Limit (Mach Wave)"
    if mach2 < 5.0:
        return "Supersonic Expansion Fan"
    return "Hypersonic Expansion Fan"


def calculate_prandtl_meyer(
    mach1: float,
    theta_deg: float,
    gamma: float = 1.4,
) -> dict:
    """Calculate 2D steady isentropic Prandtl-Meyer expansion fan relations."""
    if not math.isfinite(mach1) or mach1 < 1.0 or mach1 > 50.0:
        raise ValueError("Upstream Mach number (M1) must be between 1.0 and 50.0.")
    if not math.isfinite(theta_deg) or theta_deg < 0.0 or theta_deg >= 360.0:
        raise ValueError("Expansion turning angle (theta) must be in [0, 360) degrees.")
    if not math.isfinite(gamma) or gamma < 1.01 or gamma > 2.0:
        raise ValueError("Specific heat ratio (gamma) must be between 1.01 and 2.0.")

    nu1_rad = prandtl_meyer_rad(mach1, gamma)
    nu_max_rad = max_prandtl_meyer_rad(gamma)
    theta_max_rad = max(0.0, nu_max_rad - nu1_rad)

    mu1_rad = math.asin(min(1.0, 1.0 / mach1))
    mu1_deg = math.degrees(mu1_rad)
    nu1_deg = math.degrees(nu1_rad)
    nu_max_deg = math.degrees(nu_max_rad)
    theta_max_deg = math.degrees(theta_max_rad)

    base = {
        "mach1": round(mach1, 6),
        "theta_deg": round(theta_deg, 4),
        "gamma": round(gamma, 4),
        "mu1_deg": round(mu1_deg, 4),
        "nu1_deg": round(nu1_deg, 4),
        "nu_max_deg": round(nu_max_deg, 4),
        "theta_max_deg": round(theta_max_deg, 4),
        "integrity_badge": "Analytical",
        "reference": "NACA Report 1135 / Anderson, Modern Compressible Flow",
        "assumptions": (
            "2D steady, adiabatic, isentropic Prandtl-Meyer expansion around a sharp "
            "convex corner in a calorically perfect gas."
        ),
    }

    # Theoretical vacuum limit check (theta >= nu_max - nu1)
    if theta_deg >= theta_max_deg - 1e-6:
        base.update(
            {
                "within_limit": False,
                "regime": "Exceeds Maximum Turning Limit (Vacuum Limit)",
                "message": (
                    f"Turning angle theta = {theta_deg:.2f}° meets or exceeds the maximum "
                    f"isentropic limit ({theta_max_deg:.2f}°) for M1 = {mach1:.2f} "
                    f"(gamma = {gamma:.2f}). Inviscid theory approaches vacuum (M2 → ∞, p2 → 0)."
                ),
                "nu2_deg": None,
                "mach2": None,
                "mu2_deg": None,
                "leading_wave_deg": round(mu1_deg, 4),
                "trailing_wave_deg": None,
                "fan_spread_deg": None,
                "t2_over_t1": None,
                "p2_over_p1": None,
                "rho2_over_rho1": None,
                "a2_over_a1": None,
                "v2_over_v1": None,
                "q2_over_q1": None,
                "t02_over_t01": 1.0,
                "p02_over_p01": 1.0,
                "entropy_rise_ds_over_r": 0.0,
            }
        )
        return base

    if theta_deg == 0.0:
        mach2 = mach1
        nu2_rad = nu1_rad
        mu2_deg = mu1_deg
        t2_over_t1 = 1.0
        p2_over_p1 = 1.0
        rho2_over_rho1 = 1.0
        a2_over_a1 = 1.0
        v2_over_v1 = 1.0
        q2_over_q1 = 1.0
        trailing_wave_deg = mu1_deg
        fan_spread_deg = 0.0
    else:
        nu2_rad = nu1_rad + math.radians(theta_deg)
        try:
            mach2 = mach_from_prandtl_meyer_rad(nu2_rad, gamma)
        except ValueError as exc:
            base.update(
                {
                    "within_limit": False,
                    "regime": "Exceeds Numerical Vacuum Limit",
                    "message": str(exc),
                    "nu2_deg": round(math.degrees(nu2_rad), 4),
                    "mach2": None,
                    "mu2_deg": None,
                    "leading_wave_deg": round(mu1_deg, 4),
                    "trailing_wave_deg": None,
                    "fan_spread_deg": None,
                    "t2_over_t1": None,
                    "p2_over_p1": None,
                    "rho2_over_rho1": None,
                    "a2_over_a1": None,
                    "v2_over_v1": None,
                    "q2_over_q1": None,
                    "t02_over_t01": 1.0,
                    "p02_over_p01": 1.0,
                    "entropy_rise_ds_over_r": 0.0,
                }
            )
            return base

        mu2_deg = math.degrees(math.asin(min(1.0, 1.0 / mach2)))
        trailing_wave_deg = mu2_deg - theta_deg
        fan_spread_deg = theta_deg + mu1_deg - mu2_deg

        # Log-space isentropic ratios across the fan (T0 and p0 remain constant)
        half_gm1 = 0.5 * (gamma - 1.0)
        log_f1 = math.log(1.0 + half_gm1 * mach1 * mach1)
        log_f2 = math.log(1.0 + half_gm1 * mach2 * mach2)
        log_t_ratio = log_f1 - log_f2
        gm1 = gamma - 1.0

        t2_over_t1 = math.exp(log_t_ratio)
        p2_over_p1 = math.exp((gamma / gm1) * log_t_ratio)
        rho2_over_rho1 = math.exp((1.0 / gm1) * log_t_ratio)
        a2_over_a1 = math.sqrt(t2_over_t1)
        v2_over_v1 = (mach2 / mach1) * a2_over_a1
        q2_over_q1 = p2_over_p1 * (mach2 / mach1) * (mach2 / mach1)

    base.update(
        {
            "within_limit": True,
            "regime": _classify_expansion_regime(mach2, theta_deg),
            "message": None,
            "nu2_deg": round(math.degrees(nu2_rad), 4),
            "mach2": round(mach2, 6),
            "mu2_deg": round(mu2_deg, 4),
            "leading_wave_deg": round(mu1_deg, 4),
            "trailing_wave_deg": round(trailing_wave_deg, 4),
            "fan_spread_deg": round(fan_spread_deg, 4),
            "t2_over_t1": t2_over_t1,
            "p2_over_p1": p2_over_p1,
            "rho2_over_rho1": rho2_over_rho1,
            "a2_over_a1": round(a2_over_a1, 6),
            "v2_over_v1": round(v2_over_v1, 6),
            "q2_over_q1": q2_over_q1,
            "t02_over_t01": 1.0,
            "p02_over_p01": 1.0,
            "entropy_rise_ds_over_r": 0.0,
        }
    )
    return base