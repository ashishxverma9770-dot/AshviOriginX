import math

from engineering.normal_shock import calculate_normal_shock


def theta_from_beta_rad(beta_rad: float, mach1: float, gamma: float) -> float:
    """Compute flow deflection angle theta (radians) from shock angle beta (radians)."""
    if math.isclose(beta_rad, 0.5 * math.pi, abs_tol=1e-12):
        return 0.0

    sin_b = math.sin(beta_rad)
    cos_b = math.cos(beta_rad)
    m1_sq = mach1 * mach1
    numerator = m1_sq * sin_b * sin_b - 1.0
    if numerator <= 0.0:
        return 0.0

    cos_2b = 1.0 - 2.0 * sin_b * sin_b
    denominator = m1_sq * (gamma + cos_2b) + 2.0
    tan_theta = 2.0 * (cos_b / sin_b) * (numerator / denominator)
    return math.atan(max(0.0, tan_theta))


def max_deflection_point(mach1: float, gamma: float = 1.4) -> tuple[float, float]:
    """Return (beta_max_rad, theta_max_rad) for given M1 and gamma."""
    if math.isclose(mach1, 1.0, abs_tol=1e-9):
        return 0.5 * math.pi, 0.0

    m1_sq = mach1 * mach1
    gp1 = gamma + 1.0
    gm1 = gamma - 1.0
    sin2_mu = 1.0 / m1_sq

    radicand = gp1 * (1.0 + 0.5 * gm1 * m1_sq + (gp1 / 16.0) * m1_sq * m1_sq)
    sin2_beta_max = (1.0 / (gamma * m1_sq)) * (
        0.25 * gp1 * m1_sq - 1.0 + math.sqrt(radicand)
    )
    sin2_beta_max = min(1.0, max(sin2_mu, sin2_beta_max))
    beta_max_rad = math.asin(math.sqrt(sin2_beta_max))
    theta_max_rad = theta_from_beta_rad(beta_max_rad, mach1, gamma)
    return beta_max_rad, theta_max_rad


def _bisect_beta(
    low: float,
    high: float,
    target_theta_rad: float,
    mach1: float,
    gamma: float,
    increasing: bool,
) -> float:
    """Find shock angle beta (rad) via bisection on a monotonic branch."""
    for _ in range(80):
        mid = 0.5 * (low + high)
        val = theta_from_beta_rad(mid, mach1, gamma)
        if abs(val - target_theta_rad) < 1e-13 or abs(high - low) < 1e-13:
            return mid
        if increasing:
            if val < target_theta_rad:
                low = mid
            else:
                high = mid
        else:
            if val > target_theta_rad:
                low = mid
            else:
                high = mid
    return 0.5 * (low + high)


def _classify_downstream_mach(mach2: float) -> str:
    if math.isclose(mach2, 1.0, abs_tol=1e-4):
        return "Sonic (M2 ≈ 1)"
    if mach2 < 1.0:
        return "Subsonic Downstream"
    if mach2 < 5.0:
        return "Supersonic Downstream"
    return "Hypersonic Downstream"


def _solve_branch(
    mach1: float,
    theta_rad: float,
    beta_rad: float,
    gamma: float,
    branch_name: str,
) -> dict:
    mn1 = min(50.0, max(1.0, mach1 * math.sin(beta_rad)))
    ns = calculate_normal_shock(mn1, gamma=gamma)

    diff_rad = beta_rad - theta_rad
    sin_diff = math.sin(diff_rad)
    mach2 = ns["mach2"] / sin_diff if sin_diff > 1e-12 else 0.0

    # Normal shock limit (beta = 90 deg, theta = 0 deg) avoids cos(pi/2)/cos(pi/2) noise
    if math.isclose(beta_rad, 0.5 * math.pi, abs_tol=1e-9) and math.isclose(
        theta_rad, 0.0, abs_tol=1e-9
    ):
        v2_over_v1 = 1.0 / ns["u1_over_u2"]
    else:
        v2_over_v1 = math.cos(beta_rad) / math.cos(diff_rad)

    return {
        "branch": branch_name,
        "beta_deg": round(math.degrees(beta_rad), 4),
        "mn1": round(mn1, 6),
        "mn2": ns["mach2"],
        "mach2": round(mach2, 6),
        "downstream_regime": _classify_downstream_mach(mach2),
        "p2_over_p1": ns["p2_over_p1"],
        "rho2_over_rho1": ns["rho2_over_rho1"],
        "t2_over_t1": ns["t2_over_t1"],
        "a2_over_a1": ns["a2_over_a1"],
        "v2_over_v1": round(v2_over_v1, 6),
        "p02_over_p01": ns["p02_over_p01"],
        "t02_over_t01": 1.0,
        "entropy_rise_ds_over_r": ns["entropy_rise_ds_over_r"],
        "shock_strength": ns["shock_strength"],
    }


def calculate_oblique_shock(
    mach1: float,
    theta_deg: float,
    gamma: float = 1.4,
) -> dict:
    """Calculate 2D steady oblique shock relations using theta-beta-M equations."""
    if not math.isfinite(mach1) or mach1 < 1.0 or mach1 > 50.0:
        raise ValueError("Upstream Mach number (M1) must be between 1.0 and 50.0.")
    if not math.isfinite(theta_deg) or theta_deg < 0.0 or theta_deg >= 90.0:
        raise ValueError("Deflection angle (theta) must be in [0, 90) degrees.")
    if not math.isfinite(gamma) or gamma < 1.01 or gamma > 2.0:
        raise ValueError("Specific heat ratio (gamma) must be between 1.01 and 2.0.")

    mu_rad = math.asin(min(1.0, 1.0 / mach1))
    mu_deg = math.degrees(mu_rad)
    beta_max_rad, theta_max_rad = max_deflection_point(mach1, gamma)
    theta_max_deg = math.degrees(theta_max_rad)
    beta_max_deg = math.degrees(beta_max_rad)

    base = {
        "mach1": round(mach1, 6),
        "theta_deg": round(theta_deg, 4),
        "gamma": round(gamma, 4),
        "mach_angle_deg": round(mu_deg, 4),
        "theta_max_deg": round(theta_max_deg, 4),
        "beta_at_theta_max_deg": round(beta_max_deg, 4),
        "integrity_badge": "Analytical",
        "reference": "NACA Report 1135 / Anderson, Modern Compressible Flow",
        "assumptions": "2D steady, adiabatic oblique shock over a straight wedge in a calorically perfect gas.",
    }

    # Detached bow shock check
    if theta_deg > theta_max_deg + 1e-6:
        base.update(
            {
                "attached": False,
                "is_max_deflection": False,
                "regime": "Detached Bow Shock (theta > theta_max)",
                "message": (
                    f"No attached oblique shock solution for theta = {theta_deg:.2f}° at "
                    f"M1 = {mach1:.2f} (theta_max = {theta_max_deg:.2f}°). A detached bow shock forms."
                ),
                "weak_solution": None,
                "strong_solution": None,
            }
        )
        return base

    # Exact maximum deflection point (weak and strong branches merge)
    if abs(theta_deg - theta_max_deg) <= 1e-6:
        theta_rad = theta_max_rad
        merged = _solve_branch(mach1, theta_rad, beta_max_rad, gamma, "Max Deflection")
        base.update(
            {
                "attached": True,
                "is_max_deflection": True,
                "regime": "Attached Oblique Shock (Maximum Deflection)",
                "message": "Weak and strong shock solutions coincide at theta_max.",
                "weak_solution": merged,
                "strong_solution": merged,
            }
        )
        return base

    # Standard attached case (0 <= theta < theta_max)
    if theta_deg == 0.0:
        beta_weak_rad = mu_rad
        beta_strong_rad = 0.5 * math.pi
        theta_rad = 0.0
        regime = "Zero-Deflection Limits (Mach Wave / Normal Shock)"
    else:
        theta_rad = math.radians(theta_deg)
        beta_weak_rad = _bisect_beta(
            mu_rad, beta_max_rad, theta_rad, mach1, gamma, increasing=True
        )
        beta_strong_rad = _bisect_beta(
            beta_max_rad, 0.5 * math.pi, theta_rad, mach1, gamma, increasing=False
        )
        regime = "Attached Oblique Shock"

    base.update(
        {
            "attached": True,
            "is_max_deflection": False,
            "regime": regime,
            "message": None,
            "weak_solution": _solve_branch(mach1, theta_rad, beta_weak_rad, gamma, "Weak"),
            "strong_solution": _solve_branch(
                mach1, theta_rad, beta_strong_rad, gamma, "Strong"
            ),
        }
    )
    return base