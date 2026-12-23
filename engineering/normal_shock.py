import math


def classify_shock_regime(mach1: float) -> str:
    """Classify normal shock regime from upstream Mach number."""
    if math.isclose(mach1, 1.0, abs_tol=1e-9):
        return "Acoustic Limit (M1 = 1)"
    if mach1 < 1.2:
        return "Transonic Normal Shock"
    if mach1 < 5.0:
        return "Supersonic Normal Shock"
    return "Hypersonic Normal Shock"


def calculate_normal_shock(mach1: float, gamma: float = 1.4) -> dict:
    """Calculate 1D steady normal shock relations for a calorically perfect gas."""
    if not math.isfinite(mach1) or mach1 < 1.0 or mach1 > 50.0:
        raise ValueError("Upstream Mach number (M1) must be a finite number between 1.0 and 50.0.")
    if not math.isfinite(gamma) or gamma < 1.01 or gamma > 2.0:
        raise ValueError("Specific heat ratio (gamma) must be between 1.01 and 2.0.")

    gm1 = gamma - 1.0
    gp1 = gamma + 1.0
    m1_sq = mach1 * mach1

    # Downstream Mach number (M2)
    m2_sq = (1.0 + 0.5 * gm1 * m1_sq) / (gamma * m1_sq - 0.5 * gm1)
    mach2 = math.sqrt(max(0.0, m2_sq))

    # Static property ratios across the shock
    p2_over_p1 = 1.0 + (2.0 * gamma / gp1) * (m1_sq - 1.0)
    rho2_over_rho1 = (gp1 * m1_sq) / (2.0 + gm1 * m1_sq)
    t2_over_t1 = p2_over_p1 / rho2_over_rho1
    a2_over_a1 = math.sqrt(t2_over_t1)

    # Log-space stagnation pressure ratios (avoids overflow at high M1, low gamma)
    log_p02_over_p01 = (
        (gamma / gm1) * math.log(rho2_over_rho1)
        - (1.0 / gm1) * math.log(p2_over_p1)
    )
    p02_over_p01 = min(1.0, math.exp(log_p02_over_p01))
    entropy_rise_ds_over_r = max(0.0, -log_p02_over_p01)

    # Rayleigh Pitot ratio (p02 / p1)
    log_p02_over_p1 = (
        (gamma / gm1) * math.log(1.0 + 0.5 * gm1 * m2_sq)
        + math.log(p2_over_p1)
    )
    p02_over_p1 = math.exp(log_p02_over_p1)

    shock_strength = p2_over_p1 - 1.0

    return {
        "mach1": round(mach1, 6),
        "gamma": round(gamma, 4),
        "regime": classify_shock_regime(mach1),
        "mach2": round(mach2, 6),
        "p2_over_p1": p2_over_p1,
        "rho2_over_rho1": round(rho2_over_rho1, 6),
        "u1_over_u2": round(rho2_over_rho1, 6),
        "t2_over_t1": round(t2_over_t1, 6),
        "a2_over_a1": round(a2_over_a1, 6),
        "p02_over_p01": p02_over_p01,
        "p02_over_p1": p02_over_p1,
        "t02_over_t01": 1.0,
        "entropy_rise_ds_over_r": round(entropy_rise_ds_over_r, 6),
        "shock_strength": round(shock_strength, 6),
        "integrity_badge": "Analytical",
        "reference": "NACA Report 1135 / Anderson, Modern Compressible Flow",
        "assumptions": "1D steady, adiabatic normal shock in a calorically perfect ideal gas (M1 >= 1).",
    }