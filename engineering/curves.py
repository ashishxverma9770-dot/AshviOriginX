import math

from engineering.atmosphere import calculate_isa_1976
from engineering.compressible import calculate_isentropic_flow
from engineering.fanno import (
    calculate_fanno_flow,
    max_supersonic_fanno_parameter,
)
from engineering.normal_shock import calculate_normal_shock
from engineering.oblique_shock import (
    max_deflection_point,
    theta_from_beta_rad,
)
from engineering.prandtl_meyer import (
    calculate_prandtl_meyer,
    max_prandtl_meyer_rad,
    prandtl_meyer_rad,
)
from engineering.rayleigh import (
    calculate_rayleigh_flow,
    max_temp_mach,
    max_temp_ratio,
    min_supersonic_t0_ratio,
)


def _validate_gamma(gamma: float) -> None:
    if not math.isfinite(gamma) or gamma < 1.01 or gamma > 2.0:
        raise ValueError("Specific heat ratio (gamma) must be between 1.01 and 2.0.")


def _validate_points(points: int) -> None:
    if isinstance(points, bool) or not isinstance(points, int) or points < 10 or points > 500:
        raise ValueError("points must be an integer between 10 and 500.")


def _linspace(start: float, stop: float, count: int) -> list[float]:
    step = (stop - start) / (count - 1)
    return [start + i * step for i in range(count - 1)] + [stop]


def _merge_special_points(
    values: list[float],
    special_points: list[float],
) -> list[float]:
    """Sort values, deduplicate within 1e-9, and snap matching entries to exact special points."""
    merged: list[float] = []
    for val in sorted(values + special_points):
        if not merged or abs(val - merged[-1]) > 1e-9:
            merged.append(val)
        else:
            for sp in special_points:
                if math.isclose(val, sp, abs_tol=1e-9):
                    merged[-1] = sp
                    break
    return merged


def generate_atmosphere_curve(
    max_alt_m: float = 86000.0,
    points: int = 87,
) -> dict:
    """Sample ISA 1976 atmospheric profiles from sea level up to max_alt_m."""
    if not math.isfinite(max_alt_m) or max_alt_m < 100.0 or max_alt_m > 86000.0:
        raise ValueError("max_alt_m must be between 100 and 86,000 meters.")
    _validate_points(points)

    altitudes_m = _linspace(0.0, max_alt_m, points)

    alt_m_out: list[float] = []
    alt_ft_out: list[float] = []
    temp_k_out: list[float] = []
    press_pa_out: list[float] = []
    rho_out: list[float] = []
    a_out: list[float] = []
    theta_out: list[float] = []
    delta_out: list[float] = []
    sigma_out: list[float] = []

    for z in altitudes_m:
        res = calculate_isa_1976(z)
        alt_m_out.append(round(z, 2))
        alt_ft_out.append(round(z / 0.3048, 2))
        temp_k_out.append(res["temperature_K"])
        press_pa_out.append(res["pressure_Pa"])
        rho_out.append(res["density_kg_m3"])
        a_out.append(res["speed_of_sound_m_s"])
        theta_out.append(res["temperature_ratio"])
        delta_out.append(res["pressure_ratio"])
        sigma_out.append(res["density_ratio"])

    return {
        "max_alt_m": round(max_alt_m, 2),
        "altitude_m": alt_m_out,
        "altitude_ft": alt_ft_out,
        "temperature_K": temp_k_out,
        "pressure_Pa": press_pa_out,
        "density_kg_m3": rho_out,
        "speed_of_sound_m_s": a_out,
        "temperature_ratio": theta_out,
        "pressure_ratio": delta_out,
        "density_ratio": sigma_out,
    }


def generate_isentropic_curve(
    gamma: float = 1.4,
    max_mach: float = 5.0,
    points: int = 101,
) -> dict:
    """Sample 1D isentropic flow relations from M = 0 to max_mach (includes exact M = 1)."""
    _validate_gamma(gamma)
    if not math.isfinite(max_mach) or max_mach < 0.5 or max_mach > 50.0:
        raise ValueError("max_mach must be between 0.5 and 50.0.")
    _validate_points(points)

    raw_machs = _linspace(0.0, max_mach, points)
    if max_mach >= 1.0:
        raw_machs.append(1.0)

    machs: list[float] = []
    for m in sorted(raw_machs):
        if not machs or abs(m - machs[-1]) > 1e-9:
            machs.append(m)
        elif math.isclose(m, 1.0, abs_tol=1e-9):
            machs[-1] = 1.0

    t_out: list[float] = []
    p_out: list[float] = []
    rho_out: list[float] = []
    area_out: list[float | None] = []
    mu_out: list[float | None] = []
    nu_out: list[float | None] = []

    for m in machs:
        res = calculate_isentropic_flow(m, gamma=gamma)
        t_out.append(res["t_over_t0"])
        p_out.append(res["p_over_p0"])
        rho_out.append(res["rho_over_rho0"])
        area_out.append(res["area_ratio_A_over_Astar"])
        mu_out.append(res["mach_angle_deg"])
        nu_out.append(res["prandtl_meyer_deg"])

    return {
        "gamma": round(gamma, 4),
        "max_mach": round(max_mach, 4),
        "mach": [round(m, 6) for m in machs],
        "t_over_t0": t_out,
        "p_over_p0": p_out,
        "rho_over_rho0": rho_out,
        "area_ratio_A_over_Astar": area_out,
        "mach_angle_deg": mu_out,
        "prandtl_meyer_deg": nu_out,
    }


def generate_normal_shock_curve(
    gamma: float = 1.4,
    max_mach1: float = 5.0,
    points: int = 81,
) -> dict:
    """Sample 1D normal shock relations from M1 = 1.0 to max_mach1."""
    _validate_gamma(gamma)
    if not math.isfinite(max_mach1) or max_mach1 < 1.1 or max_mach1 > 50.0:
        raise ValueError("max_mach1 must be between 1.1 and 50.0.")
    _validate_points(points)

    mach1_values = _linspace(1.0, max_mach1, points)

    m2_out: list[float] = []
    p2p1_out: list[float] = []
    r2r1_out: list[float] = []
    t2t1_out: list[float] = []
    p02p01_out: list[float] = []
    p02p1_out: list[float] = []
    ds_out: list[float] = []

    for m1 in mach1_values:
        res = calculate_normal_shock(m1, gamma=gamma)
        m2_out.append(res["mach2"])
        p2p1_out.append(res["p2_over_p1"])
        r2r1_out.append(res["rho2_over_rho1"])
        t2t1_out.append(res["t2_over_t1"])
        p02p01_out.append(res["p02_over_p01"])
        p02p1_out.append(res["p02_over_p1"])
        ds_out.append(res["entropy_rise_ds_over_r"])

    return {
        "gamma": round(gamma, 4),
        "max_mach1": round(max_mach1, 4),
        "mach1": [round(m1, 6) for m1 in mach1_values],
        "mach2": m2_out,
        "p2_over_p1": p2p1_out,
        "rho2_over_rho1": r2r1_out,
        "t2_over_t1": t2t1_out,
        "p02_over_p01": p02p01_out,
        "p02_over_p1": p02p1_out,
        "entropy_rise_ds_over_r": ds_out,
    }


def generate_oblique_polar_curve(
    mach1: float = 2.0,
    gamma: float = 1.4,
    points: int = 121,
) -> dict:
    """Sample theta-beta-M curve from Mach angle (mu) to 90 deg, including exact theta_max peak."""
    if not math.isfinite(mach1) or mach1 < 1.0 or mach1 > 50.0:
        raise ValueError("Upstream Mach number (M1) must be between 1.0 and 50.0.")
    _validate_gamma(gamma)
    _validate_points(points)

    if math.isclose(mach1, 1.0, abs_tol=1e-9):
        return {
            "mach1": round(mach1, 6),
            "gamma": round(gamma, 4),
            "mach_angle_deg": 90.0,
            "theta_max_deg": 0.0,
            "beta_at_theta_max_deg": 90.0,
            "beta_deg": [90.0],
            "theta_deg": [0.0],
            "branch": ["max"],
        }

    mu_rad = math.asin(min(1.0, 1.0 / mach1))
    beta_max_rad, theta_max_rad = max_deflection_point(mach1, gamma)

    raw_betas = _linspace(mu_rad, 0.5 * math.pi, points) + [beta_max_rad]
    dedup_betas: list[float] = []
    for b in sorted(raw_betas):
        if not dedup_betas or abs(b - dedup_betas[-1]) > 1e-9:
            dedup_betas.append(b)
        elif math.isclose(b, beta_max_rad, abs_tol=1e-9):
            dedup_betas[-1] = beta_max_rad

    beta_deg_out: list[float] = []
    theta_deg_out: list[float] = []
    branch_out: list[str] = []

    for b in dedup_betas:
        theta_rad = theta_from_beta_rad(b, mach1, gamma)
        beta_deg_out.append(round(math.degrees(b), 6))
        theta_deg_out.append(round(math.degrees(theta_rad), 6))
        if math.isclose(b, beta_max_rad, abs_tol=1e-9):
            branch_out.append("max")
        elif b < beta_max_rad:
            branch_out.append("weak")
        else:
            branch_out.append("strong")

    return {
        "mach1": round(mach1, 6),
        "gamma": round(gamma, 4),
        "mach_angle_deg": round(math.degrees(mu_rad), 4),
        "theta_max_deg": round(math.degrees(theta_max_rad), 4),
        "beta_at_theta_max_deg": round(math.degrees(beta_max_rad), 4),
        "beta_deg": beta_deg_out,
        "theta_deg": theta_deg_out,
        "branch": branch_out,
    }


def generate_prandtl_meyer_curve(
    mach1: float = 2.0,
    gamma: float = 1.4,
    max_theta_deg: float | None = None,
    points: int = 101,
) -> dict:
    """Sample Prandtl-Meyer expansion fan properties from theta = 0 deg up to max_theta_deg."""
    if not math.isfinite(mach1) or mach1 < 1.0 or mach1 > 50.0:
        raise ValueError("Upstream Mach number (M1) must be between 1.0 and 50.0.")
    _validate_gamma(gamma)
    _validate_points(points)

    nu1_rad = prandtl_meyer_rad(mach1, gamma)
    nu_max_rad = max_prandtl_meyer_rad(gamma)
    theta_max_rad = max(0.0, nu_max_rad - nu1_rad)

    mu1_deg = math.degrees(math.asin(min(1.0, 1.0 / mach1)))
    nu1_deg = math.degrees(nu1_rad)
    nu_max_deg = math.degrees(nu_max_rad)
    theta_max_deg = math.degrees(theta_max_rad)

    safe_limit_deg = min(359.99, theta_max_deg - 1e-3)
    if max_theta_deg is None:
        upper_theta_deg = min(60.0, theta_max_deg * 0.90)
    else:
        if (
            not math.isfinite(max_theta_deg)
            or max_theta_deg < 0.1
            or max_theta_deg > safe_limit_deg
        ):
            raise ValueError(
                f"max_theta_deg must be between 0.1 and {safe_limit_deg:.4f} degrees "
                f"for M1 = {mach1:.2f}, gamma = {gamma:.2f}."
            )
        upper_theta_deg = max_theta_deg

    thetas = _linspace(0.0, upper_theta_deg, points)

    theta_out: list[float] = []
    m2_out: list[float | None] = []
    mu2_out: list[float | None] = []
    nu2_out: list[float | None] = []
    p_out: list[float | None] = []
    t_out: list[float | None] = []
    rho_out: list[float | None] = []
    v_out: list[float | None] = []
    spread_out: list[float | None] = []

    for th in thetas:
        res = calculate_prandtl_meyer(mach1, th, gamma=gamma)
        theta_out.append(round(th, 6))
        m2_out.append(res["mach2"])
        mu2_out.append(res["mu2_deg"])
        nu2_out.append(res["nu2_deg"])
        p_out.append(res["p2_over_p1"])
        t_out.append(res["t2_over_t1"])
        rho_out.append(res["rho2_over_rho1"])
        v_out.append(res["v2_over_v1"])
        spread_out.append(res["fan_spread_deg"])

    return {
        "mach1": round(mach1, 6),
        "gamma": round(gamma, 4),
        "mu1_deg": round(mu1_deg, 4),
        "nu1_deg": round(nu1_deg, 4),
        "nu_max_deg": round(nu_max_deg, 4),
        "theta_max_deg": round(theta_max_deg, 4),
        "max_theta_deg": round(upper_theta_deg, 4),
        "theta_deg": theta_out,
        "mach2": m2_out,
        "mu2_deg": mu2_out,
        "nu2_deg": nu2_out,
        "p2_over_p1": p_out,
        "t2_over_t1": t_out,
        "rho2_over_rho1": rho_out,
        "v2_over_v1": v_out,
        "fan_spread_deg": spread_out,
    }


def generate_fanno_curve(
    gamma: float = 1.4,
    min_mach: float = 0.1,
    max_mach: float = 5.0,
    points: int = 101,
) -> dict:
    """Sample 1D Fanno flow relations from min_mach to max_mach (includes exact M = 1)."""
    _validate_gamma(gamma)
    if not math.isfinite(min_mach) or min_mach < 0.01 or min_mach > 49.9:
        raise ValueError("min_mach must be between 0.01 and 49.9.")
    if not math.isfinite(max_mach) or max_mach < 0.1 or max_mach > 50.0:
        raise ValueError("max_mach must be between 0.1 and 50.0.")
    if min_mach >= max_mach:
        raise ValueError("min_mach must be strictly less than max_mach.")
    _validate_points(points)

    special = [1.0] if min_mach <= 1.0 <= max_mach else []
    machs = _merge_special_points(_linspace(min_mach, max_mach, points), special)

    t_out: list[float] = []
    p_out: list[float] = []
    rho_out: list[float] = []
    v_out: list[float] = []
    p0_out: list[float] = []
    imp_out: list[float] = []
    fld_out: list[float] = []
    ds_out: list[float] = []

    for m in machs:
        res = calculate_fanno_flow(m, gamma=gamma)
        t_out.append(res["t_over_tstar"])
        p_out.append(res["p_over_pstar"])
        rho_out.append(res["rho_over_rhostar"])
        v_out.append(res["v_over_vstar"])
        p0_out.append(res["p0_over_p0star"])
        imp_out.append(res["impulse_over_istar"])
        fld_out.append(res["fld_star"])
        ds_out.append(res["entropy_to_sonic_ds_over_r"])

    return {
        "gamma": round(gamma, 4),
        "min_mach": round(min_mach, 4),
        "max_mach": round(max_mach, 4),
        "fld_max_supersonic": max_supersonic_fanno_parameter(gamma),
        "mach": [round(m, 6) for m in machs],
        "t_over_tstar": t_out,
        "p_over_pstar": p_out,
        "rho_over_rhostar": rho_out,
        "v_over_vstar": v_out,
        "p0_over_p0star": p0_out,
        "impulse_over_istar": imp_out,
        "fld_star": fld_out,
        "entropy_to_sonic_ds_over_r": ds_out,
    }


def generate_rayleigh_curve(
    gamma: float = 1.4,
    min_mach: float = 0.1,
    max_mach: float = 5.0,
    points: int = 101,
) -> dict:
    """Sample 1D Rayleigh flow relations (includes exact M = 1 and T/T* peak M = 1/sqrt(gamma))."""
    _validate_gamma(gamma)
    if not math.isfinite(min_mach) or min_mach < 0.01 or min_mach > 49.9:
        raise ValueError("min_mach must be between 0.01 and 49.9.")
    if not math.isfinite(max_mach) or max_mach < 0.1 or max_mach > 50.0:
        raise ValueError("max_mach must be between 0.1 and 50.0.")
    if min_mach >= max_mach:
        raise ValueError("min_mach must be strictly less than max_mach.")
    _validate_points(points)

    t_peak_m = max_temp_mach(gamma)
    special: list[float] = []
    if min_mach <= 1.0 <= max_mach:
        special.append(1.0)
    if min_mach <= t_peak_m <= max_mach:
        special.append(t_peak_m)

    machs = _merge_special_points(_linspace(min_mach, max_mach, points), special)

    t0_out: list[float] = []
    t_out: list[float] = []
    p_out: list[float] = []
    rho_out: list[float] = []
    v_out: list[float] = []
    p0_out: list[float] = []
    imp_out: list[float] = []
    ds_out: list[float] = []

    for m in machs:
        res = calculate_rayleigh_flow(m, gamma=gamma)
        t0_out.append(res["t0_over_t0star"])
        t_out.append(res["t_over_tstar"])
        p_out.append(res["p_over_pstar"])
        rho_out.append(res["rho_over_rhostar"])
        v_out.append(res["v_over_vstar"])
        p0_out.append(res["p0_over_p0star"])
        imp_out.append(res["impulse_over_istar"])
        ds_out.append(res["entropy_to_sonic_ds_over_r"])

    return {
        "gamma": round(gamma, 4),
        "min_mach": round(min_mach, 4),
        "max_mach": round(max_mach, 4),
        "t_max_mach": round(t_peak_m, 6),
        "t_over_tstar_max": max_temp_ratio(gamma),
        "t0_over_t0star_min_supersonic": min_supersonic_t0_ratio(gamma),
        "mach": [round(m, 6) for m in machs],
        "t0_over_t0star": t0_out,
        "t_over_tstar": t_out,
        "p_over_pstar": p_out,
        "rho_over_rhostar": rho_out,
        "v_over_vstar": v_out,
        "p0_over_p0star": p0_out,
        "impulse_over_istar": imp_out,
        "entropy_to_sonic_ds_over_r": ds_out,
    }