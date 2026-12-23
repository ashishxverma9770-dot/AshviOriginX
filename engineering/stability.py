"""
Aircraft Longitudinal Static Stability & Trim Module (Nelson / Anderson).

Computes stick-fixed neutral point (x_np / MAC), static margin, longitudinal
stability derivative (Cm_alpha), zero-lift pitching moment (Cm0), elevator
control power (Cm_de), trim angle of attack, and trim elevator deflection.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List


DEG_TO_RAD = math.pi / 180.0
RAD_TO_DEG = 180.0 / math.pi


def _validate_stability_inputs(
    x_cg_mac: float,
    x_ac_wb_mac: float,
    cl_alpha_wb_per_rad: float,
    cl_alpha_t_per_rad: float,
    tail_volume_ratio: float,
    tail_area_ratio: float,
    tail_efficiency: float,
    downwash_gradient: float,
    downwash_zero_deg: float,
    cm_ac_wb: float,
    tail_incidence_deg: float,
    elevator_effectiveness: float,
    target_cl: float,
) -> None:
    if not (0.0 <= x_cg_mac <= 1.0):
        raise ValueError("x_cg_mac must be between 0.0 and 1.0 MAC.")
    if not (0.0 <= x_ac_wb_mac <= 1.0):
        raise ValueError("x_ac_wb_mac must be between 0.0 and 1.0 MAC.")
    if cl_alpha_wb_per_rad <= 0.0:
        raise ValueError("cl_alpha_wb_per_rad must be greater than 0.")
    if cl_alpha_t_per_rad <= 0.0:
        raise ValueError("cl_alpha_t_per_rad must be greater than 0.")
    if tail_volume_ratio <= 0.0:
        raise ValueError("tail_volume_ratio (V_H) must be greater than 0.")
    if not (0.0 < tail_area_ratio <= 1.0):
        raise ValueError("tail_area_ratio (S_t / S) must be in (0, 1.0].")
    if not (0.0 < tail_efficiency <= 1.5):
        raise ValueError("tail_efficiency (eta_t) must be in (0, 1.5].")
    if not (0.0 <= downwash_gradient < 1.0):
        raise ValueError("downwash_gradient (d_eps/d_alpha) must be in [0, 1.0).")
    if not (-20.0 <= downwash_zero_deg <= 20.0):
        raise ValueError("downwash_zero_deg must be between -20 and 20 deg.")
    if not (-1.0 <= cm_ac_wb <= 1.0):
        raise ValueError("cm_ac_wb must be between -1.0 and 1.0.")
    if not (-20.0 <= tail_incidence_deg <= 20.0):
        raise ValueError("tail_incidence_deg must be between -20 and 20 deg.")
    if not (0.0 < elevator_effectiveness <= 1.0):
        raise ValueError("elevator_effectiveness (tau_e) must be in (0, 1.0].")
    if not (-0.5 <= target_cl <= 3.0):
        raise ValueError("target_cl must be between -0.5 and 3.0.")


def compute_longitudinal_stability(
    x_cg_mac: float = 0.28,
    x_ac_wb_mac: float = 0.25,
    cl_alpha_wb_per_rad: float = 4.8,
    cl_alpha_t_per_rad: float = 3.5,
    tail_volume_ratio: float = 0.55,
    tail_area_ratio: float = 0.20,
    tail_efficiency: float = 0.90,
    downwash_gradient: float = 0.35,
    downwash_zero_deg: float = 0.0,
    cm_ac_wb: float = -0.05,
    tail_incidence_deg: float = -2.5,
    elevator_effectiveness: float = 0.50,
    target_cl: float = 0.45,
) -> Dict[str, Any]:
    """
    Compute stick-fixed longitudinal static stability and trim characteristics.

    Sign conventions:
    - alpha is measured from the wing-body zero-lift line.
    - tail_incidence_deg (i_t): positive = leading edge up (nose-up tail),
      negative = leading edge down (nose-down tail, typical for positive Cm0).
    - delta_e (elevator): positive = trailing edge down (nose-down pitching moment),
      negative = trailing edge up (nose-up pitching moment).
    """
    _validate_stability_inputs(
        x_cg_mac=x_cg_mac,
        x_ac_wb_mac=x_ac_wb_mac,
        cl_alpha_wb_per_rad=cl_alpha_wb_per_rad,
        cl_alpha_t_per_rad=cl_alpha_t_per_rad,
        tail_volume_ratio=tail_volume_ratio,
        tail_area_ratio=tail_area_ratio,
        tail_efficiency=tail_efficiency,
        downwash_gradient=downwash_gradient,
        downwash_zero_deg=downwash_zero_deg,
        cm_ac_wb=cm_ac_wb,
        tail_incidence_deg=tail_incidence_deg,
        elevator_effectiveness=elevator_effectiveness,
        target_cl=target_cl,
    )

    i_t_rad = tail_incidence_deg * DEG_TO_RAD
    eps_0_rad = downwash_zero_deg * DEG_TO_RAD
    one_minus_deps = 1.0 - downwash_gradient

    # Total aircraft lift derivatives
    cl_alpha_tail_contrib = tail_efficiency * tail_area_ratio * cl_alpha_t_per_rad * one_minus_deps
    cl_alpha_total_rad = cl_alpha_wb_per_rad + cl_alpha_tail_contrib
    cl_alpha_total_deg = cl_alpha_total_rad * DEG_TO_RAD

    cl_0 = tail_efficiency * tail_area_ratio * cl_alpha_t_per_rad * (i_t_rad - eps_0_rad)
    cl_delta_e_rad = tail_efficiency * tail_area_ratio * cl_alpha_t_per_rad * elevator_effectiveness
    cl_delta_e_deg = cl_delta_e_rad * DEG_TO_RAD

    # Stick-fixed Neutral Point & Static Margin
    x_np_mac = x_ac_wb_mac + (
        tail_efficiency
        * tail_volume_ratio
        * (cl_alpha_t_per_rad / cl_alpha_wb_per_rad)
        * one_minus_deps
    )
    static_margin_mac = x_np_mac - x_cg_mac
    static_margin_pct = static_margin_mac * 100.0

    # Pitching moment derivatives about CG
    cm_alpha_wb_rad = cl_alpha_wb_per_rad * (x_cg_mac - x_ac_wb_mac)
    cm_alpha_tail_rad = -tail_efficiency * tail_volume_ratio * cl_alpha_t_per_rad * one_minus_deps
    cm_alpha_rad = cm_alpha_wb_rad + cm_alpha_tail_rad
    cm_alpha_deg = cm_alpha_rad * DEG_TO_RAD

    cm_0_tail = -tail_efficiency * tail_volume_ratio * cl_alpha_t_per_rad * (i_t_rad - eps_0_rad)
    cm_0 = cm_ac_wb + cm_0_tail

    cm_delta_e_rad = -tail_efficiency * tail_volume_ratio * cl_alpha_t_per_rad * elevator_effectiveness
    cm_delta_e_deg = cm_delta_e_rad * DEG_TO_RAD

    # Controls-fixed trim (delta_e = 0)
    if abs(cm_alpha_rad) > 1e-9:
        alpha_trim_zero_elev_rad = -cm_0 / cm_alpha_rad
        alpha_trim_zero_elev_deg = alpha_trim_zero_elev_rad * RAD_TO_DEG
        cl_trim_zero_elev = cl_0 + cl_alpha_total_rad * alpha_trim_zero_elev_rad
    else:
        alpha_trim_zero_elev_deg = None
        cl_trim_zero_elev = None

    # Simultaneous trim solution at target_cl:
    # cl_alpha * alpha + cl_de * delta_e = target_cl - cl_0
    # cm_alpha * alpha + cm_de * delta_e = -cm_0
    det = cl_alpha_total_rad * cm_delta_e_rad - cm_alpha_rad * cl_delta_e_rad
    if abs(det) > 1e-9:
        rhs_l = target_cl - cl_0
        alpha_trim_rad = (rhs_l * cm_delta_e_rad + cm_0 * cl_delta_e_rad) / det
        delta_e_trim_rad = (-cl_alpha_total_rad * cm_0 - cm_alpha_rad * rhs_l) / det
        alpha_trim_deg = alpha_trim_rad * RAD_TO_DEG
        delta_e_trim_deg = delta_e_trim_rad * RAD_TO_DEG
        d_delta_e_d_cl_deg = (-cm_alpha_rad / det) * RAD_TO_DEG
    else:
        alpha_trim_deg = None
        delta_e_trim_deg = None
        d_delta_e_d_cl_deg = None

    # Stability classification
    if static_margin_mac > 0.005:
        stability_status = "Statically Stable"
        if cm_0 > 0.0:
            trim_quality = "Self-trimming at positive alpha (Cm0 > 0, Cm_alpha < 0)."
        else:
            trim_quality = "Statically stable, but Cm0 <= 0 (requires up-elevator or more negative tail incidence for positive-alpha trim)."
    elif static_margin_mac < -0.005:
        stability_status = "Statically Unstable"
        trim_quality = "CG is aft of the neutral point (Cm_alpha > 0); active flight control (FBW) or forward CG shift required."
    else:
        stability_status = "Neutrally Stable"
        trim_quality = "CG is right at the neutral point (Static Margin ≈ 0%); zero pitch restoring tendency."

    regime_note = (
        f"{stability_status} | Neutral Point x_np = {x_np_mac:.3f} MAC, "
        f"Static Margin = {static_margin_pct:.1f}% MAC, Cm_alpha = {cm_alpha_rad:.3f} /rad. "
        f"{trim_quality}"
    )

    components: List[Dict[str, Any]] = [
        {
            "component": "Wing-Body",
            "cm_0_contrib": round(cm_ac_wb, 4),
            "cm_alpha_per_rad": round(cm_alpha_wb_rad, 4),
            "cl_alpha_per_rad": round(cl_alpha_wb_per_rad, 4),
            "note": f"x_cg - x_ac = {x_cg_mac - x_ac_wb_mac:+.3f} MAC",
        },
        {
            "component": "Horizontal Tail",
            "cm_0_contrib": round(cm_0_tail, 4),
            "cm_alpha_per_rad": round(cm_alpha_tail_rad, 4),
            "cl_alpha_per_rad": round(cl_alpha_tail_contrib, 4),
            "note": f"V_H = {tail_volume_ratio:.2f}, i_t = {tail_incidence_deg:+.1f} deg, 1-dε/dα = {one_minus_deps:.2f}",
        },
        {
            "component": "Complete Aircraft",
            "cm_0_contrib": round(cm_0, 4),
            "cm_alpha_per_rad": round(cm_alpha_rad, 4),
            "cl_alpha_per_rad": round(cl_alpha_total_rad, 4),
            "note": f"x_np = {x_np_mac:.3f} MAC, SM = {static_margin_pct:+.1f}%",
        },
    ]

    return {
        "x_cg_mac": x_cg_mac,
        "x_ac_wb_mac": x_ac_wb_mac,
        "x_np_mac": x_np_mac,
        "static_margin_mac": static_margin_mac,
        "static_margin_pct": static_margin_pct,
        "stability_status": stability_status,
        "cl_0": cl_0,
        "cl_alpha_total_per_rad": cl_alpha_total_rad,
        "cl_alpha_total_per_deg": cl_alpha_total_deg,
        "cl_delta_e_per_rad": cl_delta_e_rad,
        "cl_delta_e_per_deg": cl_delta_e_deg,
        "cm_0": cm_0,
        "cm_alpha_per_rad": cm_alpha_rad,
        "cm_alpha_per_deg": cm_alpha_deg,
        "cm_delta_e_per_rad": cm_delta_e_rad,
        "cm_delta_e_per_deg": cm_delta_e_deg,
        "target_cl": target_cl,
        "alpha_trim_zero_elev_deg": alpha_trim_zero_elev_deg,
        "cl_trim_zero_elev": cl_trim_zero_elev,
        "alpha_trim_deg": alpha_trim_deg,
        "delta_e_trim_deg": delta_e_trim_deg,
        "d_delta_e_d_cl_deg": d_delta_e_d_cl_deg,
        "components": components,
        "regime_note": regime_note,
    }


def compute_stability_curves(
    x_cg_mac: float = 0.28,
    x_ac_wb_mac: float = 0.25,
    cl_alpha_wb_per_rad: float = 4.8,
    cl_alpha_t_per_rad: float = 3.5,
    tail_volume_ratio: float = 0.55,
    tail_area_ratio: float = 0.20,
    tail_efficiency: float = 0.90,
    downwash_gradient: float = 0.35,
    downwash_zero_deg: float = 0.0,
    cm_ac_wb: float = -0.05,
    tail_incidence_deg: float = -2.5,
    elevator_effectiveness: float = 0.50,
    target_cl: float = 0.45,
    points: int = 41,
) -> Dict[str, Any]:
    """Generate Cm vs alpha, CG sweep (Static Margin & Trim Elevator), and Trim vs CL curves."""
    if points < 10 or points > 200:
        raise ValueError("points must be between 10 and 200.")

    base = compute_longitudinal_stability(
        x_cg_mac=x_cg_mac,
        x_ac_wb_mac=x_ac_wb_mac,
        cl_alpha_wb_per_rad=cl_alpha_wb_per_rad,
        cl_alpha_t_per_rad=cl_alpha_t_per_rad,
        tail_volume_ratio=tail_volume_ratio,
        tail_area_ratio=tail_area_ratio,
        tail_efficiency=tail_efficiency,
        downwash_gradient=downwash_gradient,
        downwash_zero_deg=downwash_zero_deg,
        cm_ac_wb=cm_ac_wb,
        tail_incidence_deg=tail_incidence_deg,
        elevator_effectiveness=elevator_effectiveness,
        target_cl=target_cl,
    )

    cm0 = base["cm_0"]
    cma_deg = base["cm_alpha_per_deg"]
    cmde_deg = base["cm_delta_e_per_deg"]
    de_trim = base["delta_e_trim_deg"] if base["delta_e_trim_deg"] is not None else 0.0

    # 1. Cm vs Alpha (-4 deg to +16 deg) for delta_e = 0, -5 (up), +5 (down), and trim
    alpha_min, alpha_max = -4.0, 16.0
    alphas: List[float] = []
    cm_zero: List[float] = []
    cm_up: List[float] = []
    cm_down: List[float] = []
    cm_trim: List[float] = []

    for i in range(points):
        a = alpha_min + i * (alpha_max - alpha_min) / (points - 1)
        alphas.append(round(a, 2))
        cm_zero.append(round(cm0 + cma_deg * a, 4))
        cm_up.append(round(cm0 + cma_deg * a + cmde_deg * (-5.0), 4))
        cm_down.append(round(cm0 + cma_deg * a + cmde_deg * (+5.0), 4))
        cm_trim.append(round(cm0 + cma_deg * a + cmde_deg * de_trim, 4))

    # 2. CG Location Sweep (0.10 MAC to min(0.85, max(0.60, x_np + 0.15)))
    cg_min = 0.10
    cg_max = min(0.85, max(0.60, base["x_np_mac"] + 0.15))
    cg_xs: List[float] = []
    sm_pcts: List[float] = []
    cma_rads: List[float] = []
    de_trims: List[float] = []

    for i in range(points):
        cg = cg_min + i * (cg_max - cg_min) / (points - 1)
        r = compute_longitudinal_stability(
            x_cg_mac=cg,
            x_ac_wb_mac=x_ac_wb_mac,
            cl_alpha_wb_per_rad=cl_alpha_wb_per_rad,
            cl_alpha_t_per_rad=cl_alpha_t_per_rad,
            tail_volume_ratio=tail_volume_ratio,
            tail_area_ratio=tail_area_ratio,
            tail_efficiency=tail_efficiency,
            downwash_gradient=downwash_gradient,
            downwash_zero_deg=downwash_zero_deg,
            cm_ac_wb=cm_ac_wb,
            tail_incidence_deg=tail_incidence_deg,
            elevator_effectiveness=elevator_effectiveness,
            target_cl=target_cl,
        )
        cg_xs.append(round(cg, 3))
        sm_pcts.append(round(r["static_margin_pct"], 2))
        cma_rads.append(round(r["cm_alpha_per_rad"], 3))
        de_trims.append(round(r["delta_e_trim_deg"], 2) if r["delta_e_trim_deg"] is not None else 0.0)

    # 3. Trim Elevator vs Target CL (0.1 to 1.5)
    cl_vals: List[float] = []
    trim_de_vals: List[float] = []
    trim_a_vals: List[float] = []
    for i in range(points):
        cl_v = 0.1 + i * (1.5 - 0.1) / (points - 1)
        r = compute_longitudinal_stability(
            x_cg_mac=x_cg_mac,
            x_ac_wb_mac=x_ac_wb_mac,
            cl_alpha_wb_per_rad=cl_alpha_wb_per_rad,
            cl_alpha_t_per_rad=cl_alpha_t_per_rad,
            tail_volume_ratio=tail_volume_ratio,
            tail_area_ratio=tail_area_ratio,
            tail_efficiency=tail_efficiency,
            downwash_gradient=downwash_gradient,
            downwash_zero_deg=downwash_zero_deg,
            cm_ac_wb=cm_ac_wb,
            tail_incidence_deg=tail_incidence_deg,
            elevator_effectiveness=elevator_effectiveness,
            target_cl=cl_v,
        )
        cl_vals.append(round(cl_v, 3))
        trim_de_vals.append(round(r["delta_e_trim_deg"], 2) if r["delta_e_trim_deg"] is not None else 0.0)
        trim_a_vals.append(round(r["alpha_trim_deg"], 2) if r["alpha_trim_deg"] is not None else 0.0)

    return {
        "current_cg_mac": x_cg_mac,
        "x_np_mac": base["x_np_mac"],
        "alpha_trim_deg": base["alpha_trim_deg"],
        "delta_e_trim_deg": base["delta_e_trim_deg"],
        "cm_vs_alpha": {
            "alpha_deg": alphas,
            "cm_zero_elev": cm_zero,
            "cm_elev_up_5deg": cm_up,
            "cm_elev_down_5deg": cm_down,
            "cm_trim_elev": cm_trim,
        },
        "cg_sweep": {
            "x_cg_mac": cg_xs,
            "static_margin_pct": sm_pcts,
            "cm_alpha_per_rad": cma_rads,
            "delta_e_trim_deg": de_trims,
        },
        "trim_vs_cl": {
            "cl": cl_vals,
            "delta_e_trim_deg": trim_de_vals,
            "alpha_trim_deg": trim_a_vals,
        },
    }