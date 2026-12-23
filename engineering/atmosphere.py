import math

# Physical constants (U.S. Standard Atmosphere, 1976)
G0 = 9.80665              # Standard gravity (m/s^2)
R_AIR = 287.05287         # Specific gas constant for dry air (J/(kg*K))
GAMMA = 1.4               # Ratio of specific heats for dry air
EARTH_RADIUS = 6356766.0  # Effective Earth radius (m)

# Sea-level standard conditions
T0 = 288.15               # Temperature (K)
P0 = 101325.0             # Pressure (Pa)
RHO0 = P0 / (R_AIR * T0)  # Density (kg/m^3)

# Sutherland's law constants (dynamic viscosity)
MU_REF = 1.716e-5         # Reference viscosity (Pa*s)
T_REF = 273.15            # Reference temperature (K)
S_CONST = 110.4           # Sutherland temperature (K)

# Geopotential layers: (base_altitude_m, base_temp_K, lapse_rate_K_per_m)
ISA_LAYERS = [
    (0.0, 288.15, -0.0065),      # Troposphere
    (11000.0, 216.65, 0.0),      # Lower Stratosphere
    (20000.0, 216.65, 0.001),    # Mid Stratosphere
    (32000.0, 228.65, 0.0028),   # Upper Stratosphere
    (47000.0, 270.65, 0.0),      # Stratopause
    (51000.0, 270.65, -0.0028),  # Lower Mesosphere
    (71000.0, 214.65, -0.002),   # Upper Mesosphere
]

LAYER_NAMES = [
    "Troposphere (0-11 km)",
    "Lower Stratosphere (11-20 km)",
    "Mid Stratosphere (20-32 km)",
    "Upper Stratosphere (32-47 km)",
    "Stratopause (47-51 km)",
    "Lower Mesosphere (51-71 km)",
    "Upper Mesosphere (71-85 km)",
]

MAX_GEOPOTENTIAL_M = 84852.0     # ~86,000 m geometric altitude


def geometric_to_geopotential(alt_m: float) -> float:
    return (EARTH_RADIUS * alt_m) / (EARTH_RADIUS + alt_m)


def calculate_isa_1976(altitude_m: float) -> dict:
    """Calculate ISA 1976 atmospheric properties at geometric altitude (0 to 86,000 m)."""
    if not math.isfinite(altitude_m) or altitude_m < 0.0 or altitude_m > 86000.0:
        raise ValueError("Altitude must be a finite number between 0 m and 86,000 m.")

    h = min(geometric_to_geopotential(altitude_m), MAX_GEOPOTENTIAL_M)

    pressure = P0
    temperature = T0
    layer_name = LAYER_NAMES[0]

    for i, (h_b, t_b, lapse) in enumerate(ISA_LAYERS):
        next_h = ISA_LAYERS[i + 1][0] if i + 1 < len(ISA_LAYERS) else MAX_GEOPOTENTIAL_M
        layer_name = LAYER_NAMES[i]
        h_top = min(h, next_h)
        dh = h_top - h_b

        if abs(lapse) > 1e-12:
            temperature = t_b + lapse * dh
            pressure *= (temperature / t_b) ** (-G0 / (R_AIR * lapse))
        else:
            temperature = t_b
            pressure *= math.exp((-G0 * dh) / (R_AIR * t_b))

        if h <= next_h:
            break

    density = pressure / (R_AIR * temperature)
    speed_of_sound = math.sqrt(GAMMA * R_AIR * temperature)
    dynamic_viscosity = (
        MU_REF * ((temperature / T_REF) ** 1.5) * ((T_REF + S_CONST) / (temperature + S_CONST))
    )

    return {
        "altitude_geometric_m": round(altitude_m, 2),
        "altitude_geopotential_m": round(h, 2),
        "layer": layer_name,
        "temperature_K": round(temperature, 3),
        "temperature_C": round(temperature - 273.15, 3),
        "pressure_Pa": round(pressure, 2),
        "density_kg_m3": round(density, 6),
        "speed_of_sound_m_s": round(speed_of_sound, 3),
        "dynamic_viscosity_Pa_s": dynamic_viscosity,
        "density_ratio": round(density / RHO0, 6),
        "pressure_ratio": round(pressure / P0, 6),
        "temperature_ratio": round(temperature / T0, 6),
        "integrity_badge": "Analytical",
        "reference": "U.S. Standard Atmosphere, 1976 (NASA/NOAA/USAF)",
        "assumptions": "Dry ideal gas air, hydrostatic equilibrium, standard sea-level conditions (15 °C, 101325 Pa).",
    }