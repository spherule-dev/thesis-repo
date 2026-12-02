# Reactive single-sensor boundary thresholds (from thesis optimal ranges)
THRESHOLDS = {
    "do_min": 5.0,       # ppm
    "wl_min": 1.8,       # V (analog filtered)
    "wl_max": 2.8,       # V (analog filtered)
    "ph_min": 7.0,
    "ph_max": 8.5,
    "turb_max": 15.0,    # NTU
}

STANDARD_POLL_S = 600    # 10 min anti-oxidation interval
WL_PUMP_POLL_S = 5       # 5 sec high-freq WL interval when pumps are ON


def evaluate_control_tank(do: float, wl_v: float, ph: float, turb: float) -> dict:
    """
    Reactive single-sensor threshold controller (non-AI baseline).
    Activates actuators only when a parameter crosses its optimal boundary.
    """
    aerator = 1 if do < THRESHOLDS["do_min"] else 0
    pump_in = 0
    pump_out = 0

    # Water level boundary triggers
    if wl_v <= THRESHOLDS["wl_min"]:
        pump_in = 1
    elif wl_v >= THRESHOLDS["wl_max"]:
        pump_out = 1

    # Water exchange boundary triggers (pH or Turbidity)
    if ph < THRESHOLDS["ph_min"] or ph > THRESHOLDS["ph_max"] or turb >= THRESHOLDS["turb_max"]:
        pump_in = 1
        pump_out = 1

    pumps_active = bool(pump_in or pump_out)
    return {
        "actuators": {
            "aerator": aerator,
            "pump_in": pump_in,
            "pump_out": pump_out,
        },
        "wl_interval_s": WL_PUMP_POLL_S if pumps_active else STANDARD_POLL_S,
        "pumps_active": pumps_active,
    }


def check_wl_shutoff(wl_v: float, current_actuators: dict) -> dict:
    """Immediate pump shutoff during fast WL polling once level returns to safe mid-band."""
    act = current_actuators.copy()
    if act.get("pump_in") and not act.get("pump_out") and wl_v >= 2.3:
        act["pump_in"] = 0
    if act.get("pump_out") and not act.get("pump_in") and wl_v <= 2.3:
        act["pump_out"] = 0
    return act
