import argparse
import random
import time
from flask import Flask, jsonify, request, render_template
from rl_agent import (
    QLearningAgent,
    AnalogWaterLevelFilter,
    normalize_sensors,
    compute_wqi,
    compute_reward,
    discretize_state,
    ACTIONS,
    ACTUATOR_WATTS,
)
from control_logic import evaluate_control_tank, check_wl_shutoff

app = Flask(__name__)

MODEL_PATH = "q_table.json"
agent = QLearningAgent()
if not agent.load(MODEL_PATH):
    print("No saved Q-table found. Pre-training...")
    agent.pretrain(episodes=8000)
    agent.save(MODEL_PATH)
else:
    print(f"Loaded Q-table from {MODEL_PATH} ({len(agent.q_table)} states)")

wl_filters = {
    "rl": AnalogWaterLevelFilter(window_size=5, alpha=0.35),
    "control": AnalogWaterLevelFilter(window_size=5, alpha=0.35),
}

last_rl_transition = {"state": None, "action": None}


def make_tank():
    return {
        "sensors": {
            "do": 6.2,
            "temp": 27.5,
            "wl_raw": 2.30,
            "wl_filtered": 2.30,
            "ph": 7.8,
            "turb": 4.5,
        },
        "actuators": {
            "aerator": 0,
            "pump_in": 0,
            "pump_out": 0,
            "feeder": 0,
        },
        "wqi": 100.0,
        "energy_kwh": 0.0,
        "last_seen": None,
    }


state = {
    "mode": "simulation",        # Set to "live" via --live / --irl flag
    "step_count": 0,
    "standard_interval_s": 600,
    "wl_pump_interval_s": 5,
    "wl_noise_enabled": True,
    "rl": make_tank(),
    "control": make_tank(),
    "history": [],
}


def get_polling_intervals(tank_key="rl"):
    act = state[tank_key]["actuators"]
    pumps_active = bool(act["pump_in"] or act["pump_out"])
    return {
        "standard_interval_s": state["standard_interval_s"],
        "wl_interval_s": state["wl_pump_interval_s"] if pumps_active else state["standard_interval_s"],
        "pumps_active": pumps_active,
    }


def update_tank(tank_key, do, temp, wl_raw, ph, turb):
    tank = state[tank_key]
    wl_filt = wl_filters[tank_key].update(wl_raw)
    q_vals = normalize_sensors(do, temp, wl_filt, ph, turb)
    wqi = compute_wqi(q_vals)

    if tank_key == "rl":
        s_key = discretize_state(do, temp, wl_filt, ph, turb)
        if last_rl_transition["state"] is not None:
            reward = compute_reward(wqi, last_rl_transition["action"])
            if state["mode"] == "live":
              agent.update(last_rl_transition["state"], last_rl_transition["action"], reward, s_key)
              agent.save(MODEL_PATH)

        action_idx = agent.select_action(s_key, explore=False)
        last_rl_transition["state"] = s_key
        last_rl_transition["action"] = action_idx

        aer, pin, pout = ACTIONS[action_idx]
        tank["actuators"].update({"aerator": aer, "pump_in": pin, "pump_out": pout})
    else:
        res = evaluate_control_tank(do, wl_filt, ph, turb)
        tank["actuators"].update(res["actuators"])

    watts = sum(tank["actuators"][k] * ACTUATOR_WATTS[k] for k in ACTUATOR_WATTS)
    tank["energy_kwh"] = round(
        tank["energy_kwh"] + (watts * (state["standard_interval_s"] / 3600.0)) / 1000.0, 4
    )
    tank["sensors"] = {
        "do": round(do, 2),
        "temp": round(temp, 2),
        "wl_raw": round(wl_raw, 3),
        "wl_filtered": wl_filt,
        "ph": round(ph, 2),
        "turb": round(turb, 2),
    }
    tank["wqi"] = wqi


def step_tank_physics(tank_key):
    s = state[tank_key]["sensors"]
    a = state[tank_key]["actuators"]

    do = max(0.0, min(10.0, s["do"] - 0.12 + (0.55 if a["aerator"] else 0.0)))
    if a["pump_in"] and a["pump_out"]:
        temp = s["temp"] + (27.5 - s["temp"]) * 0.25
        ph = s["ph"] + (7.8 - s["ph"]) * 0.35
        turb = max(1.0, s["turb"] - 5.0)
    else:
        temp = max(18.0, min(35.0, s["temp"] + random.uniform(-0.08, 0.08)))
        ph = s["ph"] + random.uniform(-0.04, 0.04)
        turb = max(1.0, s["turb"] + 0.35)

    true_wl = s["wl_filtered"] + (0.22 if a["pump_in"] else 0.0) - (0.22 if a["pump_out"] else 0.0)
    true_wl = max(0.5, min(3.6, true_wl))
    noise = random.uniform(-0.20, 0.20) if state["wl_noise_enabled"] else 0.0
    wl_raw = max(0.0, true_wl + noise)

    update_tank(tank_key, do, temp, wl_raw, ph, turb)


@app.route("/")
def index():
    return render_template("index.html", is_live=(state["mode"] == "live"))


@app.route("/api/state", methods=["GET"])
def api_state():
    return jsonify({
        **state,
        "polling": {
            "rl": get_polling_intervals("rl"),
            "control": get_polling_intervals("control"),
        },
    })


@app.route("/api/telemetry", methods=["POST"])
def api_telemetry():
    """Arduino GIGA R1 Wi-Fi endpoint."""
    data = request.get_json(force=True)
    tank_key = data.get("tank", "rl")
    state[tank_key]["last_seen"] = time.strftime("%H:%M:%S")

    if data.get("wl_only", False):
        wl_raw = float(data["wl_raw"])
        wl_filt = wl_filters[tank_key].update(wl_raw)
        state[tank_key]["sensors"]["wl_raw"] = round(wl_raw, 3)
        state[tank_key]["sensors"]["wl_filtered"] = wl_filt
        state[tank_key]["actuators"] = check_wl_shutoff(wl_filt, state[tank_key]["actuators"])
    else:
        update_tank(
            tank_key,
            float(data["do"]),
            float(data["temp"]),
            float(data["wl_raw"]),
            float(data["ph"]),
            float(data["turb"]),
        )
        state["history"].append({
            "t": time.strftime("%H:%M:%S"),
            "rl_wqi": state["rl"]["wqi"],
            "ctrl_wqi": state["control"]["wqi"],
            "wl_raw": state["rl"]["sensors"]["wl_raw"],
            "wl_filt": state["rl"]["sensors"]["wl_filtered"],
        })
        state["history"] = state["history"][-40:]

    return jsonify({
        "actuators": state[tank_key]["actuators"],
        "polling": get_polling_intervals(tank_key),
        "wqi": state[tank_key]["wqi"],
    })


@app.route("/api/sim/step", methods=["POST"])
def api_sim_step():
    if state["mode"] == "live":
        return jsonify({"error": "Simulation disabled in live mode"}), 403

    data = request.get_json(silent=True) or {}
    steps = int(data.get("steps", 1))

    for _ in range(steps):
        state["step_count"] += 1
        step_tank_physics("rl")
        step_tank_physics("control")

    state["history"].append({
        "t": f"{(state['step_count'] * state['standard_interval_s']) / 3600:.1f}h",
        "rl_wqi": state["rl"]["wqi"],
        "ctrl_wqi": state["control"]["wqi"],
        "wl_raw": state["rl"]["sensors"]["wl_raw"],
        "wl_filt": state["rl"]["sensors"]["wl_filtered"],
    })
    state["history"] = state["history"][-40:]
    return jsonify({"status": "ok"})


@app.route("/api/sim/fault", methods=["POST"])
def api_sim_fault():
    if state["mode"] == "live":
        return jsonify({"error": "Fault injection disabled in live mode"}), 403

    fault = request.get_json(force=True).get("type")
    for key in ("rl", "control"):
        s = state[key]["sensors"]
        if fault == "low_do": s["do"] = 3.0
        elif fault == "low_wl": s["wl_filtered"] = s["wl_raw"] = 1.4
        elif fault == "high_wl": s["wl_filtered"] = s["wl_raw"] = 3.2
        elif fault == "high_turb": s["turb"] = 32.0
        elif fault == "ph_drift": s["ph"] = 6.2
    return jsonify({"status": "fault_injected", "fault": fault})


@app.route("/api/train", methods=["POST"])
def api_train():
    data = request.get_json(silent=True) or {}
    episodes = int(data.get("episodes", 10000))
    agent.pretrain(episodes=episodes)
    agent.save(MODEL_PATH)
    return jsonify({"status": "trained", "episodes": episodes, "states": len(agent.q_table)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aquaculture Control Server")
    parser.add_argument("--live", "--irl", action="store_true", dest="live", help="Run in IRL hardware mode")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    if args.live:
        state["mode"] = "live"
        print(">>> Starting in IRL / LIVE HARDWARE mode (simulation disabled)")
    else:
        print(">>> Starting in SIMULATION mode (use --live or --irl for hardware)")

    app.run(host="0.0.0.0", port=args.port, debug=not args.live)
