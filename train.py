import random
from rl_agent import (
    QLearningAgent,
    normalize_sensors,
    compute_wqi,
    discretize_state,
    step_coupled_physics,
    ACTIONS,
    ACTUATOR_WATTS,
)
from control_logic import evaluate_control_tank

MODEL_PATH = "q_table.json"
BETA_CANDIDATES = [25.0, 40.0, 55.0, 70.0, 85.0, 100.0]


def get_policy(agent):
    return {s: q.index(max(q)) for s, q in agent.q_table.items()}


def train_until_converged(beta, batch_size=2000, max_episodes=40000, stable_needed=3):
    agent = QLearningAgent(beta=beta)
    total_ep = 0
    stable_count = 0
    prev_policy = {}

    while total_ep < max_episodes:
        agent.pretrain(episodes=batch_size)
        total_ep += batch_size

        curr_policy = get_policy(agent)
        changes = sum(1 for s, a in curr_policy.items() if prev_policy.get(s) != a)

        if changes == 0:
            stable_count += 1
            if stable_count >= stable_needed:
                break
        else:
            stable_count = 0

        prev_policy = curr_policy

    return agent, total_ep


def run_single_trial(agent, steps=500, seed=42):
    rng = random.Random(seed)

    def init_tank():
        return {"do": 6.2, "temp": 27.5, "wl": 2.3, "ph": 7.8, "turb": 4.5, "kwh": 0.0, "wqi_sum": 0.0}

    rl = init_tank()
    ctrl = init_tank()

    for step in range(1, steps + 1):
        # Inject identical random single or compounding faults every 40 steps
        if step % 40 == 0:
            fault = rng.choice([
                "low_do", "low_wl", "high_wl", "high_turb", "ph_drift", "compound_do_turb"
            ])
            for t in (rl, ctrl):
                if fault == "low_do":
                    t["do"] = 3.2
                elif fault == "low_wl":
                    t["wl"] = 1.4
                elif fault == "high_wl":
                    t["wl"] = 3.2
                elif fault == "high_turb":
                    t["turb"] = 28.0
                elif fault == "ph_drift":
                    t["ph"] = 6.2
                elif fault == "compound_do_turb":
                    t["do"] = 4.3
                    t["turb"] = 22.0

        # RL Tank
        s_key = discretize_state(rl["do"], rl["temp"], rl["wl"], rl["ph"], rl["turb"])
        aer, pin, pout = ACTIONS[agent.select_action(s_key, explore=False)]
        rl["do"], rl["temp"], rl["wl"], rl["ph"], rl["turb"] = step_coupled_physics(
            rl["do"], rl["temp"], rl["wl"], rl["ph"], rl["turb"], aer, pin, pout, step, rng
        )
        watts = aer * ACTUATOR_WATTS["aerator"] + pin * ACTUATOR_WATTS["pump_in"] + pout * ACTUATOR_WATTS["pump_out"]
        rl["kwh"] += (watts * (600 / 3600.0)) / 1000.0
        rl["wqi_sum"] += compute_wqi(normalize_sensors(rl["do"], rl["temp"], rl["wl"], rl["ph"], rl["turb"]))

        # Control Tank
        res = evaluate_control_tank(ctrl["do"], ctrl["wl"], ctrl["ph"], ctrl["turb"])
        a = res["actuators"]
        ctrl["do"], ctrl["temp"], ctrl["wl"], ctrl["ph"], ctrl["turb"] = step_coupled_physics(
            ctrl["do"], ctrl["temp"], ctrl["wl"], ctrl["ph"], ctrl["turb"],
            a["aerator"], a["pump_in"], a["pump_out"], step, rng
        )
        watts_c = a["aerator"] * ACTUATOR_WATTS["aerator"] + a["pump_in"] * ACTUATOR_WATTS["pump_in"] + a["pump_out"] * ACTUATOR_WATTS["pump_out"]
        ctrl["kwh"] += (watts_c * (600 / 3600.0)) / 1000.0
        ctrl["wqi_sum"] += compute_wqi(normalize_sensors(ctrl["do"], ctrl["temp"], ctrl["wl"], ctrl["ph"], ctrl["turb"]))

    return rl["wqi_sum"] / steps, rl["kwh"], ctrl["wqi_sum"] / steps, ctrl["kwh"]


def benchmark_multi_seed(agent, steps=500, num_seeds=10):
    rl_wqis, rl_kwhs, ctrl_wqis, ctrl_kwhs = [], [], [], []
    for seed in range(num_seeds):
        rw, rk, cw, ck = run_single_trial(agent, steps=steps, seed=seed)
        rl_wqis.append(rw)
        rl_kwhs.append(rk)
        ctrl_wqis.append(cw)
        ctrl_kwhs.append(ck)

    return {
        "rl_wqi": sum(rl_wqis) / num_seeds,
        "rl_kwh": sum(rl_kwhs) / num_seeds,
        "ctrl_wqi": sum(ctrl_wqis) / num_seeds,
        "ctrl_kwh": sum(ctrl_kwhs) / num_seeds,
    }


if __name__ == "__main__":
    print("Benchmarking across 10 random seeds (500 steps / ~83 sim hours each)...")
    print(f"{'Beta':>6} | {'Episodes':>8} | {'RL WQI':>7} | {'Ctrl WQI':>8} | {'RL kWh':>8} | {'Ctrl kWh':>8} | Status")
    print("-" * 74)

    best_agent = None
    best_beta = None
    best_score = -1e9

    for b in BETA_CANDIDATES:
        agent, eps = train_until_converged(beta=b)
        m = benchmark_multi_seed(agent, steps=500, num_seeds=10)

        wins_wqi = m["rl_wqi"] >= m["ctrl_wqi"]
        wins_kwh = m["rl_kwh"] <= m["ctrl_kwh"]
        status = "WIN (Both)" if (wins_wqi and wins_kwh) else ("WQI only" if wins_wqi else "Energy only")

        print(
            f"{b:6.1f} | {eps:8d} | {m['rl_wqi']:7.2f} | {m['ctrl_wqi']:8.2f} | "
            f"{m['rl_kwh']:8.4f} | {m['ctrl_kwh']:8.4f} | {status}"
        )

        score = (1000 if (wins_wqi and wins_kwh) else 0) + m["rl_wqi"] - (m["rl_kwh"] * 20)
        if score > best_score:
            best_score = score
            best_agent = agent
            best_beta = b

    best_agent.save(MODEL_PATH)
    print(f"\nSaved best model (beta={best_beta}, {len(best_agent.q_table)} states) to {MODEL_PATH}.")
