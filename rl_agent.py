import json
import math
import random
from collections import deque

# Thesis Table 1: Sensor Weights
WEIGHTS = {
    "do": 0.30,
    "temp": 0.25,
    "wl": 0.20,
    "ph": 0.15,
    "turb": 0.10,
}

# Actuator wattage estimates (Watts) - No Heater
ACTUATOR_WATTS = {
    "aerator": 40.0,   # BKL-003-40W
    "pump_in": 15.0,   # JT-500
    "pump_out": 15.0,  # JT-500
    "feeder": 5.0,     # MG996R servo burst
}

# Discrete action space: (aerator, pump_in, pump_out)
ACTIONS = [
    (0, 0, 0),  # 0: Idle
    (1, 0, 0),  # 1: Aerate
    (0, 1, 0),  # 2: Pump IN
    (0, 0, 1),  # 3: Pump OUT
    (0, 1, 1),  # 4: Water Exchange (also adds +0.28 ppm DO)
    (1, 1, 1),  # 5: Aerate + Water Exchange
]


class AnalogWaterLevelFilter:
    """5-sample Median + EMA filter for noisy analog WL sensors."""
    def __init__(self, window_size=5, alpha=0.35, offset=0.0):
        self.window = deque(maxlen=window_size)
        self.alpha = alpha
        self.offset = offset
        self.ema = None

    def update(self, raw_voltage: float) -> float:
        calibrated = max(0.0, raw_voltage + self.offset)
        self.window.append(calibrated)
        median = sorted(self.window)[len(self.window) // 2]

        if self.ema is None:
            self.ema = median
        else:
            self.ema = self.alpha * median + (1.0 - self.alpha) * self.ema
        return round(self.ema, 3)


def normalize_sensors(do, temp, wl_v, ph, turb, turb_clear=5.0, turb_crit=50.0):
    """Thesis Table 2: Normalization functions (0 to 100 scale)."""
    q_do = 100.0 if do >= 5.0 else max(0.0, (do / 5.0) * 100.0)

    if temp <= 10.0 or temp >= 36.0:
        q_temp = 0.0
    elif 25.0 <= temp <= 30.0:
        q_temp = 100.0
    elif 10.0 < temp < 25.0:
        q_temp = ((temp - 10.0) / (25.0 - 10.0)) * 100.0
    else:
        q_temp = ((36.0 - temp) / (36.0 - 30.0)) * 100.0

    if wl_v <= 0.05:
        q_wl = 0.0
    elif 1.8 < wl_v < 2.8:
        q_wl = 100.0
    else:
        q_wl = 50.0

    if ph <= 5.5 or ph >= 9.5:
        q_ph = 0.0
    elif 7.0 <= ph <= 8.5:
        q_ph = 100.0
    elif 5.5 < ph < 7.0:
        q_ph = ((ph - 5.5) / (7.0 - 5.5)) * 100.0
    else:
        q_ph = ((9.5 - ph) / (9.5 - 8.5)) * 100.0

    if turb <= turb_clear:
        q_turb = 100.0
    elif turb >= turb_crit:
        q_turb = 0.0
    else:
        q_turb = 100.0 - ((turb - turb_clear) / (turb_crit - turb_clear)) * 100.0

    return {
        "do": round(q_do, 2),
        "temp": round(q_temp, 2),
        "wl": round(q_wl, 2),
        "ph": round(q_ph, 2),
        "turb": round(q_turb, 2),
    }


def compute_wqi(q_vals: dict) -> float:
    """Weighted Geometric Mean: WQI = prod(q_i ^ w_i)."""
    wqi = 1.0
    for k, w in WEIGHTS.items():
        if q_vals[k] <= 0.0:
            return 0.0
        wqi *= (q_vals[k] ** w)
    return round(wqi, 2)


def compute_reward(wqi: float, action_idx: int, beta: float = 12.0) -> float:
    """Thesis Reward: R = (WQI)^2 - beta * sum(Actuator Energy)."""
    aer, pin, pout = ACTIONS[action_idx]
    watts = (
        aer * ACTUATOR_WATTS["aerator"]
        + pin * ACTUATOR_WATTS["pump_in"]
        + pout * ACTUATOR_WATTS["pump_out"]
    )
    wqi_scaled = (wqi / 10.0) ** 2
    energy_penalty = beta * (watts / 100.0)
    return round(wqi_scaled - energy_penalty, 3)


def discretize_state(do, temp, wl_v, ph, turb) -> str:
    s_do = 0 if do < 3.5 else (1 if do < 5.0 else 2)
    s_temp = 0 if temp < 25.0 else (2 if temp > 30.0 else 1)
    s_wl = 0 if wl_v < 1.8 else (2 if wl_v > 2.8 else 1)
    s_ph = 0 if ph < 7.0 else (2 if ph > 8.5 else 1)
    s_turb = 0 if turb <= 5.0 else (1 if turb <= 15.0 else 2)
    return f"{s_do}_{s_temp}_{s_wl}_{s_ph}_{s_turb}"


def step_coupled_physics(do, temp, wl_v, ph, turb, aer, pin, pout, step_idx, rng):
    """Shared coupled physics for both pre-training and benchmarking."""
    hour = (step_idx % 144) / 6.0  # 1 step = 10 min -> 144 steps/day

    # Diurnal ambient temperature shift (warmer afternoons, cooler nights)
    diurnal_temp = 0.06 * math.sin((hour - 8.0) * math.pi / 12.0)

    # Warmer water accelerates oxygen depletion
    do_loss = 0.11 + max(0.0, (temp - 27.0) * 0.025)
    do_gain = (0.55 if aer else 0.0) + (0.28 if (pin and pout) else 0.0)
    do = max(0.0, min(10.0, do - do_loss + do_gain))

    # Evening feeding spike at 18:00 (step_idx % 144 == 108)
    feed_turb = 3.5 if (step_idx % 144 == 108) else 0.0

    if pin and pout:
        temp += (27.2 - temp) * 0.25 + diurnal_temp
        ph += (7.8 - ph) * 0.35
        turb = max(1.0, turb - 5.5 + feed_turb)
    else:
        temp = max(18.0, min(35.0, temp + diurnal_temp + rng.uniform(-0.05, 0.05)))
        ph += rng.uniform(-0.04, 0.04)
        turb = max(1.0, turb + 0.30 + feed_turb)

    wl_v = max(0.5, min(3.6, wl_v + (0.22 if pin else 0.0) - (0.22 if pout else 0.0)))
    return do, temp, wl_v, ph, turb


class QLearningAgent:
    def __init__(self, alpha=0.15, gamma=0.90, epsilon=0.10, beta=12.0):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.beta = beta
        self.q_table = {}

    def _get_q(self, state: str):
        if state not in self.q_table:
            self.q_table[state] = [0.0] * len(ACTIONS)
        return self.q_table[state]

    def select_action(self, state: str, explore: bool = False) -> int:
        if explore and random.random() < self.epsilon:
            return random.randint(0, len(ACTIONS) - 1)
        q_vals = self._get_q(state)
        max_q = max(q_vals)
        best = [i for i, v in enumerate(q_vals) if v == max_q]
        return random.choice(best)

    def update(self, state: str, action: int, reward: float, next_state: str):
        q_curr = self._get_q(state)[action]
        q_next_max = max(self._get_q(next_state))
        self.q_table[state][action] = q_curr + self.alpha * (
            reward + self.gamma * q_next_max - q_curr
        )

    def pretrain(self, episodes: int = 1000):
        """Offline pre-training using the coupled physics model."""
        orig_eps = self.epsilon
        for ep in range(episodes):
            self.epsilon = max(0.05, 1.0 - (ep / (episodes * 0.8)))
            ...
            do = random.uniform(1.5, 7.0)
            temp = random.uniform(22.0, 33.0)
            wl_v = random.uniform(1.3, 3.3)
            ph = random.uniform(6.2, 9.0)
            turb = random.uniform(2.0, 35.0)
            start_step = random.randint(0, 143)

            for step in range(30):
                s = discretize_state(do, temp, wl_v, ph, turb)
                a = self.select_action(s, explore=True)
                aer, pin, pout = ACTIONS[a]

                do, temp, wl_v, ph, turb = step_coupled_physics(
                    do, temp, wl_v, ph, turb, aer, pin, pout, start_step + step, random
                )

                q_vals = normalize_sensors(do, temp, wl_v, ph, turb)
                wqi = compute_wqi(q_vals)
                r = compute_reward(wqi, a, beta=self.beta)
                ns = discretize_state(do, temp, wl_v, ph, turb)
                self.update(s, a, r, ns)

        self.epsilon = orig_eps

    def save(self, path="q_table.json"):
        with open(path, "w") as f:
            json.dump(self.q_table, f, indent=2)

    def load(self, path="q_table.json") -> bool:
        try:
            with open(path, "r") as f:
                self.q_table = json.load(f)
            return True
        except FileNotFoundError:
            return False
