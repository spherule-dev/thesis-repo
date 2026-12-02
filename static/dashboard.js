let simTimer = null;
let chartView = "wqi"; // "wqi" or "wl"
let lastHistory = [];

const ctx = document.getElementById("trendChart").getContext("2d");
const chart = new Chart(ctx, {
  type: "line",
  data: { labels: [], datasets: [] },
  options: {
    responsive: true,
    maintainAspectRatio: false,
    animation: false,
    plugins: { legend: { labels: { color: "#94a3b8", boxWidth: 12 } } },
    scales: {
      x: { ticks: { color: "#64748b" }, grid: { color: "#1e293b" } },
      y: { ticks: { color: "#64748b" }, grid: { color: "#1e293b" } }
    }
  }
});

function setChartView(view) {
  chartView = view;
  document.getElementById("tabWqi").classList.toggle("active", view === "wqi");
  document.getElementById("tabWl").classList.toggle("active", view === "wl");
  document.getElementById("chartTitle").innerText =
    view === "wqi" ? "Water Quality Index (RL vs. Control)" : "Analog Water Level (Raw vs. Filtered)";
  renderChart();
}

function renderChart() {
  chart.data.labels = lastHistory.map(h => h.t);
  if (chartView === "wqi") {
    chart.options.scales.y.min = 0;
    chart.options.scales.y.max = 100;
    chart.data.datasets = [
      { label: "RL WQI", data: lastHistory.map(h => h.rl_wqi), borderColor: "#10b981", tension: 0.25, pointRadius: 2 },
      { label: "Control WQI", data: lastHistory.map(h => h.ctrl_wqi), borderColor: "#ef4444", tension: 0.25, pointRadius: 2 }
    ];
  } else {
    chart.options.scales.y.min = 0;
    chart.options.scales.y.max = 4;
    chart.data.datasets = [
      { label: "Raw Analog (V)", data: lastHistory.map(h => h.wl_raw), borderColor: "#f59e0b", borderDash: [4, 4], tension: 0.1, pointRadius: 2 },
      { label: "Filtered (V)", data: lastHistory.map(h => h.wl_filt), borderColor: "#38bdf8", tension: 0.25, pointRadius: 2 }
    ];
  }
  chart.update("none");
}

function renderTank(prefix, t, poll) {
  document.getElementById(`${prefix}_wqi`).innerText = t.wqi.toFixed(1);
  document.getElementById(`${prefix}_energy`).innerText = `${t.energy_kwh.toFixed(4)} kWh`;
  document.getElementById(`${prefix}_do`).innerText = `${t.sensors.do}`;
  document.getElementById(`${prefix}_temp`).innerText = `${t.sensors.temp}°C`;
  document.getElementById(`${prefix}_ph`).innerText = `${t.sensors.ph}`;
  document.getElementById(`${prefix}_turb`).innerText = `${t.sensors.turb}`;
  document.getElementById(`${prefix}_wl`).innerText = `${t.sensors.wl_filtered}V`;

  const pollEl = document.getElementById(`${prefix}_wl_int`);
  pollEl.innerText = poll.pumps_active ? `WL Poll: ${poll.wl_interval_s}s (Pump Active)` : `WL Poll: ${poll.wl_interval_s}s`;
  pollEl.className = poll.pumps_active ? "sub-pill fast" : "sub-pill";

  document.getElementById(`${prefix}_acts`).innerHTML = Object.entries(t.actuators)
    .map(([k, v]) => `<div class="act-item ${v ? "on" : ""}"><span class="dot"></span>${k}</div>`)
    .join("");
}

async function refresh() {
  const res = await fetch("/api/state");
  const d = await res.json();

  if (d.mode === "simulation") {
    const simHours = ((d.step_count * d.standard_interval_s) / 3600).toFixed(1);
    document.getElementById("modeBadge").innerText = `SIMULATION (${simHours}h)`;
  } else {
    const rlSeen = document.getElementById("rl_seen");
    const ctrlSeen = document.getElementById("ctrl_seen");
    if (rlSeen) rlSeen.innerText = `RL Board: ${d.rl.last_seen || "Waiting..."}`;
    if (ctrlSeen) ctrlSeen.innerText = `Control Board: ${d.control.last_seen || "Waiting..."}`;
  }

  renderTank("rl", d.rl, d.polling.rl);
  renderTank("ctrl", d.control, d.polling.control);

  lastHistory = d.history;
  renderChart();
}

async function stepSim(steps = 1) {
  await fetch("/api/sim/step", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ steps })
  });
  refresh();
}

function toggleSim() {
  const btn = document.getElementById("simBtn");
  if (simTimer) {
    clearInterval(simTimer);
    simTimer = null;
    btn.innerText = "Start";
  } else {
    simTimer = setInterval(() => stepSim(1), 1000);
    btn.innerText = "Pause";
  }
}

async function injectFault(type) {
  await fetch("/api/sim/fault", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ type })
  });
  refresh();
}

refresh();
setInterval(refresh, 2000);
