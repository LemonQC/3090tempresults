"use strict";
const node = id => document.getElementById(id);
const write = (id, value) => { node(id).textContent = value ?? "—"; };
const statusNames = {
  RECORDING: "正在写入", COMPLETE: "已保存完整记录", NO_RECENT_DATA: "近期无新记录",
  ERROR: "执行出错", BLOCKED: "未满足运行条件"
};
const labels = {1: "成功", 0: "失败", "-1": "未知"};
const methodNames = {geometry: "几何", random: "随机", ppo: "PPO", ppo_standard: "标准 PPO",
  cad: "CAD", rgbd: "双 RGB-D", direct_multiview: "多视角直接抓取"};
const phaseNames = {
  interaction: "连续接触", manipulation_approach: "接近物体", withdraw: "回撤",
  return_view: "回到观测位", postmanipulation_settle: "稳定检查", pregrasp: "预抓取",
  approach: "抓取接近", hold: "抬升保持", lift: "抬升", close: "闭合夹爪",
  physical_settle: "物体落稳", start_clearance: "检查起始净空", gpu_trace_replay: "GPU 物理回放"
};
let model;
let refreshInProgress = false;

function options(id, items, preferred) {
  const select = node(id);
  const values = items.map(o => o.value);
  if (Array.from(select.options).map(o => o.value).join("\n") !== values.join("\n")) {
    select.replaceChildren(...items.map(o => new Option(o.label, o.value)));
  }
  if (values.includes(preferred)) select.value = preferred;
}

function table(id, headings, rows, empty) {
  const container = node(id);
  if (!rows.length) {
    const text = document.createElement("div");
    text.className = "empty";
    text.textContent = empty;
    container.replaceChildren(text);
    return;
  }
  const grid = document.createElement("table");
  const head = grid.createTHead().insertRow();
  for (const heading of headings) {
    const cell = document.createElement("th");
    cell.textContent = heading;
    head.append(cell);
  }
  const body = grid.createTBody();
  for (const row of rows) {
    const line = body.insertRow();
    for (const entry of row) line.insertCell().textContent = entry ?? "—";
  }
  container.replaceChildren(grid);
}

function chart(rows) {
  const mode = node("metric").value.split(".");
  const values = rows.map(r => mode.reduce((v, key) => v?.[key], r));
  const samples = rows.map((r, i) => ({x: r.update, y: values[i]})).filter(p => Number.isFinite(p.y));
  const canvas = node("curve");
  node("empty-chart").hidden = samples.length > 0;
  canvas.style.display = samples.length ? "block" : "none";
  if (!samples.length) return;
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const scale = window.devicePixelRatio || 1;
  canvas.width = width * scale;
  canvas.height = height * scale;
  const c = canvas.getContext("2d");
  c.scale(scale, scale);
  const left = 57, right = width - 18, top = 22, bottom = height - 38;
  const max = Math.max(...samples.map(p => p.y)), min = Math.min(...samples.map(p => p.y));
  const padding = Math.max((max-min)*.1, mode.length === 1 ? .5 : .001);
  const low = min - padding, high = max + padding;
  const first = samples[0].x, last = samples.at(-1).x;
  const x = v => first === last ? (left+right)/2 : left + (v-first)/(last-first)*(right-left);
  const y = v => bottom - (v-low)/(high-low)*(bottom-top);
  c.font = "11px monospace";
  c.strokeStyle = "#394953";
  c.fillStyle = "#a7b8c6";
  for (let i = 0; i <= 4; i++) {
    const v = low + (high-low)*i/4;
    c.beginPath(); c.moveTo(left, y(v)); c.lineTo(right, y(v)); c.stroke();
    c.fillText(Number(v.toPrecision(3)).toString(), 5, y(v)+4);
  }
  const indices = samples.length <= 6 ? samples : samples.filter((_, i) => i === 0 || i === samples.length - 1 || i % Math.ceil(samples.length/5) === 0);
  for (const p of indices) c.fillText(String(p.x), x(p.x)-3, bottom+19);
  c.strokeStyle = c.fillStyle = "#76dac2";
  c.lineWidth = 2;
  c.beginPath();
  samples.forEach((p, i) => i === 0 ? c.moveTo(x(p.x), y(p.y)) : c.lineTo(x(p.x), y(p.y)));
  c.stroke();
  for (const p of samples) {
    c.beginPath(); c.arc(x(p.x), y(p.y), 4, 0, 2*Math.PI); c.fill();
  }
}

function video() {
  const value = node("clips").value;
  const player = node("video");
  if (value && player.dataset.current !== value) {
    const format = player.canPlayType('video/mp4; codecs="avc1.64001e"') ? "video" : "webm";
    player.src = "/" + format + "/" + value.split("/").map(encodeURIComponent).join("/");
    player.dataset.current = value;
  }
}

function render(data) {
  const r = data.selected ?? {ppo: [], control: {}, bank: {}, asset_audit: {}, counts: {}, grasp: [], recovery: []};
  const last = r.ppo.at(-1);
  const card = data.gpu[0];
  const stages = [r.stage, r.physics ?? r.asset_audit.device, r.learner,
    r.objective === "mujoco_orientation" ? "MuJoCo 对齐目标" : null].filter(Boolean).join(" · ");
  options("run", data.runs.map(name => ({value: name, label: name})), r.id);
  write("stage", stages);
  write("live", statusNames[r.status] ?? "没有实验记录");
  node("live").classList.toggle("error", r.status === "ERROR");
  write("updates", r.target_updates ? `${last?.update ?? 0} / ${r.target_updates}` : "—");
  write("steps", last ? `${last.interaction_transitions.toLocaleString()} 条策略转移` : "");
  const gpuReplay = r.asset_audit.worlds;
  write("phase", gpuReplay ? "GPU 物理回放" : phaseNames[r.control.phase] ?? r.control.phase);
  write("ticks", gpuReplay ? `${gpuReplay} 个场景 · ${Math.round(r.asset_audit.world_control_steps_per_s)} 环境控制步/s` :
    r.control.target_control_rows ? `${r.control.worlds} 个场景 · ${r.control.control_rows} / ${r.control.target_control_rows} 控制步` :
    r.control.control_rows ? `当前片段 ${r.control.control_rows} 控制步` : "");
  write("gpu", card ? `${card.utilization}%` : "—");
  write("memory", card ? `${card.name} · ${(card.memory/1024).toFixed(1)} / ${(card.memory_total/1024).toFixed(0)} GiB` : "");
  const counts = Object.keys(r.bank).length ? r.bank : r.counts;
  write("labels", Object.keys(counts).length ? [1, 0, -1].map(k => counts[k] ?? 0).join(" / ") :
    gpuReplay ? `${r.asset_audit.contact_based_hold_diagnostic} / ${gpuReplay}` :
    r.asset_audit.expected ? `${r.asset_audit.passed} / ${r.asset_audit.expected}` : "—");
  write("denominator", Object.keys(counts).length ? "成功 / 失败 / 未知" :
    gpuReplay ? "GPU 同轨迹保持诊断 / 场景" :
    r.asset_audit.expected ? "通过稳定窗口 / 全部场景" : r.candidate_rank ? `最近候选 rank ${r.candidate_rank}` : "");
  const ppo = r.ppo.slice(-12).reverse();
  table("update-table", ["更新", "累计转移", "物理尝试", "连续恢复", "新成功经验", "更新耗时"],
    ppo.map(u => [u.update, u.interaction_transitions, u.verification_attempts, u.continuous_recovery,
      u.new_positives, `${u.seconds.toFixed(1)} s`]), "逐更新数据尚未写入");
  const recovered = r.recovery.length > 0;
  const results = recovered ? r.recovery.map(v => [methodNames[v.method] ?? v.method, v.object_id,
    labels[v.physical_grasp_label], v.continuous_recovery ? "是" : "否", v.verification_status]) :
    r.grasp.map(v => [methodNames[v.method] ?? v.method, v.object_id, labels[v.label], v.physical_attempts, v.verdict]);
  table("outcomes", ["方法", "物体", "物理抓取", recovered ? "连续恢复" : "尝试", "执行状态"],
    results.slice().reverse(), "等待物理验证结果");
  const clip = node("clips").value;
  options("clips", data.videos.map(v => ({label: v.title, value: v.path})), clip);
  video();
  write("refreshed", `最近刷新 ${new Date(data.time).toLocaleTimeString()}`);
  chart(r.ppo);
}

async function refresh() {
  if (refreshInProgress) return;
  refreshInProgress = true;
  try {
    const preferred = new URLSearchParams(location.search).get("run");
    const response = await fetch("/api/status?" + new URLSearchParams({run: node("run").value || preferred || ""}), {cache: "no-store"});
    if (!response.ok) throw new Error(`状态接口 ${response.status}`);
    model = await response.json();
    render(model);
  } catch (error) {
    write("live", error.message);
    node("live").classList.add("error");
  } finally {
    refreshInProgress = false;
  }
}
node("run").addEventListener("change", refresh);
node("metric").addEventListener("change", () => chart(model?.selected?.ppo ?? []));
node("clips").addEventListener("change", video);
node("video").addEventListener("error", () => {
  const player = node("video");
  if (player.currentSrc.startsWith(location.origin + "/video/")) {
    player.src = player.currentSrc.replace(location.origin + "/video/", location.origin + "/webm/");
  }
});
window.addEventListener("resize", () => chart(model?.selected?.ppo ?? []));
refresh();
setInterval(refresh, 4000);
