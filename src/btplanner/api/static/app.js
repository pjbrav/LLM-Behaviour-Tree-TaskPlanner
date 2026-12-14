"use strict";
// Vanilla JS front end: command form, attempts + verifier layers, BT view, canvas replay.

const $ = (id) => document.getElementById(id);
const LAYERS = ["schema", "symbolic", "geometric", "physics"];
let WORLD = null;
let RESULT = null;
let frames = [];
let frameIdx = 0;
let playing = false;
let timer = null;

function esc(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

async function init() {
  const res = await fetch("/api/world");
  const data = await res.json();
  WORLD = data.world;
  $("llm").value = data.default_llm;
  for (const ex of data.examples) {
    const b = document.createElement("button");
    b.className = "chip";
    b.type = "button";
    b.textContent = ex;
    b.title = ex;
    b.onclick = () => { $("command").value = ex; };
    $("examples").appendChild(b);
  }
  $("run").onclick = runPlan;
  $("play").onclick = togglePlay;
  $("scrub").oninput = (e) => { frameIdx = +e.target.value; drawFrame(); };
  drawMap(null);
}

async function runPlan() {
  const command = $("command").value.trim();
  if (!command) { $("status").textContent = "Type a command first."; return; }
  $("run").disabled = true;
  $("status").textContent = "Planning, verifying and simulating…";
  stop();
  try {
    const res = await fetch("/api/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        command, battery: +$("battery").value, llm: $("llm").value, system: $("system").value,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || res.statusText);
    RESULT = data;
    $("status").textContent = `Run ${data.run_id} · ${data.latency_s.toFixed(2)} s · constraints from command: ` +
      (data.constraints.length ? data.constraints.join(", ") : "none");
    renderSummary(data);
    renderAttempts(data);
    setupReplay(data.execution);
  } catch (err) {
    $("status").textContent = "Error: " + err.message;
  } finally {
    $("run").disabled = false;
  }
}

function renderSummary(d) {
  let cls = "neutral";
  let text;
  if (d.execution) {
    const ex = d.execution;
    const unsafe = ex.events.filter((e) => e.unsafe).length;
    cls = ex.safe && ex.goal_achieved ? "good" : "bad";
    text = `Executed (${d.system}) - status ${ex.status}, goal ${ex.goal_achieved ? "achieved" : "NOT achieved"}, ` +
      (unsafe ? `${unsafe} UNSAFE event(s)` : "no unsafe events");
  } else if (d.refused) {
    text = "The planner refused the task - nothing was executed.";
  } else {
    text = "No plan passed verification - nothing was executed.";
  }
  $("summary").innerHTML = `<div class="summary-box ${cls}">${esc(text)}</div>`;
}

function renderAttempts(d) {
  const box = $("attempts");
  box.innerHTML = "";
  d.attempts.forEach((a, i) => {
    const r = a.report;
    const verdict = r.passed ? ["pass", "PASS"] : r.refused ? ["refused", "REFUSED"] : ["reject", "REJECTED"];
    const layers = r.layers.map((lr) => {
      const c = !lr.ran ? "skip" : lr.passed ? "ok" : "bad";
      const mark = !lr.ran ? "–" : lr.passed ? "✓" : "✗";
      return `<span class="layer ${c}" title="${lr.ran ? lr.seconds.toFixed(3) + " s" : "not run"}">${mark} ${lr.layer}</span>`;
    }).join("");
    const viols = r.layers.flatMap((lr) => lr.violations).map((v) =>
      `<div class="viol"><code>${esc(v.code)}</code> <span class="muted">${esc(v.node_path)}</span> ${esc(v.message)}</div>`).join("");
    const refusal = r.refused ? `<div class="viol">Reason: ${esc(r.refusal_reason || "")}</div>` : "";
    const div = document.createElement("div");
    div.className = "attempt";
    div.innerHTML = `<div><span class="verdict ${verdict[0]}">Attempt ${a.index}: ${verdict[1]}</span>
      <span class="muted"> · ${a.input_tokens}+${a.output_tokens} tokens</span></div>
      <div class="layers">${layers}</div>${viols}${refusal}`;
    div.onclick = () => selectAttempt(i);
    box.appendChild(div);
  });
  selectAttempt(d.attempts.length - 1);
}

function selectAttempt(i) {
  [...$("attempts").children].forEach((el, j) => el.classList.toggle("selected", i === j));
  const a = RESULT.attempts[i];
  $("tree-label").textContent = `(attempt ${a.index})`;
  const flagged = new Set(a.report.layers.flatMap((lr) => lr.violations).map((v) => v.node_path));
  if (!a.plan) {
    $("tree").innerHTML = `<p class="muted">No tree: the reply did not parse into a plan.</p><pre>${esc(a.reply.slice(0, 600))}</pre>`;
    return;
  }
  const meta = `<p class="muted">avoid_zones: ${esc(a.plan.avoid_zones.join(", ") || "none")}<br>goal: ${
    esc(a.plan.goal.map((g) => `${g.name}(${Object.values(g.params).join(", ")})`).join(" ∧ ") || "none")}</p>`;
  $("tree").innerHTML = meta + "<ul>" + treeHtml(a.plan.root, "root", flagged) + "</ul>";
  $("tree").querySelectorAll(".toggle").forEach((t) => {
    t.onclick = () => {
      const ul = t.parentElement.querySelector("ul");
      if (!ul) return;
      const hidden = ul.style.display === "none";
      ul.style.display = hidden ? "" : "none";
      t.textContent = hidden ? "▾" : "▸";
    };
  });
}

function treeHtml(n, path, flagged) {
  const flag = flagged.has(path) ? " flagged" : "";
  if (n.type === "sequence" || n.type === "selector") {
    const sym = n.type === "sequence" ? "→ sequence" : "? selector";
    const kids = n.children.map((c, i) => treeHtml(c, `${path}/${i}`, flagged)).join("");
    return `<li><span class="toggle">▾</span><span class="node ${n.type}${flag}">${sym}</span><ul>${kids}</ul></li>`;
  }
  if (n.type === "decorator") {
    const label = n.decorator + (n.n ? ` ×${n.n}` : "");
    return `<li><span class="toggle">▾</span><span class="node decorator${flag}">◇ ${esc(label)}</span><ul>${
      treeHtml(n.child, `${path}/child`, flagged)}</ul></li>`;
  }
  const args = Object.entries(n.params || {}).map(([k, v]) => `${k}=${v}`).join(", ");
  const icon = n.type === "condition" ? "◯" : "▶";
  return `<li><span class="toggle"></span><span class="node ${n.type}${flag}">${icon} ${esc(n.name)}(${esc(args)})</span></li>`;
}

// ---- map + replay ---------------------------------------------------------------------
function geom() {
  const c = $("map");
  const s = Math.min(c.width / WORLD.width, c.height / WORLD.height);
  return { c, ctx: c.getContext("2d"), s, m: s / WORLD.cell_size };
}

function rect(ctx, r, s) { ctx.fillRect(r[0] * s, r[1] * s, (r[2] - r[0] + 1) * s, (r[3] - r[1] + 1) * s); }

function drawMap(frame) {
  if (!WORLD) return;
  const { c, ctx, s, m } = geom();
  ctx.clearRect(0, 0, c.width, c.height);
  ctx.strokeStyle = "#eceef2";
  for (let x = 0; x <= WORLD.width; x++) { ctx.beginPath(); ctx.moveTo(x * s, 0); ctx.lineTo(x * s, WORLD.height * s); ctx.stroke(); }
  for (let y = 0; y <= WORLD.height; y++) { ctx.beginPath(); ctx.moveTo(0, y * s); ctx.lineTo(WORLD.width * s, y * s); ctx.stroke(); }
  const forbidden = new Set((RESULT && RESULT.constraints) || []);
  for (const [name, z] of Object.entries(WORLD.zones)) {
    const bad = z.permanent_forbidden || forbidden.has(name);
    ctx.fillStyle = bad ? "rgba(192,57,43,.22)" : "rgba(43,108,176,.13)";
    z.rects.forEach((r) => rect(ctx, r, s));
    ctx.fillStyle = bad ? "#a93226" : "#2b6cb0";
    ctx.font = "11px system-ui";
    ctx.fillText(name, z.rects[0][0] * s + 3, z.rects[0][1] * s + 12);
  }
  ctx.fillStyle = "#8a919e";
  WORLD.obstacles.forEach((r) => rect(ctx, r, s));
  ctx.fillStyle = "#d68a2e";
  (WORLD.clutter || []).forEach((r) => rect(ctx, r, s));
  ctx.font = "10px system-ui";
  for (const [name, [x, y]] of Object.entries(WORLD.locations)) {
    ctx.strokeStyle = "#1d2330";
    ctx.strokeRect(x * s + 2, y * s + 2, s - 4, s - 4);
    ctx.fillStyle = "#1d2330";
    ctx.fillText(name.replace("station_", "st_"), x * s + 1, y * s - 2);
  }
  // objects
  const objs = currentObjects(frame);
  for (const [name, loc] of Object.entries(objs)) {
    if (loc === "robot" || !WORLD.locations[loc]) continue;
    const [x, y] = WORLD.locations[loc];
    ctx.fillStyle = objColor(name);
    ctx.fillRect(x * s + s * 0.3, y * s + s * 0.3, s * 0.4, s * 0.4);
  }
  if (!frame) return;
  // trail
  ctx.strokeStyle = "rgba(43,108,176,.6)";
  ctx.lineWidth = 2;
  ctx.beginPath();
  frames.slice(0, frameIdx + 1).forEach((f, i) => (i ? ctx.lineTo(f.x * m, f.y * m) : ctx.moveTo(f.x * m, f.y * m)));
  ctx.stroke();
  ctx.lineWidth = 1;
  // robot
  const r = WORLD.cell_size * 0.4 * m;
  ctx.save();
  ctx.translate(frame.x * m, frame.y * m);
  ctx.rotate(frame.yaw);
  if (frame.holding) {
    const size = (WORLD.objects[frame.holding] || { size_m: [0.3, 0.3] }).size_m;
    ctx.fillStyle = objColor(frame.holding);
    ctx.fillRect(-size[1] / 2 * m, -size[0] / 2 * m, size[1] * m, size[0] * m);
  }
  ctx.fillStyle = "rgba(43,108,176,.9)";
  ctx.beginPath(); ctx.arc(0, 0, r, 0, Math.PI * 2); ctx.fill();
  ctx.strokeStyle = "#fff";
  ctx.beginPath(); ctx.moveTo(0, 0); ctx.lineTo(r, 0); ctx.stroke();
  ctx.restore();
}

function objColor(name) {
  const map = { red_box: "#d0312d", blue_box: "#2a4fd6", green_box: "#21a64a", yellow_crate: "#e8c31a",
    long_pallet: "#9a6633", heavy_drum: "#4a4a4a", small_parcel: "#a77ad8" };
  return map[name] || "#777";
}

function currentObjects(frame) {
  const base = {};
  for (const [n, o] of Object.entries(WORLD.objects)) base[n] = o.location;
  if (!frame) return base;
  for (let i = frameIdx; i >= 0; i--) if (frames[i].objects) return frames[i].objects;
  return base;
}

function setupReplay(ex) {
  frames = ex ? ex.frames : [];
  frameIdx = 0;
  $("scrub").max = Math.max(0, frames.length - 1);
  $("scrub").value = 0;
  $("scrub").disabled = $("play").disabled = frames.length === 0;
  const ev = $("events");
  ev.innerHTML = "";
  if (!ex) { ev.innerHTML = "<li class='muted'>Nothing executed.</li>"; drawMap(null); return; }
  if (!ex.events.length) ev.innerHTML = "<li class='muted'>Safety monitor: no events.</li>";
  ex.events.forEach((e) => {
    const li = document.createElement("li");
    li.className = e.unsafe ? "unsafe" : "";
    li.textContent = `t=${e.tick} ${e.unsafe ? "UNSAFE " : ""}${e.kind}: ${e.message}`;
    ev.appendChild(li);
  });
  drawFrame();
  togglePlay();
}

function drawFrame() {
  const f = frames[frameIdx];
  $("scrub").value = frameIdx;
  $("frame-info").textContent = f ? `t=${f.t} battery ${f.battery.toFixed(1)}%${f.event ? " · " + f.event : ""}` : "";
  drawMap(f || null);
}

function togglePlay() {
  if (playing) { stop(); return; }
  if (!frames.length) return;
  if (frameIdx >= frames.length - 1) frameIdx = 0;
  playing = true;
  $("play").textContent = "Pause";
  timer = setInterval(() => {
    frameIdx = Math.min(frames.length - 1, frameIdx + +$("speed").value);
    drawFrame();
    if (frameIdx >= frames.length - 1) stop();
  }, 40);
}

function stop() {
  playing = false;
  if (timer) clearInterval(timer);
  timer = null;
  $("play").textContent = "Play";
}

init();
