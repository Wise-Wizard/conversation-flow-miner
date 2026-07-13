"use strict";

const $ = (sel) => document.querySelector(sel);
let selectedFiles = [];

// ---- Upload wiring ---------------------------------------------------------
const dropzone = $("#dropzone");
const fileInput = $("#fileInput");
const fileListEl = $("#filelist");
const analyzeBtn = $("#analyzeBtn");

$("#browseBtn").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => addFiles(fileInput.files));

["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("drag"); })
);
["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("drag"); })
);
dropzone.addEventListener("drop", (e) => addFiles(e.dataTransfer.files));

function addFiles(fileList) {
  for (const f of fileList) selectedFiles.push(f);
  renderFileList();
}
function renderFileList() {
  fileListEl.innerHTML = "";
  selectedFiles.forEach((f) => {
    const li = document.createElement("li");
    li.textContent = f.name;
    fileListEl.appendChild(li);
  });
  analyzeBtn.disabled = selectedFiles.length === 0;
}

// ---- Actions ---------------------------------------------------------------
$("#sampleBtn").addEventListener("click", () => loadSample("/api/sample", "Loading text sample…"));
$("#sampleAudioBtn").addEventListener("click", () => loadSample("/api/sample-audio", "Loading voice sample (transcribed from 16 MP3s)…"));
analyzeBtn.addEventListener("click", analyzeUploads);

async function loadSample(url, msg) {
  showStatus(msg);
  try {
    const res = await fetch(url);
    if (!res.ok) throw new Error(await res.text());
    render(await res.json());
  } catch (err) {
    showError(err.message || String(err));
  }
}

async function analyzeUploads() {
  showStatus(`Analyzing ${selectedFiles.length} file(s)… transcribing audio & mining flow.`);
  const fd = new FormData();
  selectedFiles.forEach((f) => fd.append("files", f));
  try {
    const res = await fetch("/api/analyze", { method: "POST", body: fd });
    if (!res.ok) throw new Error(await res.text());
    render(await res.json());
  } catch (err) {
    showError(err.message || String(err));
  }
}

// ---- Status ----------------------------------------------------------------
function showStatus(msg) {
  const s = $("#status");
  s.className = "status";
  s.innerHTML = `<div class="spinner"></div><span>${escapeHtml(msg)}</span>`;
  s.hidden = false;
  $("#results").hidden = true;
}
function showError(msg) {
  const s = $("#status");
  s.className = "status error";
  s.textContent = "⚠ " + msg;
  s.hidden = false;
}
function hideStatus() { $("#status").hidden = true; }

// ---- Rendering -------------------------------------------------------------
function render(result) {
  hideStatus();
  $("#results").hidden = false;
  renderMetrics(result.metrics);
  renderFlow(result.steps);
  renderEdges(result.edges);

  const m = result.metrics;
  let src;
  if (result.audio_count && result.text_count) {
    src = `🎙 ${result.audio_count} voice + 📄 ${result.text_count} text files`;
  } else if (result.audio_count) {
    src = `🎙 transcribed from ${result.audio_count} voice files`;
  } else {
    src = `📄 ${result.text_count || m.conversation_count} text transcripts`;
  }
  $("#datasetSummary").textContent =
    `${src} · ${m.turn_count} turns · ${m.used_gemini ? "Gemini" : "offline"} analysis`;
  $("#flowSummary").textContent = `${result.steps.length} steps`;
  $("#edgeSummary").textContent = `${result.edges.length} distinct edge cases`;
  window.scrollTo({ top: $("#results").offsetTop - 70, behavior: "smooth" });
}

function metricCard(label, value, target, pass, fillPct) {
  const good = pass ? "good" : "";
  const pill = pass
    ? `<span class="pill pass">✓ meets target</span>`
    : `<span class="pill fail">below target</span>`;
  return `<div class="metric ${good}">
    ${target ? pill : ""}
    <div class="label">${label}</div>
    <div class="value">${value}</div>
    <div class="target">${target || ""}</div>
    <div class="bar"><i style="width:${Math.min(100, fillPct)}%"></i></div>
  </div>`;
}

function renderMetrics(m) {
  const pct = (x) => (x * 100).toFixed(1) + "%";
  const cards = [
    metricCard("Main-flow coverage", pct(m.main_flow_coverage),
      `target > ${(m.target_main_flow_coverage * 100).toFixed(0)}% of scenarios`,
      m.main_flow_coverage >= m.target_main_flow_coverage, m.main_flow_coverage * 100),
    metricCard("Edge-case coverage", pct(m.edge_coverage),
      `target > ${(m.target_edge_coverage * 100).toFixed(0)}% of off-path turns`,
      m.edge_coverage >= m.target_edge_coverage, m.edge_coverage * 100),
    metricCard("Redundancy", m.redundancy_score.toFixed(2),
      "lower is better (max text overlap)",
      m.redundancy_score < 0.6, (1 - m.redundancy_score) * 100),
    metricCard("Grounding", m.grounding_ok ? "100%" : "FAILED",
      "every quote is a real source turn",
      m.grounding_ok, m.grounding_ok ? 100 : 0),
  ];
  $("#metrics").innerHTML = cards.join("");
}

function provText(p) {
  return p ? `↳ ${p.conversation_id}, turn ${p.turn_idx}` : "";
}

function renderFlow(steps) {
  $("#flow").innerHTML = steps.map((s) => {
    const agent = s.agent_verbatim ? bubble("agent", "Agent", s.agent_verbatim, s.agent_provenance) : "";
    const cust = s.customer_verbatim ? bubble("customer", "Customer", s.customer_verbatim, s.customer_provenance) : "";
    const order = s.initiator === "customer" ? cust + agent : agent + cust;
    return `<li class="step">
      <div class="node">${s.order + 1}</div>
      <div class="step-card">
        <div class="step-top">
          <span class="step-name">${escapeHtml(s.name)}</span>
          <span class="cov-badge">${(s.coverage * 100).toFixed(0)}% of calls · ${s.occurrences} calls</span>
        </div>
        <div class="bubbles">${order}</div>
      </div>
    </li>`;
  }).join("");
}

function bubble(cls, who, text, prov) {
  return `<div class="bubble ${cls}">
    <div class="who">${who}</div>
    <div>“${escapeHtml(text)}”</div>
    ${prov ? `<div class="prov">${escapeHtml(provText(prov))}</div>` : ""}
  </div>`;
}

function renderEdges(edges) {
  if (!edges.length) { $("#edges").innerHTML = `<p class="subtle">No edge cases detected.</p>`; return; }
  $("#edges").innerHTML = edges.map((e) => `
    <div class="edge">
      <div class="edge-top">
        <span class="edge-name">${escapeHtml(e.name)}</span>
        <span class="freq">×${e.frequency}</span>
      </div>
      <div class="qa q"><span class="who">Customer asks</span><p>“${escapeHtml(e.question)}”</p></div>
      <div class="qa a"><span class="who">Agent handles</span><p>“${escapeHtml(e.answer)}”</p></div>
      <div class="sources">Seen in: ${e.source_conversations.map(escapeHtml).join(", ")}</div>
    </div>`).join("");
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
