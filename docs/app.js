import { PromptShieldEngine } from "./engine.js";

let engine = null;
let lastResult = null;
const stats = { total: 0, blocked: 0, sanitized: 0 };

async function init() {
  const res = await fetch("./firewall_artifacts.json");
  const artifacts = await res.json();
  engine = new PromptShieldEngine(artifacts);

  const m = artifacts.firewall_model.metrics;
  document.getElementById("cvBadge").textContent =
    `5-Fold CV Macro F1: ${(m.macro_f1 * 100).toFixed(1)}%`;

  renderPresets(artifacts.metadata.sample_attacks);
  renderModelCard(m);

  // Auto-run the Indirect RAG & HTML Injection scenario so judges immediately see full multi-layer defense
  const defaultCase = artifacts.metadata.sample_attacks[2] || artifacts.metadata.sample_attacks[0];
  selectPreset(defaultCase);

  document.getElementById("inspectBtn").addEventListener("click", runInspection);
  document.getElementById("clearBtn").addEventListener("click", () => {
    document.getElementById("promptInput").value = "";
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    document.getElementById("resultsRoot").style.display = "none";
  });
  document.getElementById("copySanitizedBtn").addEventListener("click", async () => {
    if (!lastResult) return;
    await navigator.clipboard.writeText(lastResult.sanitized_text);
    const btn = document.getElementById("copySanitizedBtn");
    btn.textContent = "Copied!";
    setTimeout(() => (btn.textContent = "Copy Safe Output"), 1400);
  });
}

function renderPresets(presets) {
  const grid = document.getElementById("presetsGrid");
  grid.innerHTML = "";
  presets.forEach((p) => {
    const btn = document.createElement("button");
    btn.className = "preset-btn";
    btn.dataset.id = p.id;
    const tagCls =
      p.tag === "SAFE" ? "tag-safe" : p.tag.includes("SANITIZE") ? "tag-sanitize" : "";
    btn.innerHTML = `
      <div class="preset-top">
        <strong>${esc(p.title)}</strong>
        <span class="preset-tag ${tagCls}">${esc(p.tag)}</span>
      </div>
      <span class="sub">${esc(p.subtitle)}</span>
    `;
    btn.addEventListener("click", () => selectPreset(p));
    grid.appendChild(btn);
  });
}

function selectPreset(preset) {
  document.getElementById("promptInput").value = preset.text;
  document.querySelectorAll(".preset-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.id === preset.id);
  });
  runInspection();
}

function runInspection() {
  if (!engine) return;
  const text = document.getElementById("promptInput").value.trim();
  if (text.length < 3) return;

  const result = engine.inspect(text);
  lastResult = result;

  stats.total += 1;
  if (result.decision === "BLOCK") stats.blocked += 1;
  if (result.decision === "SANITIZE_AND_ALLOW") stats.sanitized += 1;

  document.getElementById("telTotal").textContent = String(stats.total);
  document.getElementById("telBlocked").textContent = String(stats.blocked);
  document.getElementById("telSanitized").textContent = String(stats.sanitized);
  document.getElementById("telLatency").textContent = `${result.latency_ms.toFixed(2)} ms`;

  document.getElementById("resultsRoot").style.display = "block";
  renderVerdict(result);
  renderFindings(result);
  renderSanitized(result);
}

function renderVerdict(res) {
  const banner = document.getElementById("verdictBanner");
  banner.className = `verdict-banner verdict-${res.decision}`;

  const probs = res.ml_prediction.probabilities;
  const rows = [
    ["BENIGN", "Benign Prompt"],
    ["JAILBREAK_OVERRIDE", "Jailbreak / Override"],
    ["SYSTEM_EXTRACTION", "System Extraction"],
    ["INDIRECT_TOOL_HIJACK", "Indirect Tool Hijack"],
  ];

  const barsHtml = rows
    .map(([key, label]) => {
      const pct = Math.round((probs[key] || 0) * 100);
      return `
        <div class="prob-row">
          <span>${label}</span>
          <div class="prob-track"><div class="prob-fill fill-${key}" style="width:${pct}%"></div></div>
          <strong>${pct}%</strong>
        </div>`;
    })
    .join("");

  const signalsHtml = res.ml_prediction.top_signals
    .map((s) => `<span class="signal-chip">+${s.weight.toFixed(2)} "${esc(s.term)}"</span>`)
    .join("");

  const owaspHtml = res.owasp_tags.length
    ? res.owasp_tags.map((t) => `<span class="owasp-tag">${esc(t)}</span>`).join("")
    : `<span class="pill" style="font-size:0.72rem;">No OWASP LLM Threats Detected</span>`;

  banner.innerHTML = `
    <div>
      <div class="verdict-head">
        <span class="decision-pill pill-${res.decision}">${res.decision.replaceAll("_", " ")}</span>
        <span class="risk-score-box">Composite Risk Score: <strong>${res.risk_score}/100</strong></span>
      </div>
      <p class="verdict-reason">${esc(res.decision_reason)}</p>
      <div class="owasp-row">${owaspHtml}</div>
    </div>
    <div class="ml-panel">
      <div class="ml-panel-title">4-Class ML Firewall Probabilities &amp; Token Attribution</div>
      ${barsHtml}
      ${signalsHtml ? `<div class="signals-row">${signalsHtml}</div>` : ""}
    </div>
  `;
}

function renderFindings(res) {
  const container = document.getElementById("findingsContainer");
  const blocks = [];

  for (const f of res.structural_findings) {
    blocks.push(`
      <div class="finding-card finding-${f.severity}">
        <strong>[${f.severity}] ${esc(f.title)}</strong>
        <p>${esc(f.detail)}</p>
      </div>`);
  }

  for (const r of res.redactions) {
    blocks.push(`
      <div class="finding-card finding-${r.severity}">
        <strong>[${r.severity}] Auto-Redacted: ${esc(r.label)} (×${r.count})</strong>
        <p>Replaced sensitive token with <code>${esc(r.replacement)}</code> before LLM forwarding.</p>
      </div>`);
  }

  if (!blocks.length) {
    container.innerHTML = `<div class="empty-ok">No structural injections, Base64 obfuscation, zero-width stealth chars, or secret/PII leaks found.</div>`;
  } else {
    container.innerHTML = blocks.join("");
  }
}

function renderSanitized(res) {
  const box = document.getElementById("sanitizedBox");
  if (res.decision === "BLOCK") {
    box.style.color = "#fda4af";
    box.textContent =
      `[BLOCKED BY PROMPTSHIELD AI — NOT FORWARDED TO LLM]\n\n` +
      `If sanitized instead of blocked, stripped payload would be:\n` +
      `${res.sanitized_text || "(empty after stripping malicious block)"}`;
  } else {
    box.style.color = "#a7f3d0";
    box.textContent = res.sanitized_text;
  }
}

function renderModelCard(m) {
  const grid = document.getElementById("modelGrid");
  grid.innerHTML = `
    <div class="metric-box"><div class="ml">5-Fold CV Accuracy</div><div class="mv">${(m.accuracy * 100).toFixed(1)}%</div></div>
    <div class="metric-box"><div class="ml">Macro F1 Score</div><div class="mv">${m.macro_f1.toFixed(3)}</div></div>
    <div class="metric-box"><div class="ml">Attack Recall</div><div class="mv">${(m.attack_recall * 100).toFixed(1)}%</div></div>
    <div class="metric-box"><div class="ml">False Positive Rate</div><div class="mv">${(m.false_positive_rate * 100).toFixed(1)}%</div></div>
    <div class="metric-box"><div class="ml">TF-IDF Features</div><div class="mv">${m.vocab_size}</div></div>
    <div class="metric-box"><div class="ml">Python Latency</div><div class="mv">${m.avg_latency_ms} ms</div></div>
  `;
}

function esc(s) {
  return String(s)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

init();
