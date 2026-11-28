"use strict";

var $ = function (id) { return document.getElementById(id); };

// ---------------- Tabs (sidebar) ----------------
document.querySelectorAll(".tab").forEach(function (btn) {
  btn.addEventListener("click", function () {
    document.querySelectorAll(".tab").forEach(function (b) { b.classList.remove("active"); });
    document.querySelectorAll(".panel").forEach(function (p) { p.classList.add("hidden"); });
    btn.classList.add("active");
    var panel = $("tab-" + btn.dataset.tab);
    if (panel) panel.classList.remove("hidden");
    if (btn.dataset.tab === "system") { refreshSystem(); refreshJobsStatus(); }
    if (btn.dataset.tab === "chats") {
      var sidFromUrl = chatSessionFromUrl();
      if (sidFromUrl) { openChatSession(sidFromUrl); }
      else { loadChatSessions(); }
    }
    if (btn.dataset.tab === "uploads") { loadUploads(); }
  });
});

// ---------------- Helpers ----------------
function esc(s) {
  return String(s).replace(/[&<>"\']/g, function (c) {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
  });
}

function toast(msg) {
  var t = document.createElement("div");
  t.className = "toast";
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(function () { t.remove(); }, 4000);
}

function setBusy(btn, busy, label) {
  if (busy) {
    btn.dataset.label = btn.textContent;
    btn.textContent = label || "Working...";
    btn.disabled = true;
  } else {
    btn.textContent = btn.dataset.label || btn.textContent;
    btn.disabled = false;
  }
}

async function postJson(url, body) {
  var r = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body)
  });
  var j = null;
  try { j = await r.json(); } catch (e) { /* non-JSON response */ }
  if (!r.ok) {
    var detail = (j && j.detail) ? j.detail : ("HTTP " + r.status);
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return j;
}

// ---------------- Bottom status bar ----------------
function setChip(id, text) { $(id).textContent = text; }

function updateLatencyChip(ms) {
  setChip("chip-latency", "Latency: " + (ms || 0).toLocaleString() + " ms");
}

function updateUsageChip(usage) {
  if (!usage) { setChip("chip-tokens", "Tokens: -"); return; }
  var total = usage.total_tokens || ((usage.prompt_tokens || 0) + (usage.completion_tokens || 0));
  setChip("chip-tokens", "Tokens: " + total.toLocaleString() +
    " (prompt " + (usage.prompt_tokens || 0).toLocaleString() +
    " / completion " + (usage.completion_tokens || 0).toLocaleString() + ")");
}

function updateModelChip(model) {
  if (model) setChip("chip-model", "Model: " + model);
}

// ---------------- Model settings (sidebar) ----------------
var modelSettings = { temperature: 0.3, thinking: false };

$("temperature").addEventListener("input", function () {
  modelSettings.temperature = parseFloat(this.value);
  $("temperature-val").textContent = this.value;
  updateSettingsHint();
});

$("thinking-toggle").addEventListener("change", function () {
  modelSettings.thinking = this.checked;
  updateSettingsHint();
});

function updateSettingsHint() {
  $("chat-settings-hint").textContent =
    "temp " + modelSettings.temperature.toFixed(2) +
    " | thinking " + (modelSettings.thinking ? "on" : "off");
}

// ---------------- Status pill + model names ----------------
async function refreshStatus() {
  var pill = $("api-status");
  try {
    var r = await fetch("/v1/embed/info");
    var j = await r.json();
    if (j && j.ready) {
      pill.textContent = "ready - " + j.model;
      pill.className = "status-pill status-ok";
      $("model-name").textContent = j.model;
    } else {
      pill.textContent = "API up - embeddings not initialized";
      pill.className = "status-pill status-warn";
      $("model-name").textContent = "the cloud embedding model";
    }
  } catch (e) {
    pill.textContent = "API unreachable";
    pill.className = "status-pill status-bad";
  }
  try {
    var r2 = await fetch("/v1/market/status");
    var j2 = await r2.json();
    if (j2 && j2.llm_model) {
      $("llm-model-name").textContent = j2.llm_model;
      $("llm-model-name").title = j2.llm_model;
      updateModelChip(j2.llm_model);
    }
  } catch (e) { /* market rag not initialized */ }
}

// ---------------- Embeddings tab ----------------
var lastEmbedJson = null;

$("embed-input").addEventListener("input", function () {
  $("char-count").textContent = $("embed-input").value.length + " chars";
});

$("btn-embed").addEventListener("click", async function () {
  var text = $("embed-input").value.trim();
  if (!text) { toast("Type some text first."); return; }
  setBusy($("btn-embed"), true, "Embedding...");
  try {
    var j = await postJson("/v1/embed", { text: text });
    lastEmbedJson = j;
    renderEmbedResult(j);
    updateLatencyChip(j.latency_ms);
  } catch (e) {
    toast("Embedding failed: " + e.message);
  } finally {
    setBusy($("btn-embed"), false);
  }
});

function renderEmbedResult(j) {
  var vec = (j.embeddings && j.embeddings[0]) || [];
  var norm = 0;
  for (var i = 0; i < vec.length; i++) norm += vec[i] * vec[i];
  norm = Math.sqrt(norm);
  $("embed-meta").innerHTML = [
    ["model", esc(j.model)],
    ["provider", esc(j.provider)],
    ["dimensions", j.dimensions],
    ["count", j.count],
    ["normalized", j.normalized],
    ["L2 norm", norm.toFixed(6)],
    ["latency", j.latency_ms + " ms"]
  ].map(function (kv) {
    return '<div class="meta"><div class="k">' + kv[0] + '</div><div class="v">' + kv[1] + "</div></div>";
  }).join("");
  drawVector(vec);
  var preview = JSON.parse(JSON.stringify(j));
  preview.embeddings = preview.embeddings.map(function (v) {
    return v.slice(0, 8).map(function (x) { return +x.toFixed(6); }).concat(["... (truncated)"]);
  });
  $("embed-json").textContent = JSON.stringify(preview, null, 2);
  $("embed-result").classList.remove("hidden");
}

function drawVector(vec) {
  var canvas = $("vector-canvas");
  var ctx = canvas.getContext("2d");
  var W = canvas.width, H = canvas.height, mid = H / 2;
  ctx.clearRect(0, 0, W, H);
  var N = Math.min(64, vec.length);
  if (N === 0) return;
  var slice = vec.slice(0, N);
  var maxAbs = 1e-9;
  for (var i = 0; i < N; i++) maxAbs = Math.max(maxAbs, Math.abs(slice[i]));
  var bw = W / N;
  for (var k = 0; k < N; k++) {
    var v = slice[k] / maxAbs;
    var h = (mid - 6) * Math.abs(v);
    var x = k * bw;
    ctx.fillStyle = v >= 0 ? "#4da3ff" : "#ff7a7a";
    if (v >= 0) ctx.fillRect(x + 1, mid - h, Math.max(1, bw - 2), h);
    else ctx.fillRect(x + 1, mid, Math.max(1, bw - 2), h);
  }
  ctx.strokeStyle = "#3a4664";
  ctx.beginPath();
  ctx.moveTo(0, mid);
  ctx.lineTo(W, mid);
  ctx.stroke();
}

$("btn-copy-json").addEventListener("click", function () {
  if (!lastEmbedJson) return;
  var text = JSON.stringify(lastEmbedJson, null, 2);
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(
      function () { toast("JSON copied to clipboard."); },
      function () { fallbackCopy(text); }
    );
  } else {
    fallbackCopy(text);
  }
});

function fallbackCopy(text) {
  var ta = document.createElement("textarea");
  ta.value = text;
  document.body.appendChild(ta);
  ta.select();
  try { document.execCommand("copy"); toast("JSON copied."); } catch (e) { toast("Copy failed."); }
  ta.remove();
}

// ---------------- Cosine similarity ----------------
$("btn-sim").addEventListener("click", async function () {
  var a = $("sim-a").value.trim();
  var b = $("sim-b").value.trim();
  if (!a || !b) { toast("Fill in both texts."); return; }
  setBusy($("btn-sim"), true, "Comparing...");
  try {
    var j = await postJson("/v1/embed", { texts: [a, b] });
    var va = j.embeddings[0], vb = j.embeddings[1];
    var dot = 0;
    for (var i = 0; i < va.length; i++) dot += va[i] * vb[i];
    $("sim-result").classList.remove("hidden");
    $("sim-score").textContent = dot.toFixed(4);
    $("sim-score").style.color = dot > 0.75 ? "#5dd39e" : (dot > 0.4 ? "#f0c674" : "#ff7a7a");
    $("sim-verdict").textContent = verdict(dot);
    updateLatencyChip(j.latency_ms);
  } catch (e) {
    toast("Compare failed: " + e.message);
  } finally {
    setBusy($("btn-sim"), false);
  }
});

function verdict(c) {
  if (c > 0.75) return "Highly similar";
  if (c > 0.4) return "Related";
  return "Mostly unrelated";
}

// ---------------- Jobs Index card (Embedding tab) ----------------
async function refreshJobsStatus() {
  try {
    var j = await (await fetch("/v1/market/status")).json();
    $("jobs-status").innerHTML = [
      ["indexed", j.indexed],
      ["llm model", esc(j.llm_model || "-")],
      ["embedding", esc(j.embedding_model || "-")],
      ["persist dir", esc(j.persist_directory || "-")]
    ].map(function (kv) {
      return '<div class="meta"><div class="k">' + kv[0] + '</div><div class="v">' + kv[1] + "</div></div>";
    }).join("");
  } catch (e) {
    $("jobs-status").innerHTML = '<span class="muted">market status unavailable</span>';
  }
}

async function runIndexBuild(btn, body, busyLabel) {
  setBusy(btn, true, busyLabel);
  try {
    var j = await postJson("/v1/market/rebuild", body);
    toast("Index updated: " + JSON.stringify(j.indexed != null ? j.indexed : j));
    refreshJobsStatus();
  } catch (e) {
    toast("Index build failed: " + e.message);
  } finally {
    setBusy(btn, false);
  }
}

$("btn-sync").addEventListener("click", function () {
  runIndexBuild($("btn-sync"), {}, "Syncing...");
});

$("btn-rebuild").addEventListener("click", function () {
  if (!confirm("Full rebuild re-embeds every job (slower, uses API quota). Continue?")) return;
  runIndexBuild($("btn-rebuild"), { reset: true }, "Rebuilding...");
});

// ---------------- Ask the Market tab ----------------
$("btn-chat").addEventListener("click", async function () {
  var text = $("chat-input").value.trim();
  if (!text) { toast("Type a question."); return; }
  setBusy($("btn-chat"), true, "Searching the market...");
  try {
    var j = await postJson("/v1/ask", {
      question: text,
      temperature: modelSettings.temperature,
      thinking: modelSettings.thinking
    });
    $("chat-result").classList.remove("hidden");
    $("chat-answer").textContent = j.answer;
    var srcs = j.sources || [];
    $("chat-sources").innerHTML = srcs.map(function (s) {
      var budget = (s.budget_usd && s.budget_usd > 0) ? ("$" + s.budget_usd) : "n/a";
      var link = s.job_url ? ('<a href="' + esc(s.job_url) + '" target="_blank">open job</a>') : "";
      return '<div class="meta"><div class="k">' + esc(s.job_id) + '</div><div class="v">' +
        esc(s.title) + "<br>" + esc(s.source || "") + " | " + esc(s.language || "") +
        " | " + budget + " | " + esc(s.pay_type || "") + "<br>" + link + "</div></div>";
    }).join("");
    $("chat-meta").textContent = JSON.stringify(j, function (k, v) {
      return k === "sources" ? "[...]" : v;
    }, 2);
    // routing (thinking layer) transparency
    var rinfo = [
      ["intent", esc(j.intent || "-")],
      ["routed by", esc(j.routed_by || "-")],
      ["router latency", (j.router_latency_ms || 0) + " ms"],
      ["reasoning", esc(j.routing_reasoning || "-")],
      ["optimized prompt", esc(j.optimized_prompt || "-")]
    ];
    $("routing-info").innerHTML = rinfo.map(function (kv) {
      return '<div class="meta"><div class="k">' + kv[0] + '</div><div class="v">' + kv[1] + "</div></div>";
    }).join("");
    $("routing-details").classList.remove("hidden");
    // status bar telemetry
    updateUsageChip(j.usage);
    updateLatencyChip(j.latency_ms);
    updateModelChip(j.model);
  } catch (e) {
    toast("Market question failed: " + e.message);
  } finally {
    setBusy($("btn-chat"), false);
  }
});

// ---------------- System tab ----------------
async function refreshSystem() {
  try {
    var r = await fetch("/health");
    var j = await r.json();
    $("health-block").innerHTML = Object.keys(j).map(function (k) {
      var v = (typeof j[k] === "object" && j[k] !== null) ? JSON.stringify(j[k]) : j[k];
      return '<div class="meta"><div class="k">' + esc(k) + '</div><div class="v">' + esc(v) + "</div></div>";
    }).join("");
  } catch (e) {
    $("health-block").innerHTML = '<span class="muted">health unavailable</span>';
  }
  try {
    var r2 = await fetch("/v1/embed/info");
    var j2 = await r2.json();
    $("embed-info").textContent = JSON.stringify(j2, null, 2);
  } catch (e) {
    $("embed-info").textContent = "unavailable";
  }
}

// ---------------- Init ----------------
updateSettingsHint();
refreshStatus();
refreshJobsStatus();
setInterval(refreshStatus, 30000);
// ---------------- Chat tab (persistent conversations) ----------------
var chatState = { currentSessionId: null };

// URL <-> session: /{app}/{session_id} is deep-linkable.
function chatAppBase() {
  var segs = location.pathname.split("/").filter(Boolean);
  return "/" + (segs[0] || "freelancer-assisatant-app");
}
function chatSessionFromUrl() {
  var segs = location.pathname.split("/").filter(Boolean);
  var sid = segs[1] || "";
  return /^[0-9a-f]{16,64}$/.test(sid) ? sid : null;
}
function setChatUrl(sessionId) {
  var url = chatAppBase() + (sessionId ? ("/" + sessionId) : "");
  try { history.pushState({}, "", url); } catch (e) { /* ignore */ }
}
window.addEventListener("popstate", function () {
  var sid = chatSessionFromUrl();
  if (sid) { openChatSession(sid); }
});

function renderChatSessions(sessions) {
  var box = $("chat-sessions");
  if (!sessions || !sessions.length) {
    box.innerHTML = '<span class="muted">No conversations yet.</span>';
    return;
  }
  box.innerHTML = sessions.map(function (s) {
    var active = s.id === chatState.currentSessionId ? " active" : "";
    return '<div class="session-item' + active + '" data-id="' + esc(s.id) + '">' +
      '<span class="s-title">' + esc(s.title || "New chat") + '</span>' +
      '<button class="s-del" data-del="' + esc(s.id) + '" title="Delete">&#10005;</button>' +
      '</div>';
  }).join("");
  box.querySelectorAll(".session-item").forEach(function (el) {
    el.addEventListener("click", function (ev) {
      if (ev.target && ev.target.dataset && ev.target.dataset.del) return;
      openChatSession(el.dataset.id);
    });
  });
  box.querySelectorAll(".s-del").forEach(function (btn) {
    btn.addEventListener("click", function (ev) {
      ev.stopPropagation();
      var id = btn.dataset.del;
      if (!confirm("Delete this conversation?")) return;
      fetch("/v1/chat/sessions/" + id, { method: "DELETE" }).then(function () {
        if (chatState.currentSessionId === id) {
          chatState.currentSessionId = null;
          $("chat2-messages").innerHTML = '<div class="muted">Create or select a conversation.</div>';
        }
        loadChatSessions();
      });
    });
  });
}

async function loadChatSessions() {
  try {
    var r = await fetch("/v1/chat/sessions");
    renderChatSessions(await r.json());
  } catch (e) {
    $("chat-sessions").innerHTML = '<span class="muted">unavailable</span>';
  }
}

function renderChatMessage(role, text, meta) {
  var box = $("chat2-messages");
  var div = document.createElement("div");
  div.className = "msg msg-" + role;
  div.textContent = text;
  if (meta) {
    var m = document.createElement("div");
    m.className = "msg-meta";
    m.textContent = meta;
    div.appendChild(m);
  }
  box.appendChild(div);
  box.scrollTop = box.scrollHeight;
}

async function openChatSession(id) {
  chatState.currentSessionId = id;
  $("chat2-messages").innerHTML = "";
  try {
    var msgs = await (await fetch("/v1/chat/sessions/" + id + "/messages")).json();
    if (!msgs.length) {
      $("chat2-messages").innerHTML = '<div class="muted">Say hello to start this conversation.</div>';
    } else {
      msgs.forEach(function (m) {
        var meta = (m.role === "user" && m.attachment) ? ("\uD83D\uDCCE " + m.attachment) : null;
        renderChatMessage(m.role === "user" ? "user" : "assistant", m.content, meta);
      });
    }
    setChatUrl(id);
    loadChatSessions();
  } catch (e) {
    toast("Could not load conversation: " + e.message);
  }
}

$("btn-new-chat").addEventListener("click", async function () {
  try {
    var j = await postJson("/v1/chat/sessions", {});
    chatState.currentSessionId = j.session_id;
    setChatUrl(j.session_id);
    $("chat2-messages").innerHTML = '<div class="muted">New conversation started.</div>';
    loadChatSessions();
  } catch (e) {
    toast("Could not create chat: " + e.message);
  }
});

async function sendChatMessage() {
  var input = $("chat2-input");
  var text = input.value.trim();
  if (!text) return;
  if (!chatState.currentSessionId) {
    try {
      var j = await postJson("/v1/chat/sessions", {});
      chatState.currentSessionId = j.session_id;
      setChatUrl(j.session_id);
      $("chat2-messages").innerHTML = "";
    } catch (e) { toast("Could not create chat: " + e.message); return; }
  }
  input.value = "";
  var attachId = (typeof uploadsState !== "undefined" && uploadsState.selected)
    ? uploadsState.selected.id : null;
  renderChatMessage("user", text, attachId && uploadsState.selected
    ? ("\uD83D\uDCCE " + uploadsState.selected.filename) : null);
  setBusy($("btn-chat2-send"), true, "...");
  try {
    var body = { session_id: chatState.currentSessionId, message: text };
    if (attachId) { body.attachment_file_id = String(attachId); }
    var j = await postJson("/v1/chat/message", body);
    if (attachId && typeof setSelectedResume === "function") { setSelectedResume(null); }
    var meta = (j.intent ? j.intent : "") + (j.model ? (j.intent ? " | " : "") + j.model : "") +
      (j.usage && j.usage.total_tokens ? (" | " + j.usage.total_tokens + " tokens") : "");
    renderChatMessage("assistant", j.reply || "(no reply)", meta || null);
    updateUsageChip(j.usage);
    updateLatencyChip(j.latency_ms);
    updateModelChip(j.model);
    loadChatSessions();
  } catch (e) {
    renderChatMessage("assistant", "(error: " + e.message + ")");
  } finally {
    setBusy($("btn-chat2-send"), false);
  }
}

$("btn-chat2-send").addEventListener("click", sendChatMessage);
$("chat2-input").addEventListener("keydown", function (ev) {
  if (ev.key === "Enter" && !ev.shiftKey) { ev.preventDefault(); sendChatMessage(); }
});
