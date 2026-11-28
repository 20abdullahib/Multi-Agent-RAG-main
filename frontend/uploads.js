"use strict";

// ======================================================================
// Uploads feature (CV / resume) - new file, keep app.js untouched where
// possible. Used by BOTH entry points:
//   1. the chat composer "+" menu (Upload file / Select resume)
//   2. the Uploads tab (big "+" upload card + file list)
// Files go to the Supabase Storage bucket; metadata lands in the
// uploaded_files table via POST /v1/uploads (see src/uploads/).
// ======================================================================

// ---- local helpers (self-contained: no load-order dependency on app.js) ----
function upEl(id) { return document.getElementById(id); }
function upEsc(s) {
  return String(s).replace(/["'<>&]/g, function (c) {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
  });
}

var uploadsState = { files: [], selected: null };

var SELECTED_RESUME_KEY = "fa.selectedResume";

// ---------------- Selected resume (chip above the chat input) ----------------
function loadSelectedResume() {
  try {
    var raw = localStorage.getItem(SELECTED_RESUME_KEY);
    if (raw) {
      var j = JSON.parse(raw);
      if (j && j.id && j.filename) uploadsState.selected = j;
    }
  } catch (e) { /* ignore */ }
  renderAttachChip();
}

function saveSelectedResume() {
  try {
    if (uploadsState.selected) {
      localStorage.setItem(SELECTED_RESUME_KEY, JSON.stringify(uploadsState.selected));
    } else {
      localStorage.removeItem(SELECTED_RESUME_KEY);
    }
  } catch (e) { /* ignore */ }
}

function setSelectedResume(row) {
  uploadsState.selected = row ? { id: row.id, filename: row.filename } : null;
  saveSelectedResume();
  renderAttachChip();
  renderResumeSubmenu();
}

function renderAttachChip() {
  var chip = upEl("attach-chip");
  if (!chip) return;
  if (uploadsState.selected) {
    chip.innerHTML = '<span class="chip-label">\uD83D\uDCCC Resume: ' +
      upEsc(uploadsState.selected.filename) + "</span>" +
      '<button class="chip-x" id="chip-x" title="Remove">&times;</button>';
    chip.classList.remove("hidden");
    var x = upEl("chip-x");
    if (x) x.addEventListener("click", function () { setSelectedResume(null); });
  } else {
    chip.classList.add("hidden");
    chip.innerHTML = "";
  }
}

// ---------------- Uploads list (tab + select-resume submenu) ----------------
function fmtBytes(bytes) {
  if (bytes == null) return "";
  if (bytes >= 1048576) return (bytes / 1048576).toFixed(1) + " MB";
  if (bytes >= 1024) return Math.round(bytes / 1024) + " KB";
  return bytes + " B";
}

function extOf(name) {
  var i = String(name || "").lastIndexOf(".");
  return i >= 0 ? name.slice(i + 1).toLowerCase() : "";
}

async function loadUploads() {
  try {
    var r = await fetch("/v1/uploads");
    if (!r.ok) throw new Error("HTTP " + r.status);
    uploadsState.files = await r.json();
  } catch (e) {
    uploadsState.files = [];
  }
  renderUploadsList();
  renderResumeSubmenu();
}

function renderUploadsList() {
  var box = upEl("uploads-list");
  if (!box) return;
  if (!uploadsState.files.length) {
    box.innerHTML = '<span class="muted">No files uploaded yet. Use the big + above ' +
      "or the + in the chat composer.</span>";
    return;
  }
  box.innerHTML = uploadsState.files.map(function (f) {
    var selected = uploadsState.selected && uploadsState.selected.id === f.id;
    var when = f.created_at ? new Date(f.created_at).toLocaleString() : "";
    return '<div class="upload-item">' +
      '<span class="badge">' + upEsc(extOf(f.filename) || "file") + "</span>" +
      '<div class="u-main"><div class="u-name">' + upEsc(f.filename) + "</div>" +
      '<div class="u-meta">' + fmtBytes(f.size_bytes) +
      (when ? " &middot; " + upEsc(when) : "") +
      (selected ? " &middot; <b>selected resume</b>" : "") + "</div></div>" +
      (f.public_url ? '<a class="u-link" href="' + upEsc(f.public_url) +
        '" target="_blank">open</a>' : "") +
      '<button class="u-btn" data-resume="' + upEsc(f.id) + '">Use as resume</button>' +
      '<button class="u-btn u-del" data-del="' + upEsc(f.id) + '" title="Delete">&#10005;</button>' +
      "</div>";
  }).join("");
  box.querySelectorAll("[data-resume]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var row = uploadsState.files.filter(function (f) {
        return String(f.id) === btn.dataset.resume;
      })[0];
      if (row) {
        setSelectedResume(row);
        toast("Resume selected: " + row.filename);
        renderUploadsList();
      }
    });
  });
  box.querySelectorAll("[data-del]").forEach(function (btn) {
    btn.addEventListener("click", function () {
      if (!confirm("Delete this file?")) return;
      fetch("/v1/uploads/" + btn.dataset.del, { method: "DELETE" }).then(function () {
        if (uploadsState.selected && String(uploadsState.selected.id) === btn.dataset.del) {
          setSelectedResume(null);
        }
        toast("File deleted.");
        loadUploads();
      });
    });
  });
}

function renderResumeSubmenu() {
  var sub = upEl("resume-submenu");
  if (!sub) return;
  if (!uploadsState.files.length) {
    sub.innerHTML = '<div class="resume-empty muted">No files uploaded yet.</div>';
    return;
  }
  sub.innerHTML = uploadsState.files.map(function (f) {
    var sel = uploadsState.selected && uploadsState.selected.id === f.id ? " selected" : "";
    return '<button class="resume-item' + sel + '" data-id="' + upEsc(f.id) + '">' +
      "<span>" + upEsc(f.filename) + "</span>" +
      '<span class="muted">' + fmtBytes(f.size_bytes) + "</span></button>";
  }).join("");
  sub.querySelectorAll(".resume-item").forEach(function (btn) {
    btn.addEventListener("click", function () {
      var row = uploadsState.files.filter(function (f) {
        return String(f.id) === btn.dataset.id;
      })[0];
      if (row) {
        setSelectedResume(row);
        toast("Resume selected: " + row.filename);
        upEl("attach-menu").classList.add("hidden");
      }
    });
  });
}

// ---------------- Upload (shared by chat + tab) ----------------
async function uploadFile(file) {
  if (!file) return null;
  var fd = new FormData();
  fd.append("file", file, file.name);
  fd.append("kind", "resume");
  toast("Uploading " + file.name + "...");
  var r = await fetch("/v1/uploads", { method: "POST", body: fd });
  var j = null;
  try { j = await r.json(); } catch (e) { /* non-JSON */ }
  if (!r.ok) {
    var d = (j && j.detail) ? j.detail : ("HTTP " + r.status);
    throw new Error(typeof d === "string" ? d : JSON.stringify(d));
  }
  toast("Uploaded: " + j.filename);
  await loadUploads();
  return j;
}

// ---------------- Chat composer "+" menu ----------------
upEl("btn-attach").addEventListener("click", function (ev) {
  ev.stopPropagation();
  var menu = upEl("attach-menu");
  menu.classList.toggle("hidden");
  if (!menu.classList.contains("hidden")) {
    renderResumeSubmenu();
    loadUploads(); // refresh in the background
  }
});

document.addEventListener("click", function (ev) {
  var menu = upEl("attach-menu");
  if (!menu || menu.classList.contains("hidden")) return;
  if (menu.contains(ev.target) || ev.target === upEl("btn-attach")) return;
  menu.classList.add("hidden");
});

upEl("menu-upload-file").addEventListener("click", function () {
  upEl("upload-input").click();
});

upEl("menu-select-resume").addEventListener("click", function () {
  upEl("resume-submenu").classList.toggle("hidden");
  renderResumeSubmenu();
});

upEl("upload-input").addEventListener("change", async function () {
  var f = this.files && this.files[0];
  this.value = "";
  upEl("attach-menu").classList.add("hidden");
  if (!f) return;
  try { await uploadFile(f); } catch (e) { toast("Upload failed: " + e.message); }
});

// ---------------- Uploads tab: big "+" card ----------------
upEl("upload-hero").addEventListener("click", function () {
  upEl("upload-input").click();
});

// ---------------- Init ----------------
loadSelectedResume();
loadUploads();

